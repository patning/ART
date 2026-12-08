"""Post-confirmation calibration diagnostics of the unchanged v6 method.

Extraction reads completed mechanism-study model and
feature checkpoints without training. All 36 public variant maps are frozen
before the evaluator opens counterfactual targets; no cell is selected by them.
"""
from __future__ import annotations

import argparse
import json
import signal
import time
from pathlib import Path

import numpy as np

from . import runtime as rt
from art.transport import fit_transport as fit_adaptive
from art.baselines import fit_transport as fit_baseline
from art.matched import MatchedTransport
from art.spectral import _power, _symmetric

B_SCALES = (0., .5, 1., 2.)
N_SCALES = (.5, 1., 2.)
MODES = ('fixed_geometry', 'recomputed_gamma_refit', 'fixed_gamma_refit')
CONDITIONS = ('q_only', 'joint', 'u_only')
PRIOR_PROTOCOL_SHA256 = 'f7a4f088b83b7337ac92ec61a55b0fa4db18903c8d8244c2464bf6dca587efc2'
SEEDS = dict(rotating=list(range(61000, 61010)), additive=list(range(62000, 62010)),
             gain=list(range(63000, 63005)), isotropic=list(range(64000, 64005)))
SMOKE_SEEDS = dict(rotating=[69900], additive=[69901], gain=[69902], isotropic=[69903])


def native(value):
    if isinstance(value, dict):
        return {str(k): native(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [native(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def save_json(path, value):
    rt.atomic_json(path, native(value))


def cell_name(mode, cB, cN):
    return f'{mode}_B{cB:g}_N{cN:g}'.replace('.', 'p')


def cells():
    return [(mode, cB, cN) for mode in MODES for cB in B_SCALES for cN in N_SCALES]


def validate_config(config):
    expected = dict(B_scales=list(B_SCALES), N_scales=list(N_SCALES), modes=list(MODES),
                    cells_per_dataset=36, prior_protocol_sha256=PRIOR_PROTOCOL_SHA256,
                    seeds=SEEDS, smoke_seeds=SMOKE_SEEDS, bootstrap=100, smoke_bootstrap=20,
                    L=2., conditions=list(CONDITIONS), primary_condition='q_only')
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError('Calibration protocol mismatch: ' + key)


def correction_diagnostics(covariance, B, N, floor, *, original_gamma=None):
    # Match the frozen nominal gamma rule's arithmetic exactly. Non-nominal
    # fixed-effective refits use sequential subtraction in their frozen class.
    raw = (covariance - B - N if original_gamma is None else
           covariance - original_gamma * (B + N))
    eigenvalues = np.linalg.eigvalsh(_symmetric(raw))
    return dict(feasible=bool(np.all(eigenvalues >= floor[:, None])),
                minimum_eigenvalue=float(eigenvalues.min()),
                minimum_margin_above_original_floor=float((eigenvalues - floor[:, None]).min()),
                eigenvalues_below_floor=int(np.sum(eigenvalues < floor[:, None])),
                original_floor=np.asarray(floor).tolist(),
                subtraction_operation=('C - effective_B - effective_N' if original_gamma is None else
                                       'C - nominal_gamma * (B_input + N_input)'))


def fixed_geometry_components(adaptive):
    """Keep each guarded query's A and its matching source D together."""
    G = len(adaptive.grid)
    a, b = np.arange(G)[:, None], np.arange(G)[None, :]
    A = adaptive.maps(a, b)['adaptive_no_calibration']
    D = np.broadcast_to(adaptive.selected['D'][:, None], (G, G, 2, 2)).copy()
    mask = adaptive.query_unresolved(a, b)
    companion = adaptive.candidates[adaptive.diagnostics['guard']['fallback_model']]
    D = np.where(mask[..., None, None], companion['D'][:, None], D)
    return A, D, mask


def fixed_geometry_map(adaptive, cB, cN):
    A, D, mask = fixed_geometry_components(adaptive)
    B, N = cB * adaptive.B, cN * adaptive.N
    denominator = _symmetric(B + D + N)
    eig = np.linalg.eigvalsh(denominator)
    floor = adaptive.floor[:, None]
    K = (B + A @ D) @ _power(denominator, -1., floor)
    if not np.isfinite(K).all():
        raise ValueError('Nonfinite fixed-geometry map')
    return K, dict(denominator_positive_definite=bool(np.all(eig > 0)),
                   denominator_minimum_eigenvalue=float(eig.min()),
                   denominator_floor_count=int(np.sum(eig < floor[..., None])),
                   physical_A_sha256=rt.array_digest(A), source_D_sha256=rt.array_digest(D),
                   all_pairs_fallback_fraction=float(mask.mean()))


def _bootstrap_floor_diagnostics(model, train, B, N, bootstrap):
    """Reproduce only the frozen bootstrap covariance diagnostic, no second fit."""
    rng = np.random.default_rng(51421)
    counts = []
    # The frozen implementation draws an independent index row per action.
    for _ in range(bootstrap):
        indices = rng.integers(0, train.shape[1], size=train.shape[:2])
        sample = train[np.arange(len(train))[:, None], indices]
        centered = sample - sample.mean(axis=1, keepdims=True)
        covariance = np.einsum('gni,gnj->gij', centered, centered) / (sample.shape[1] - 1)
        floor = np.maximum(np.trace(covariance, axis1=-2, axis2=-1) * .5e-6, 1e-15)
        counts.append(int(np.sum(np.linalg.eigvalsh(_symmetric(covariance - B - N)) < floor[:, None])))
    return dict(replicates=bootstrap, replicates_with_flooring=sum(c > 0 for c in counts),
                eigenvalues_floored=sum(counts), purpose='Bootstrap guard diagnostic only; no original-sample feasibility rescue.')


def fit_cell(grid, train, validation, B, N, *, mode, cB, cN,
             baseline, adaptive, bootstrap=100, L=2.):
    """Public factual inputs only; infeasible non-nominal fixed-gamma cells have no map.

    Every nominal cell is an archived-map alias, including when the original
    estimator used its declared covariance floor. This exception never floors
    or repairs a new fixed-gamma perturbation.
    """
    if mode not in MODES or cB not in B_SCALES or cN not in N_SCALES:
        raise ValueError('Undeclared calibration cell')
    started = time.perf_counter()
    nominal_gamma = float(baseline.model.gamma)
    effective_B, effective_N = nominal_gamma * cB * B, nominal_gamma * cN * N
    nominal = cB == 1 and cN == 1
    if nominal:
        correction = correction_diagnostics(baseline.model.C, baseline.model.B_input,
                        baseline.model.N_input, baseline.model.floor, original_gamma=nominal_gamma)
    else:
        correction = correction_diagnostics(baseline.model.C, effective_B, effective_N, baseline.model.floor)
    meta = dict(cell=cell_name(mode, cB, cN), mode=mode, cB=cB, cN=cN,
                nominal_gamma=nominal_gamma, nominal_alias=nominal,
                original_sample_correction=correction, private_targets_used=False,
                original_nominal_floor_count=int(baseline.model.diagnostics['floor_count']),
                fixed_gamma_nominal_alias_exception=bool(mode == 'fixed_gamma_refit' and nominal and not correction['feasible']),
                classification='Post-confirmation diagnostic; no cell selected by counterfactual outcomes.')
    a, b = np.arange(len(grid))[:, None], np.arange(len(grid))[None, :]
    fitted = adaptive
    if nominal:
        K = adaptive.maps(a, b)['adaptive_transport']
        _, denominator = fixed_geometry_map(adaptive, 1., 1.)
        meta.update(denominator, effective_gamma=nominal_gamma, B_effective=adaptive.B,
                    N_effective=adaptive.N, geometry_refitted=False,
                    interpretation='Exact alias of the archived nominal v6 fit, including any original flooring. Raw subtraction feasibility is retained as a diagnostic. The nominal alias bypasses refit feasibility; no perturbed estimator is repaired.')
    elif mode == 'fixed_gamma_refit' and not correction['feasible']:
        meta.update(status='infeasible', map_available=False, effective_gamma=nominal_gamma,
                    reason='Original-sample corrected covariance is below the original floor; no flooring or gamma rescue.',
                    fit_seconds=time.perf_counter() - started)
        return None, meta
    elif mode == 'fixed_geometry':
        K, geometry = fixed_geometry_map(adaptive, cB, cN)
        meta.update(geometry, effective_gamma=nominal_gamma, B_effective=effective_B,
                    N_effective=effective_N, geometry_refitted=False,
                    interpretation='Assumed uncertainty weighting changes with fixed physical A,D; corrected-covariance feasibility is diagnostic, not a refit constraint.')
    else:
        if mode == 'fixed_gamma_refit':
            fit_B, fit_N = effective_B, effective_N
            refit = MatchedTransport().fit(grid, train, validation, fit_B, fit_N,
                                           bootstrap=bootstrap, L=L, fixed_effective=True)
            if refit.model.diagnostics['floor_count']:
                raise AssertionError('Feasible fixed-gamma original sample was floored')
            meta['bootstrap_flooring'] = _bootstrap_floor_diagnostics(refit.model, train, fit_B, fit_N, bootstrap)
            gamma = nominal_gamma
        else:
            fit_B, fit_N = cB * B, cN * N
            refit = fit_baseline(grid, train, validation, fit_B, fit_N, bootstrap=bootstrap, L=L)
            gamma = float(refit.model.gamma)
        fitted = fit_adaptive(grid, train, validation, fit_B, fit_N,
                              baseline=refit, bootstrap=bootstrap, L=L)
        K = fitted.maps(a, b)['adaptive_transport']
        meta.update(effective_gamma=gamma, B_effective=fitted.B, N_effective=fitted.N,
                    geometry_refitted=True, refitted_uncertainty=refit.model.diagnostics)
    meta.update(status='complete', map_available=True, selected_model=fitted.selected_name,
                selected_branch=fitted.selected['branch'], adaptive_diagnostics=fitted.diagnostics,
                all_pairs_fallback_fraction=float(fitted.query_unresolved(a, b).mean()),
                fit_seconds=time.perf_counter() - started)
    if mode != 'fixed_geometry':
        _, denominator = fixed_geometry_map(fitted, 1., 1.)
        meta.update(denominator)
    return K, native(meta)


def _prior_read(prior_root, prior_state, path):
    relative = str(path.relative_to(prior_root))
    expected = prior_state['committed_files'].get(relative)
    if expected is None or rt.digest(path) != expected:
        raise RuntimeError('Missing or changed frozen v6 input: ' + relative)
    return expected


def _committed(state, paths):
    return all(str(path.relative_to(rt.ART)) in state['committed_files'] for path in paths)


def _commit(state, identity_path, *paths):
    for path in paths:
        rt.commit_file(state, identity_path, path)


def context(seed, regime, plan, protocol, smoke):
    prior_protocol = rt.verify_prior_v6()
    config = plan['calibration_sensitivity']; validate_config(config)
    allowed = SMOKE_SEEDS if smoke else SEEDS
    if regime not in allowed or seed not in allowed[regime]:
        raise ValueError('Unregistered calibration dataset')
    name = f'{regime}_s{seed}'
    prior_root = rt.ROOT / 'outputs/mechanism' / ('smoke' if smoke else '')
    prior_identity_path = prior_root / 'manifests' / f'{name}_identity.json'
    prior_state = json.loads(prior_identity_path.read_text())
    expected_prior = None if smoke else rt.object_digest(prior_protocol)
    if prior_state['identity']['frozen_protocol_sha256'] != expected_prior:
        raise RuntimeError('Mechanism inputs belong to a different release protocol')
    if prior_state['identity']['source_hashes'] != rt.source_hashes():
        raise RuntimeError('Mechanism inputs were fitted with different release sources')
    public_fit = prior_root / 'public' / f'{name}_fit.npz'
    public_freeze = prior_root / 'public' / f'{name}_frozen.json'
    model_paths = {role: prior_root / 'models' / f'{name}_{role}.pt' for role in ('predictor', 'readout')}
    sources = {str(p.relative_to(rt.ROOT)): _prior_read(prior_root, prior_state, p)
               for p in (public_fit, public_freeze, *model_paths.values())}
    sources[str(prior_identity_path.relative_to(rt.ROOT))] = rt.digest(prior_identity_path)
    freeze = json.loads(public_freeze.read_text())
    if freeze['identity_sha256'] != rt.object_digest(prior_state['identity']):
        raise RuntimeError('Frozen v6 public fit belongs to a different identity')
    for key, path in [('fit_sha256', public_fit), ('predictor_sha256', model_paths['predictor']), ('readout_sha256', model_paths['readout'])]:
        if freeze[key] != rt.digest(path):
            raise RuntimeError('Prior frozen artifact identity differs: ' + key)
    output = rt.ART / 'calibration' / name
    identity_path = output / 'identity.json'
    identity = dict(schema_version=1, name=name, seed=seed, regime=regime, smoke=smoke,
                    source_hashes=rt.source_hashes(), plan_sha256=rt.object_digest(plan),
                    frozen_protocol_sha256=None if protocol is None else rt.object_digest(protocol),
                    original_study_protocol_sha256=PRIOR_PROTOCOL_SHA256,
                    prior_protocol_sha256=rt.digest(rt.ROOT / "outputs/protocols/mechanism.json"), prior_input_hashes=sources,
                    prior_identity_sha256=rt.object_digest(prior_state['identity']),
                    calibration_config=config)
    state = rt.bind_identity(identity_path, identity); rt.verify_committed(state)
    prior_plan = json.loads((rt.ROOT / 'experiments/mechanism/protocol_plan.json').read_text())
    return dict(name=name, output=output, identity_path=identity_path, state=state,
                prior_root=prior_root, prior_state=prior_state, prior_identity=prior_state['identity'],
                public_fit=public_fit, freeze=freeze, models=model_paths,
                budget=prior_plan['smoke_budgets' if smoke else 'budgets'],
                bootstrap=config['smoke_bootstrap' if smoke else 'bootstrap'], L=config['L'])


def extract(seed, regime, plan, protocol, smoke=False):
    ctx = context(seed, regime, plan, protocol, smoke)
    output, state, identity_path = ctx['output'], ctx['state'], ctx['identity_path']
    cache, report = output / 'factual_residuals.npz', output / 'extract.json'
    if _committed(state, [cache, report]):
        print('CALIBRATION EXTRACTION COMPLETE', ctx['name'], flush=True); return
    # Import model readers only here. No trainer, encoder or v6 writer is called.
    from art.models import load_history, load_readout
    from experiments.mechanism import data as prior_data
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Factual neural checkpoint extraction requires a CUDA GPU')
    signal.signal(signal.SIGUSR1, rt.set_stop); signal.signal(signal.SIGTERM, rt.set_stop)
    started = time.perf_counter()
    model = load_history(ctx['models']['predictor'], expected_identity=dict(ctx['prior_identity'], role='shared_q_conditioned_factual_predictor'))
    head = load_readout(ctx['models']['readout'], expected_identity=dict(ctx['prior_identity'], role='shared_factual_readout'))
    grid, splits = prior_data.datasets(seed, regime, ctx['budget'])
    with np.load(ctx['public_fit']) as prior:
        B, N, bias = prior['B'].copy(), prior['N'].copy(), prior['bias'].copy()
        np.testing.assert_array_equal(grid, prior['grid'])
    budget = ctx['budget']; start = budget['probe_selection_labels'] + budget['probe_noise_labels'] + budget['predictor_validation_events']
    feature_root = ctx['prior_root'] / 'encoders' / ctx['name'] / 'features'
    feature_hashes = {str(path.relative_to(rt.ROOT)): rt.digest(path)
                      for label in ('cov', 'val') for frame in ('prev', 'now', 'next')
                      for path in [feature_root / f'{label}_{frame}.npy']}
    binding_path = output / 'feature_binding.json'
    if _committed(state, [binding_path]):
        if json.loads(binding_path.read_text()) != feature_hashes:
            raise RuntimeError('Factual feature cache changed after extraction began')
    else:
        save_json(binding_path, feature_hashes); _commit(state, identity_path, binding_path)
    extracted = {}
    for label, subset in [('cov', slice(None)), ('val', slice(start, None))]:
        rt.boundary()
        destination = output / f'extract_{label}.npz'
        features = {frame: np.load(feature_root / f'{label}_{frame}.npy', mmap_mode='r') for frame in ('prev', 'now', 'next')}
        event_ids = splits[label]['event_ids'][subset]
        if _committed(state, [destination]):
            with np.load(destination) as saved:
                np.testing.assert_array_equal(event_ids, saved['event_ids'])
                extracted[label] = saved['residual'].copy()
            continue
        commands = prior_data.public_commands(splits[label])
        # Preserve the original complete-label inference batching exactly. In
        # particular slicing val at event 3000 before inference would change
        # matrix multiplication batch boundaries and floating-point rounding.
        history = np.stack([features['prev'], features['now']], axis=1)
        prediction = model.predict(history, commands, batch_size=128)
        rt.boundary()
        observed = np.asarray(head.predict(features['next']), dtype=np.float64) - bias
        mean = np.asarray(head.predict(prediction), dtype=np.float64) - bias
        extracted[label] = (observed - mean)[subset]
        del history, prediction, observed, mean
        rt.boundary()
        rt.atomic_npz(destination, residual=extracted[label], event_ids=event_ids)
        _commit(state, identity_path, destination)
    # This mirrors v6's factual action-stratified validation selection exactly.
    ids = splits['val']['ids'][start:]; count = int(np.bincount(ids, minlength=len(grid)).min())
    selected = np.stack([np.flatnonzero(ids == i)[:count] for i in range(len(grid))])
    train = extracted['cov'].reshape(len(grid), budget['covariance_per_configuration'], 2)
    validation = extracted['val'][selected]
    rt.atomic_npz(cache, grid=grid, train=train, validation=validation, B=B, N=N, bias=bias,
                  covariance_event_ids=splits['cov']['event_ids'], validation_event_ids=splits['val']['event_ids'][start:][selected])
    save_json(report, dict(status='complete', name=ctx['name'], cache_sha256=rt.digest(cache),
                           identity_sha256=rt.object_digest(state['identity']), feature_sha256=feature_hashes,
                           extraction_seconds=time.perf_counter() - started, training_performed=False,
                           encoder_instantiated=False, private_targets_used=False,
                           covariance_events=int(train.shape[0] * train.shape[1]),
                           independent_validation_events=len(ids), validation_per_action=count,
                           GPU=torch.cuda.get_device_name(), completed_utc=rt.utc()))
    _commit(state, identity_path, cache, report)
    rt.verify_prior_v6()
    print('CALIBRATION EXTRACTION COMPLETE', ctx['name'], flush=True)


def _metrics(loss, truth, variance):
    sse = float(loss.sum()); denominator = float(variance.sum())
    sst = float(np.sum((truth - truth.mean(axis=(0, 1))) ** 2))
    return dict(mse=float(loss.mean()), nmse=sse / denominator, sse=sse,
                variance_sum=denominator, mean_query_normalized_squared_error=float(np.mean(loss / variance)),
                r2=None if sst == 0 else 1 - sse / sst, events=len(truth), alternatives=truth.shape[1])


def evaluate(seed, regime, plan, protocol, smoke=False):
    ctx = context(seed, regime, plan, protocol, smoke)
    output, state, identity_path = ctx['output'], ctx['state'], ctx['identity_path']
    cache, extraction = output / 'factual_residuals.npz', output / 'extract.json'
    summary_path = output / 'summary.json'
    if _committed(state, [summary_path]):
        print('CALIBRATION COMPLETE', ctx['name'], flush=True); return
    if not _committed(state, [cache, extraction]):
        raise RuntimeError('Complete GPU factual extraction before CPU evaluation')
    with np.load(cache) as stored:
        grid, train, validation, B, N = [stored[k].copy() for k in ('grid', 'train', 'validation', 'B', 'N')]
    fit_started = time.perf_counter()
    base = fit_baseline(grid, train, validation, B, N, bootstrap=ctx['bootstrap'], L=ctx['L'])
    adaptive = fit_adaptive(grid, train, validation, B, N, baseline=base, bootstrap=ctx['bootstrap'], L=ctx['L'])
    original_fit_seconds = time.perf_counter() - fit_started
    a, b = np.arange(len(grid))[:, None], np.arange(len(grid))[None, :]
    reconstructed = dict(base.maps(a, b), **adaptive.maps(a, b))
    errors = {}
    with np.load(ctx['public_fit']) as prior:
        if str(prior['adaptive_selected_name']) != adaptive.selected_name:
            raise RuntimeError('Factual extraction changed the frozen v6 selected model')
        for method, K in reconstructed.items():
            original = prior['map_' + method]
            errors[method] = float(np.max(abs(K - original)))
            np.testing.assert_allclose(K, original, rtol=2e-7, atol=2e-10,
                                       err_msg='Cached factual inference failed frozen-v6 map reproduction: ' + method)
        original_adaptive = prior['map_adaptive_transport'].copy()
        # Fixed geometry means the archived fitted geometry, including its
        # query-specific companion covariance and original empirical guard.
        # Reconstruction above checks extraction; it is not a geometry refit.
        for name, candidate in adaptive.candidates.items():
            for field in ('gain', 'Q', 'D', 'inverse', 'total_covariance'):
                candidate[field] = prior[f'adaptive_{name}_{field}'].copy()
        adaptive.B, adaptive.N = prior['adaptive_B'].copy(), prior['adaptive_N'].copy()
        adaptive.floor = prior['adaptive_floor'].copy()
        base.model.unresolved_edges = prior['adaptive_unresolved_edges'].copy()
        base.model.edge_prefix = np.r_[0, np.cumsum(base.model.unresolved_edges.astype(int))]
        adaptive.diagnostics = ctx['freeze']['transport']['adaptive']
        if float(base.model.gamma) != adaptive.diagnostics['nominal_gamma']:
            raise RuntimeError('Reconstructed nominal gamma differs from archived v6 fit')
    # Nominal cells use the actual archived map after the reconstruction check.
    metadata = []; freeze_files = {}
    for mode, cB, cN in cells():
        rt.boundary(); name = cell_name(mode, cB, cN)
        map_path, meta_path = output / 'public' / f'{name}.npz', output / 'public' / f'{name}.json'
        if _committed(state, [meta_path]):
            meta = json.loads(meta_path.read_text())
            if meta['map_available'] and not _committed(state, [map_path]):
                raise RuntimeError('Committed calibration metadata lacks its map')
        else:
            K, meta = fit_cell(grid, train, validation, B, N, mode=mode, cB=cB, cN=cN,
                               baseline=base, adaptive=adaptive, bootstrap=ctx['bootstrap'], L=ctx['L'])
            if meta['nominal_alias'] and K is not None:
                np.testing.assert_allclose(K, original_adaptive, rtol=2e-7, atol=2e-10)
                K = original_adaptive.copy()
                meta['nominal_map_source'] = 'Exact archived v6 public map after factual reconstruction verification.'
            if K is not None:
                rt.atomic_npz(map_path, K=K)
                meta['map_sha256'] = rt.digest(map_path)
                _commit(state, identity_path, map_path)
            save_json(meta_path, meta); _commit(state, identity_path, meta_path)
        metadata.append(meta)
        freeze_files[str(meta_path.relative_to(output))] = rt.digest(meta_path)
        if meta['map_available']:
            freeze_files[str(map_path.relative_to(output))] = rt.digest(map_path)
    barrier_path = output / 'public_variants_frozen.json'
    barrier = dict(name=ctx['name'], cells=36, feasible_cells=sum(m['map_available'] for m in metadata),
                   files=freeze_files, identity_sha256=rt.object_digest(state['identity']),
                   counterfactual_targets_seen_for_fitting=False, all_cells_frozen=True,
                   nominal_reconstruction_errors=errors, nominal_reconstruction_fit_seconds=original_fit_seconds)
    if _committed(state, [barrier_path]):
        saved = json.loads(barrier_path.read_text())
        for key in ('files', 'identity_sha256', 'cells', 'all_cells_frozen'):
            if saved[key] != barrier[key]:
                raise RuntimeError('Frozen calibration maps changed')
    else:
        save_json(barrier_path, barrier); _commit(state, identity_path, barrier_path)
    rt.boundary()
    # The only counterfactual target access starts after the complete public-map barrier.
    condition_reports = {}
    for condition in CONDITIONS:
        rt.boundary()
        query_path = ctx['prior_root'] / 'public' / f"{ctx['name']}_{condition}_queries.npz"
        truth_path = ctx['prior_root'] / 'eval_private' / f"{ctx['name']}_{condition}.npz"
        query_hash = _prior_read(ctx['prior_root'], ctx['prior_state'], query_path)
        truth_hash = _prior_read(ctx['prior_root'], ctx['prior_state'], truth_path)
        with np.load(query_path) as data:
            query = {key: data[key].copy() for key in data.files}
        with np.load(truth_path) as data:
            truth, variance = data['truth'].copy(), data['variance'].copy()
            np.testing.assert_array_equal(query['event_ids'], data['event_ids'])
            references = {key.removeprefix('methodloss_'): _metrics(data[key], truth, variance)
                          for key in data.files if key.startswith('methodloss_') and not key.startswith('methodloss_oracle_')}
        rows = []
        for meta in metadata:
            rt.boundary()
            if not meta['map_available']:
                rows.append(dict(cell=meta['cell'], status='infeasible', metrics=None)); continue
            name = meta['cell']; dest = output / 'evaluations' / f'{name}_{condition}.npz'
            report = dest.with_suffix('.json')
            if _committed(state, [dest, report]):
                rows.append(json.loads(report.read_text())); continue
            started = time.perf_counter()
            with np.load(output / 'public' / f'{name}.npz') as data:
                K = data['K'][query['ids_a'][:, None], query['ids_b']]
            pred = query['mean_b'] + np.einsum('ekij,ej->eki', K, query['observed'] - query['mean_a'])
            loss = np.sum((pred - truth) ** 2, axis=-1)
            if not np.isfinite(loss).all():
                raise RuntimeError('Nonfinite calibration loss')
            metrics = _metrics(loss, truth, variance)
            row = dict(cell=name, status='complete', metrics=metrics,
                       delta_nmse_vs_nominal=metrics['nmse'] - references['adaptive_transport']['nmse'],
                       delta_nmse_vs_cwm=metrics['nmse'] - references['cwm']['nmse'],
                       evaluation_seconds=time.perf_counter() - started,
                       same_observations_and_means_sha256=rt.array_digest(query['observed'], query['mean_a'], query['mean_b']))
            if meta['nominal_alias'] and abs(row['delta_nmse_vs_nominal']) > 1e-10:
                raise AssertionError('Nominal map does not reproduce archived adaptive loss')
            rt.atomic_npz(dest, loss=loss, event_ids=query['event_ids'])
            row['loss_sha256'] = rt.digest(dest)
            save_json(report, row); _commit(state, identity_path, dest, report); rows.append(row)
        condition_reports[condition] = dict(cells=rows, original_v6_baselines=references,
                                            query_sha256=query_hash, evaluation_sha256=truth_hash,
                                            same_observations_and_means_sha256=rt.array_digest(query['observed'], query['mean_a'], query['mean_b']))
    save_json(summary_path, dict(status='complete', name=ctx['name'], regime=regime, seed=seed,
                                 smoke=smoke, cells=metadata, conditions=condition_reports,
                                 primary_condition='q_only', all_36_cells_reported=True,
                                 public_freeze_sha256=rt.digest(barrier_path), identity_sha256=rt.object_digest(state['identity']),
                                 source_hashes=rt.source_hashes(), classification=plan['calibration_sensitivity']['classification'],
                                 original_v6_changed=False, performance_selection=False, completed_utc=rt.utc()))
    _commit(state, identity_path, summary_path)
    rt.verify_prior_v6()
    print('CALIBRATION COMPLETE', ctx['name'], flush=True)


def _distribution(values):
    values = np.asarray(values, dtype=np.float64)
    return dict(n=len(values), mean=None if not len(values) else float(values.mean()),
                std=None if len(values) < 2 else float(values.std(ddof=1)),
                minimum=None if not len(values) else float(values.min()),
                maximum=None if not len(values) else float(values.max()))


def summarize(plan, protocol, smoke=False):
    """Unselected, dataset-level summaries; infeasible cells stay in the table."""
    rt.verify_prior_v6(); validate_config(plan['calibration_sensitivity'])
    allowed = SMOKE_SEEDS if smoke else SEEDS
    datasets = {}; dataset_hashes = {}
    for regime, seeds in allowed.items():
        datasets[regime] = []
        for seed in seeds:
            rt.boundary()
            directory = rt.ART / 'calibration' / f'{regime}_s{seed}'
            path = directory / 'summary.json'; state = json.loads((directory / 'identity.json').read_text())
            if not _committed(state, [path]):
                raise RuntimeError('Uncommitted calibration summary: ' + str(path))
            rt.verify_committed(state)
            identity = state['identity']
            if identity['source_hashes'] != rt.source_hashes() or identity['plan_sha256'] != rt.object_digest(plan):
                raise RuntimeError('Calibration summary source or plan changed')
            if identity['frozen_protocol_sha256'] != (None if protocol is None else rt.object_digest(protocol)):
                raise RuntimeError('Calibration summary protocol changed')
            report = json.loads(path.read_text())
            if report['status'] != 'complete' or not report['all_36_cells_reported']:
                raise RuntimeError('Incomplete calibration dataset')
            datasets[regime].append(report); dataset_hashes[str(path.relative_to(rt.ART))] = rt.digest(path)
    rows = []; baseline_rows = []
    for regime, reports in datasets.items():
        for condition in CONDITIONS:
            names = set(reports[0]['conditions'][condition]['original_v6_baselines'])
            if any(set(r['conditions'][condition]['original_v6_baselines']) != names for r in reports):
                raise RuntimeError('Original baseline registry differs across datasets')
            for method in sorted(names):
                values = [r['conditions'][condition]['original_v6_baselines'][method]['nmse'] for r in reports]
                baseline_rows.append(dict(regime=regime, condition=condition, method=method,
                                           nmse=_distribution(values), source='Original frozen v6 deployable baseline, identical query population.'))
            for mode, cB, cN in cells():
                name = cell_name(mode, cB, cN)
                metrics = []; meta = []; paired = {n: [] for n in names}
                delta = {n: [] for n in names}
                for report in reports:
                    m = next(m for m in report['cells'] if m['cell'] == name); meta.append(m)
                    record = next(r for r in report['conditions'][condition]['cells'] if r['cell'] == name)
                    if record['status'] == 'complete':
                        metrics.append(record['metrics']['nmse'])
                        for method in names:
                            baseline = report['conditions'][condition]['original_v6_baselines'][method]['nmse']
                            paired[method].append(baseline); delta[method].append(record['metrics']['nmse'] - baseline)
                branches = {}
                for m in meta:
                    branch = m.get('selected_branch', 'infeasible')
                    branches[branch] = branches.get(branch, 0) + 1
                rows.append(dict(regime=regime, condition=condition, mode=mode, cB=cB, cN=cN,
                                 cell=name, scheduled_datasets=len(reports), feasible_datasets=len(metrics),
                                 infeasible_datasets=len(reports) - len(metrics), nmse=_distribution(metrics),
                                 original_baseline_nmse_on_same_feasible_datasets={n: _distribution(v) for n, v in paired.items()},
                                 paired_delta_nmse_vs_original_baseline={n: _distribution(v) for n, v in delta.items()},
                                 effective_gamma=[m['effective_gamma'] for m in meta], selected_branch_counts=branches,
                                 correction_infeasible_datasets=sum(not m['original_sample_correction']['feasible'] for m in meta),
                                 nominal_alias=bool(cB == 1 and cN == 1),
                                 fixed_gamma_nominal_alias_exception_datasets=sum(m['fixed_gamma_nominal_alias_exception'] for m in meta),
                                 original_nominal_eigenvalues_floored=sum(m['original_nominal_floor_count'] for m in meta),
                                 denominator_floor_count=sum(m.get('denominator_floor_count', 0) for m in meta),
                                 bootstrap_eigenvalues_floored=sum(m.get('bootstrap_flooring', {}).get('eigenvalues_floored', 0) for m in meta),
                                 fit_seconds=_distribution([m['fit_seconds'] for m in meta])))
    destination = rt.ART / 'reports/calibration_summary.json'
    save_json(destination, dict(status='complete', smoke=smoke, datasets=sum(map(len, datasets.values())),
                                dataset_summary_sha256=dataset_hashes, source_hashes=rt.source_hashes(),
                                protocol_sha256=None if protocol is None else rt.object_digest(protocol),
                                cells=rows, original_baselines=baseline_rows, primary_condition='q_only',
                                classification=plan['calibration_sensitivity']['classification'],
                                aggregation='Mean/std across independent dataset NMSEs; infeasible cells retained. Paired baseline deltas use the identical feasible dataset subset. Descriptive, no best-cell choice or new confirmation.',
                                all_cells_reported=True, performance_selection=False, completed_utc=rt.utc()))
    rt.verify_prior_v6()
    print('CALIBRATION SUMMARY COMPLETE', str(destination), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('extract', 'evaluate'))
    parser.add_argument('--regime', choices=tuple(SEEDS))
    parser.add_argument('--seed', type=int)
    parser.add_argument('--summarize', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--protocol', default=str(rt.PROTOCOL))
    args = parser.parse_args()
    if not args.summarize and (args.stage is None or args.regime is None or args.seed is None):
        parser.error('Provide --stage, --regime and --seed, or --summarize')
    if args.summarize and any(v is not None for v in (args.stage, args.regime, args.seed)):
        parser.error('--summarize cannot be combined with --stage/--regime/--seed')
    plan = json.loads((rt.HERE / 'protocol_plan.json').read_text()); protocol = None
    if args.smoke:
        rt.ensure(rt.ROOT / 'outputs/appearance/smoke')
    else:
        protocol = json.loads(Path(args.protocol).read_text()); rt.verify_protocol(protocol)
        if protocol['plan'] != plan:
            raise RuntimeError('Frozen plan mismatch')
        rt.ensure(protocol.get('artifact_root'))
    try:
        if args.summarize:
            summarize(plan, protocol, args.smoke)
        else:
            (extract if args.stage == 'extract' else evaluate)(args.seed, args.regime, plan, protocol, args.smoke)
    except rt.CheckpointExit:
        raise SystemExit(75)


if __name__ == '__main__':
    main()
