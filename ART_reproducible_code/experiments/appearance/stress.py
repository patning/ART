"""Identification stress study with CPU-only numerical fitting.

This module owns a synthetic *residual* experiment, not a learned predictor.
Fitting sees grid, factual train/validation residuals, common B,N, and a
declared smoothness bound. Private geometry is used to generate observations
and, after committing all public maps, to evaluate risks/recovery diagnostics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np

from . import runtime as rt
from art.baselines import PUBLIC_METHODS as BASELINE_METHODS
from art.baselines import fit_transport as fit_baselines
from art.transport import PUBLIC_METHODS as ADAPTIVE_METHODS
from art.transport import fit_transport as fit_adaptive

PUBLIC_METHODS = BASELINE_METHODS + ADAPTIVE_METHODS
ORACLE_METHODS = ('oracle_known_moments', 'oracle_physical_transport')


def native(value):
    if isinstance(value, dict):
        return {str(k): native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [native(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def proposal():
    return json.loads((Path(__file__).parent / 'protocol_plan.json').read_text())['stress']


def _world_key(case):
    # Both declared-L versions deliberately share factual and evaluation data.
    return {k: case[k] for k in ('mechanism', 'delta', 'G', 'n_train', 'n_validation', 'angle_law')}


def _short_hash(value):
    return hashlib.sha256(json.dumps(native(value), sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()[:16]


def cases(plan):
    """Deduplicate actual cells while preserving all prespecified plot panels."""
    indexed = {}

    def add(mechanism, delta, G, n, nv, angle, L, panel, budget):
        cell = dict(mechanism=mechanism, delta=float(delta), G=int(G),
                    n_train=int(n), n_validation=int(nv), angle_law=angle,
                    declared_L=float(L))
        key = _short_hash(cell)
        if key not in indexed:
            cell.update(case_id=key, panels=[])
            indexed[key] = cell
        indexed[key]['panels'].append(dict(panel=panel, budget=budget))

    s = plan['sample_slice']
    for mechanism in s['mechanisms'] + ['constant']:
        ds = s['constant_anisotropy'] if mechanism == 'constant' else s['anisotropy']
        for delta in ds:
            for n in s['covariance_per_action']:
                add(mechanism, delta, s['grid_size'], n, s['validation_per_action'],
                    'ordinary', plan['ordinary_geometry']['declared_L'],
                    'sample_anisotropy', 'fixed_grid_and_validation')
    s = plan['grid_slice']
    for mechanism in s['mechanisms']:
        for delta in s['anisotropy']:
            for G in s['grid_sizes']:
                nv = s['nominal_total_validation'] // G
                for arm, n in [('fixed_per_action', s['fixed_per_action']),
                               ('approximately_fixed_total', s['nominal_total_covariance'] // G)]:
                    add(mechanism, delta, G, n, nv, 'ordinary',
                        plan['ordinary_geometry']['declared_L'], 'grid_budget', arm)
    s = plan['winding_slice']
    for delta in s['anisotropy']:
        for G in s['grid_sizes']:
            for L in s['declared_L']:
                add(s['mechanism'], delta, G, s['covariance_per_action'],
                    s['nominal_total_validation'] // G, 'winding', L,
                    'winding_aliasing', 'valid_bound' if L >= s['true_L'] else 'misspecified_bound')
    return list(indexed.values())


def smoke_cases(plan):
    full = cases(plan)
    specifications = [
        ('constant', .5, 33, 16, 'ordinary', 2.),
        ('gain_rotation', .1, 33, 16, 'ordinary', 2.),
        ('rotation', .5, 9, 128, 'winding', 13.),
        ('rotation', .5, 9, 128, 'winding', 2.),
    ]
    return [next(c for c in full if tuple(c[k] for k in
            ('mechanism', 'delta', 'G', 'n_train', 'angle_law', 'declared_L')) == spec)
            for spec in specifications]


def rng(seed, case, namespace):
    entropy = hashlib.sha256(json.dumps(dict(seed=int(seed), case=_world_key(case),
                   namespace=namespace), sort_keys=True, separators=(',', ':')).encode()).digest()
    return np.random.default_rng(np.random.SeedSequence(np.frombuffer(entropy, dtype='<u4')))


def rotation(angle):
    angle = np.asarray(angle)
    c, s = np.cos(angle), np.sin(angle)
    return np.stack((c, -s, s, c), axis=-1).reshape(angle.shape + (2, 2))


def mv(matrix, vector):
    return np.einsum('...ij,...j->...i', matrix, vector)


def geometry(case):
    grid = np.linspace(-1., 1., case['G'])
    if case['mechanism'] == 'constant':
        angle = np.zeros_like(grid)
        true_L = 0.
    elif case['angle_law'] == 'winding':
        angle = 4 * np.pi * grid
        true_L = 4 * np.pi
    else:
        angle = .8 * grid + .3 * np.sin(np.pi * grid)
        true_L = .8 + .3 * np.pi
    gain = np.exp(.3 * grid) if case['mechanism'] == 'gain_rotation' else np.ones_like(grid)
    spectrum = np.diag([1. + case['delta'], 1. - case['delta']])
    Q = rotation(angle)
    D = gain[:, None, None] ** 2 * (Q @ spectrum @ np.swapaxes(Q, -1, -2))
    return dict(grid=grid, angle=angle, gain=gain, spectrum=spectrum, Q=Q, D=D, true_L=true_L)


def _components(seed, case, namespace, n, B, N):
    physical_rng = rng(seed, case, namespace + ':physical')
    phase = physical_rng.uniform(0., 2 * np.pi, n)
    radius = 2 * np.sqrt(physical_rng.uniform(size=n))
    xi = radius[:, None] * np.stack((np.cos(phase), np.sin(phase)), -1)
    xi *= np.sqrt([1. + case['delta'], 1. - case['delta']])
    e = rng(seed, case, namespace + ':shared_error').multivariate_normal(np.zeros(2), B, n)
    nu = rng(seed, case, namespace + ':readout_noise').multivariate_normal(np.zeros(2), N, n)
    return xi, e, nu


def event_ids(seed, case, namespace, n):
    key = _short_hash(_world_key(case))
    return np.asarray([f'v7stress:{key}:s{seed}:{namespace}:{i}' for i in range(n)])


def factual_arrays(seed, case, B, N):
    """Return only public factual fitting data and split identities."""
    private_world = geometry(case)
    out = dict(grid=private_world['grid'])
    for label, count in [('train', case['n_train']), ('validation', case['n_validation'])]:
        ids = np.repeat(np.arange(case['G']), count)
        xi, e, nu = _components(seed, case, label, len(ids), B, N)
        physical = private_world['gain'][ids, None] * mv(private_world['Q'][ids], xi)
        out[label] = (e + physical + nu).reshape(case['G'], count, 2)
        out[label + '_event_ids'] = event_ids(seed, case, label, len(ids))
    return out


def evaluation_arrays(seed, case, B, N, events, alternatives):
    """Privileged paired targets: caller must first commit every public map."""
    private_world = geometry(case)
    G = case['G']
    a = rng(seed, case, 'test:source_actions').integers(G, size=events)
    k = min(alternatives, G - 1)
    qr = rng(seed, case, 'test:target_actions')
    b = np.stack([qr.choice(np.delete(np.arange(G), ai), size=k, replace=False) for ai in a])
    xi, e, nu = _components(seed, case, 'test', events, B, N)
    physical_a = private_world['gain'][a, None] * mv(private_world['Q'][a], xi)
    physical_b = private_world['gain'][b, None] * mv(private_world['Q'][b], xi[:, None, :])
    return dict(a=a, b=b, observed=e + physical_a + nu, target=e[:, None, :] + physical_b,
                variance=2 * private_world['gain'][b] ** 2,
                event_ids=event_ids(seed, case, 'test', events))


def exact_moments(case, B, N):
    """Evaluator-only known second moments and privileged benchmark matrices."""
    world = geometry(case)
    Q, g, D = world['Q'], world['gain'], world['D']
    A = (g[None, :] / g[:, None])[..., None, None] * (Q[None, :] @ np.swapaxes(Q[:, None], -1, -2))
    cross = B + A @ D[:, None]
    source = B + D + N
    target = B + D
    known = cross @ np.linalg.inv(source)[:, None]
    return dict(source=source, target=target, cross=cross,
                variance=np.broadcast_to(2 * g[None, :] ** 2, (len(g), len(g))),
                oracle_known_moments=known, oracle_physical_transport=A)


def analytic_loss(maps, moments):
    C, T, S = moments['source'], moments['target'], moments['cross']
    value = np.trace(maps @ C[:, None] @ np.swapaxes(maps, -1, -2), axis1=-2, axis2=-1)
    value -= 2 * np.einsum('abij,abij->ab', maps, S)
    value += np.trace(T, axis1=-2, axis2=-1)[None, :]
    if np.min(value) < -1e-9:
        raise ArithmeticError('Negative analytical mean squared error')
    return np.maximum(value, 0.)


def frame_diagnostics(case, public):
    world = geometry(case)
    ref = int(np.argmin(abs(world['grid'])))
    true_relative = world['Q'] @ world['Q'][ref].T
    rows = {}
    for name, Q in [('baseline', public['baseline_Q']), ('adaptive_selected', public['selected_Q'])]:
        fitted_relative = Q @ Q[ref].T
        discrepancy = fitted_relative @ np.swapaxes(true_relative, -1, -2)
        angle = np.arctan2(discrepancy[:, 1, 0], discrepancy[:, 0, 0])
        # Axial error hides sign ambiguity; report it alongside full SO(2) error.
        axis = np.angle(np.exp(2j * angle)) / 2
        rows[name] = dict(mean_abs_angle_error_rad=float(np.mean(abs(angle))),
                          rms_angle_error_rad=float(np.sqrt(np.mean(angle ** 2))),
                          mean_abs_axis_error_mod_pi_rad=float(np.mean(abs(axis))),
                          max_abs_angle_error_rad=float(np.max(abs(angle))))
    eig = np.linalg.eigvalsh(public['baseline_D'])
    true_eig = np.linalg.eigvalsh(world['D'])
    return dict(privileged_evaluator_only=True, true_spectrum_trace=2.,
                unit_gain_true_eigengap=2 * case['delta'],
                trace_relative_true_eigengap=case['delta'],
                true_minimum_eigengap=float(np.min(true_eig[:, 1] - true_eig[:, 0])),
                corrected_minimum_eigengap=float(np.min(eig[:, 1] - eig[:, 0])),
                corrected_median_eigengap=float(np.median(eig[:, 1] - eig[:, 0])),
                supplied_bound_valid=bool(case['declared_L'] >= world['true_L']),
                true_smoothness_L=world['true_L'], declared_smoothness_L=case['declared_L'],
                axial_identification_possible=bool(case['delta'] > 0),
                interpretation='Frame recovery is not identified at delta=0. Axial error alone does not detect an incorrect sign lift. Neither diagnostic enters fitting.',
                frames=rows)


def _committed(state, path):
    return str(path.relative_to(rt.ART)) in state['committed_files']


def _save(path, value):
    rt.atomic_json(path, native(value))


def _status(name, stage, **extra):
    _save(rt.ART / 'execution' / (name + '.json'),
          dict(name=name,stage=stage,time=rt.utc(),**extra))


def run_case(seed, case, plan, protocol=None, smoke=False):
    rt.boundary()
    started = time.monotonic()
    base = rt.ART / 'stress'
    for part in ('manifests', 'public', 'eval_private', 'reports'):
        (base / part).mkdir(parents=True, exist_ok=True)
    name = f"stress_{case['case_id']}_s{seed}"
    identity_path = base / 'manifests' / (name + '_identity.json')
    manifest_path = base / 'manifests' / (name + '.json')
    public_path = base / 'public' / (name + '.npz')
    freeze_path = base / 'public' / (name + '_frozen.json')
    report_path = base / 'reports' / (name + '.json')
    loss_path = base / 'eval_private' / (name + '_losses.npz')
    identity = dict(format=1, name=name, stage='stress', seed=seed, case=case, smoke=smoke,
                    plan_sha256=rt.object_digest(plan), source_hashes=rt.source_hashes(),
                    frozen_protocol_sha256=None if protocol is None else rt.object_digest(protocol))
    state = rt.bind_identity(identity_path, identity)
    rt.verify_committed(state)
    if manifest_path.exists():
        done = json.loads(manifest_path.read_text())
        if done.get('status') == 'complete':
            if done['identity_sha256'] != rt.object_digest(identity):
                raise RuntimeError('Stress completion identity differs')
            if not all(_committed(state, p) for p in (public_path,freeze_path,report_path,loss_path)):
                raise RuntimeError('Stress completion lacks committed artifacts')
            print('STRESS ALREADY COMPLETE', name, flush=True)
            return done
    B = np.asarray(plan['model']['shared_error_covariance'], dtype=float)
    N = np.asarray(plan['model']['readout_noise_covariance'], dtype=float)
    G = case['G']
    if _committed(state, public_path) and _committed(state, freeze_path):
        frozen = json.loads(freeze_path.read_text())
        if frozen['fit_sha256'] != rt.digest(public_path):
            raise RuntimeError('Stress frozen public fit hash differs')
    else:
        _status(name, 'stress_factual_fit')
        data = factual_arrays(seed, case, B, N)
        if set(data['train_event_ids']) & set(data['validation_event_ids']):
            raise AssertionError('Factual split identities overlap')
        count = plan['smoke']['bootstrap'] if smoke else plan['bootstrap']
        fit_started = time.perf_counter()
        baseline = fit_baselines(data['grid'], data['train'], data['validation'], B, N,
                                 bootstrap=count, L=case['declared_L'])
        baseline_seconds = time.perf_counter() - fit_started
        fit_started = time.perf_counter()
        adaptive = fit_adaptive(data['grid'], data['train'], data['validation'], B, N,
                                baseline=baseline, bootstrap=count, L=case['declared_L'])
        adaptive_seconds = time.perf_counter() - fit_started
        aa, bb = np.arange(G)[:, None], np.arange(G)[None, :]
        fit_started = time.perf_counter()
        allmaps = baseline.maps(aa, bb)
        allmaps.update(adaptive.maps(aa, bb))
        maps_seconds = time.perf_counter() - fit_started
        if set(allmaps) != set(PUBLIC_METHODS):
            raise AssertionError('Unregistered stress method')
        public = dict(grid=data['grid'], B_input=B, N_input=N,
                      B_effective=baseline.model.B, N_effective=baseline.model.N,
                      baseline_Q=baseline.Q, baseline_D=baseline.model.D,
                      selected_Q=adaptive.selected['Q'], selected_D=adaptive.selected['D'],
                      raw_path_unresolved=baseline.query_unresolved(aa, bb),
                      adaptive_fallback=adaptive.query_unresolved(aa, bb),
                      train_event_ids=data['train_event_ids'],
                      validation_event_ids=data['validation_event_ids'],
                      **{'map_' + k:v for k,v in allmaps.items()},
                      **{'adaptive_' + k:v for k,v in adaptive.array_state().items()})
        if _committed(state, public_path):
            with np.load(public_path) as previous:
                if set(previous.files) != set(public) or any(not np.array_equal(previous[k],v) for k,v in public.items()):
                    raise RuntimeError('Recomputed stress maps differ from committed public maps')
        else:
            rt.atomic_npz(public_path, **public)
            rt.commit_file(state, identity_path, public_path)
        frozen = dict(identity_sha256=rt.object_digest(identity), fit_sha256=rt.digest(public_path),
                      fitting_complete=True, counterfactual_targets_seen_for_fitting=False,
                      fitting_inputs=['grid','factual_train','factual_validation','B_input','N_input','declared_L'],
                      transport=dict(baseline=baseline.diagnostics, adaptive=adaptive.diagnostics),
                      means='Exactly zero shared mean in a direct centered residual experiment.',
                      calibration='Known B,N supplied identically; factual feasibility gamma unchanged.',
                      factual_train_sha256=rt.array_digest(data['train']),
                      factual_validation_sha256=rt.array_digest(data['validation']),
                      transport_timing=dict(baseline_family_fit_seconds=baseline_seconds,
                          adaptive_incremental_fit_seconds=adaptive_seconds,
                          all_supported_maps_seconds=maps_seconds,
                          scope='Single CPU invocation, family-level wall time. Adaptive reuses baseline preparation. Not a standalone speedup comparison.'),
                      frozen_utc=rt.utc())
        _save(freeze_path, frozen)
        rt.commit_file(state, identity_path, freeze_path)
        del baseline, adaptive, data, public, allmaps
    # This persisted barrier precedes all test generation, oracle maps, and risk.
    if not frozen['fitting_complete'] or frozen['counterfactual_targets_seen_for_fitting']:
        raise AssertionError('Invalid public/private evaluation barrier')
    if frozen['identity_sha256'] != rt.object_digest(identity):
        raise RuntimeError('Frozen stress fit identity differs')
    rt.boundary()
    _status(name, 'stress_public_fit_frozen_private_evaluation')
    if not (_committed(state, report_path) and _committed(state, loss_path)):
        with np.load(public_path) as saved:
            public = {k:saved[k] for k in saved.files}
        events = plan['smoke']['test_events'] if smoke else plan['evaluation']['test_events']
        data = evaluation_arrays(seed, case, B, N, events, plan['evaluation']['alternatives'])
        test_ids = set(data['event_ids'])
        if test_ids & (set(public['train_event_ids']) | set(public['validation_event_ids'])):
            raise AssertionError('Private test events overlap factual fitting events')
        moments = exact_moments(case, B, N)
        maps = {m:public['map_' + m] for m in PUBLIC_METHODS}
        maps.update({m:moments[m] for m in ORACLE_METHODS})
        rows, losses, scoring_seconds = [], {}, {}
        a, b = data['a'][:, None], data['b']
        offdiag = ~np.eye(G, dtype=bool)
        for method, mapping in maps.items():
            rt.boundary()
            score_started = time.perf_counter()
            prediction = mv(mapping[a, b], data['observed'][:, None, :])
            loss = np.sum((prediction-data['target']) ** 2, axis=-1)
            if not np.isfinite(loss).all():
                raise ArithmeticError('Nonfinite stress loss ' + method)
            exact = analytic_loss(mapping, moments)
            rows.append(dict(method=method, deployable=method in PUBLIC_METHODS,
                oracle=method in ORACLE_METHODS, mse=float(loss.mean()),
                nmse=float(loss.sum()/data['variance'].sum()),
                mean_query_normalized_squared_error=float(np.mean(loss/data['variance'])),
                exact_query_nmse=float(exact[a,b].sum()/data['variance'].sum()),
                exact_population_nmse=float(exact[offdiag].sum()/moments['variance'][offdiag].sum()),
                events=events, alternatives=b.shape[1]))
            # Keep every paired query loss so event-cluster analyses remain possible.
            losses[method] = loss
            scoring_seconds[method] = time.perf_counter()-score_started
        raw = public['raw_path_unresolved'][a,b]
        fallback = public['adaptive_fallback'][a,b]
        contrast = losses['adaptive_no_guard'] - losses['adaptive_transport']
        adaptive_diagnostics = frozen['transport']['adaptive']
        guard = dict(raw_path_unresolved_fraction=float(raw.mean()),
                     adaptive_fallback_fraction=float(fallback.mean()),
                     paired_no_guard_minus_guard_mse=float(contrast.mean()),
                     paired_no_guard_minus_guard_nmse=float(contrast.sum()/data['variance'].sum()),
                     helped_query_fraction=float(np.mean(contrast > 1e-12)),
                     harmed_query_fraction=float(np.mean(contrast < -1e-12)),
                     unchanged_query_fraction=float(np.mean(abs(contrast) <= 1e-12)),
                     fallback_queries=int(fallback.sum()), total_queries=int(fallback.size),
                     contrast_interpretation='Positive no_guard-minus-guard means the guard helps; negative means it hurts. Paired on the same events and alternatives.')
        if fallback.any():
            guard['fallback_only_no_guard_minus_guard_mse'] = float(contrast[fallback].mean())
        else:
            guard['fallback_only_no_guard_minus_guard_mse'] = None
        rt.atomic_npz(loss_path, **{'loss_' + k:v for k,v in losses.items()},
                      variance=data['variance'], source_action=data['a'], target_action=data['b'],
                      event_ids=data['event_ids'], raw_path_unresolved=raw, adaptive_fallback=fallback,
                      guard_paired_difference=contrast)
        rt.commit_file(state, identity_path, loss_path)
        _save(report_path, dict(name=name, case=case, seed=seed, smoke=smoke, metrics=rows,
            public_fit_sha256=rt.digest(public_path), public_freeze_sha256=rt.digest(freeze_path),
            private_losses_sha256=rt.digest(loss_path), selected_model=adaptive_diagnostics['selected_model'],
            selected_branch=adaptive_diagnostics['selected_branch'],
            selected_gain_degree=adaptive_diagnostics['selected_degrees']['gain'],
            selected_rotation_degree=adaptive_diagnostics['selected_degrees']['rotation'],
            guard=guard, recovery=frame_diagnostics(case, public),
            budgets=dict(train_per_action=case['n_train'], train_total=G*case['n_train'],
                         validation_per_action=case['n_validation'], validation_total=G*case['n_validation'],
                         events=events, alternatives=b.shape[1],
                         nominal_grid_training_total=plan['grid_slice']['nominal_total_covariance'],
                         nominal_grid_validation_total=plan['grid_slice']['nominal_total_validation']),
            transport_timing=frozen['transport_timing'], scoring_seconds=scoring_seconds,
            oracle_interpretation='Known-moment optimal linear K and true physical A are privileged evaluator diagnostics. Known-moment K has exact population-optimal linear risk, not a guarantee of smallest realized sample error.',
            technical_validity=True, test_based_selection=False))
        rt.commit_file(state, identity_path, report_path)
    report = json.loads(report_path.read_text())
    done = dict(status='complete', stage='stress', name=name, seed=seed, case=case, smoke=smoke,
                identity_sha256=rt.object_digest(identity), source_hashes=identity['source_hashes'],
                protocol_sha256=identity['frozen_protocol_sha256'], report_sha256=rt.digest(report_path),
                public_freeze_sha256=rt.digest(freeze_path),
                metrics=report['metrics'], guard=report['guard'],
                selected_model=report['selected_model'], selected_branch=report['selected_branch'],
                technical_validity=True, performance_gate_used=False,
                completed_utc=rt.utc(), invocation_elapsed_seconds=time.monotonic()-started,
                platform=platform.platform())
    _save(manifest_path, done)
    _status(name, 'stress_complete')
    print('STRESS COMPLETE', name, report['selected_model'], flush=True)
    return done


def summarize(plan, protocol=None, smoke=False):
    """Descriptive within-cell replication summaries; never pool stress worlds."""
    base = rt.ART / 'stress'
    selected_cases = smoke_cases(plan) if smoke else cases(plan)
    seeds = [plan['smoke']['seed']] if smoke else plan['seeds']
    expected = len(selected_cases)*len(seeds)
    cellrows, missing, records, total = [], [], [], 0
    for case in selected_cases:
        reports = []
        for seed in seeds:
            name = f"stress_{case['case_id']}_s{seed}"
            manifest = base / 'manifests' / (name+'.json')
            if not manifest.exists():
                missing.append(name)
                continue
            done = json.loads(manifest.read_text())
            if done.get('status') != 'complete':
                missing.append(name)
                continue
            state = json.loads((base/'manifests'/(name+'_identity.json')).read_text())
            if state['identity']['case'] != case or state['identity']['seed'] != seed or state['identity']['smoke'] != smoke:
                raise RuntimeError('Stress summary case/seed identity mismatch')
            if done['identity_sha256'] != rt.object_digest(state['identity']):
                raise RuntimeError('Stress summary completion identity mismatch')
            if state['identity']['plan_sha256'] != rt.object_digest(plan):
                raise RuntimeError('Stress summary found a different plan')
            if state['identity']['source_hashes'] != rt.source_hashes():
                raise RuntimeError('Stress summary source identity mismatch')
            expected_protocol = None if protocol is None else rt.object_digest(protocol)
            if state['identity']['frozen_protocol_sha256'] != expected_protocol:
                raise RuntimeError('Stress summary protocol identity mismatch')
            rt.verify_committed(state)
            path = base/'reports'/(name+'.json')
            if rt.digest(path) != done['report_sha256']:
                raise RuntimeError('Stress report differs from completion')
            reports.append(json.loads(path.read_text()))
            records.append(reports[-1])
            total += 1
        if not reports:
            continue
        metrics = {}
        for method in PUBLIC_METHODS+ORACLE_METHODS:
            values = [next(r for r in report['metrics'] if r['method'] == method) for report in reports]
            entry = dict(deployable=method in PUBLIC_METHODS, oracle=method in ORACLE_METHODS)
            for metric in ('mse','nmse','exact_query_nmse','exact_population_nmse'):
                arr = np.asarray([v[metric] for v in values])
                entry[metric+'_mean'] = float(arr.mean())
                entry[metric+'_seed_sd'] = None if len(arr)<2 else float(arr.std(ddof=1))
            metrics[method] = entry
        branches, selected = {}, {}
        for report in reports:
            branch, model = report['selected_branch'], report['selected_model']
            branches[branch] = branches.get(branch,0)+1
            selected[model] = selected.get(model,0)+1
        guard = {k:float(np.mean([r['guard'][k] for r in reports])) for k in (
            'raw_path_unresolved_fraction','adaptive_fallback_fraction',
            'paired_no_guard_minus_guard_mse','paired_no_guard_minus_guard_nmse',
            'helped_query_fraction','harmed_query_fraction')}
        cellrows.append(dict(case=case, replications=len(reports), required_replications=len(seeds),
                         complete=len(reports)==len(seeds), metrics=metrics,
                         branch_counts=branches, selected_model_counts=selected, guard=guard,
                         replication_reports=[r['name'] for r in reports]))
    answer = dict(schema_version=1, stage='stress', status='complete' if total==expected else 'partial',
                  smoke=smoke, expected_fits=expected, completed_fits=total, missing=missing,
                  cells=cellrows, records=records, interpretation=plan['evaluation']['inference'],
                  protocol_sha256=None if protocol is None else rt.object_digest(protocol),
                  source_hashes=rt.source_hashes(), generated_utc=rt.utc())
    (base/'reports').mkdir(parents=True,exist_ok=True)
    _save(base/'reports'/'summary.json', answer)
    _save(rt.ART/'reports'/'stress_summary.json', answer)
    print('STRESS SUMMARY',total,'/',expected,flush=True)
    return answer


def shard_outputs(index, workers, smoke=False):
    """Return this shard's immutable completed artifacts for the launcher."""
    if workers < 1 or not 0 <= index < workers:
        raise ValueError('Invalid stress shard')
    plan = json.loads((rt.HERE/'protocol_plan.json').read_text())['stress']
    cell_list = smoke_cases(plan) if smoke else cases(plan)
    seeds = [plan['smoke']['seed']] if smoke else plan['seeds']
    output = []
    for number, (case, seed) in enumerate((c,s) for c in cell_list for s in seeds):
        if number % workers != index:
            continue
        name = f"stress_{case['case_id']}_s{seed}"
        identity_path = rt.ART/'stress'/'manifests'/(name+'_identity.json')
        path = rt.ART/'stress'/'manifests'/(name+'.json')
        if not path.exists() or not identity_path.exists():
            raise RuntimeError('Incomplete stress shard: '+name)
        done = json.loads(path.read_text())
        state = json.loads(identity_path.read_text())
        if done.get('status') != 'complete' or done['identity_sha256'] != rt.object_digest(state['identity']):
            raise RuntimeError('Invalid stress completion: '+name)
        if state['identity']['case'] != case or state['identity']['seed'] != seed or state['identity']['smoke'] != smoke:
            raise RuntimeError('Stress shard identity changed: '+name)
        if state['identity']['source_hashes'] != rt.source_hashes() or state['identity']['plan_sha256'] != rt.object_digest(plan):
            raise RuntimeError('Stress shard source/plan identity changed: '+name)
        rt.verify_committed(state)
        report_path = rt.ART/'stress'/'reports'/(name+'.json')
        if rt.digest(report_path) != done['report_sha256']:
            raise RuntimeError('Stress shard report hash changed: '+name)
        output.extend([identity_path,path])
        output.extend(rt.ART/relative for relative in sorted(state['committed_files']))
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--index', type=int, default=0)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--case', help='Optional frozen case ID; does not change its budget')
    parser.add_argument('--seed', type=int, help='Optional registered replication seed')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--summarize', action='store_true')
    parser.add_argument('--protocol', default=str(rt.PROTOCOL))
    args = parser.parse_args()
    whole_plan = json.loads((rt.HERE/'protocol_plan.json').read_text())
    plan = whole_plan['stress']
    protocol = None
    if args.smoke:
        rt.ensure(rt.ROOT/'outputs/appearance'/'smoke')
    else:
        protocol = json.loads(Path(args.protocol).read_text())
        rt.verify_protocol(protocol)
        if protocol['plan'] != whole_plan:
            raise RuntimeError('Stress frozen plan mismatch')
        rt.ensure(protocol.get('artifact_root'))
    if args.summarize:
        summarize(plan,protocol,args.smoke)
        return
    if args.workers < 1 or not 0 <= args.index < args.workers:
        raise ValueError('Require workers>=1 and 0<=index<workers')
    cell_list = smoke_cases(plan) if args.smoke else cases(plan)
    seeds = [plan['smoke']['seed']] if args.smoke else plan['seeds']
    if args.case is not None:
        cell_list = [c for c in cell_list if c['case_id'] == args.case]
        if not cell_list:
            raise ValueError('Unregistered stress case')
    if args.seed is not None:
        if args.seed not in seeds:
            raise ValueError('Unregistered stress replication seed')
        seeds = [args.seed]
    jobs = [(c,s) for c in cell_list for s in seeds]
    for index,(case,seed) in enumerate(jobs):
        if index % args.workers == args.index:
            run_case(seed,case,plan,protocol,args.smoke)


if __name__ == '__main__':
    try:
        main()
    except rt.CheckpointExit:
        raise SystemExit(75)
