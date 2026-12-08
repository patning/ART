"""Numerical integrity checks for post-confirmation diagnostics."""
from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np

from experiments.appearance import runtime as rt
from experiments.appearance import calibration as cal
from art.transport import fit_transport as fit_adaptive
from art.baselines import fit_transport as fit_baseline
from art.spectral import _rotation


def samples(covariance, n=256, validation=False):
    angle = 2 * np.pi * np.arange(n) / n
    unit = np.sqrt(2 * (n - 1) / n) * np.c_[np.cos(angle), np.sin(angle)]
    values = np.einsum('gij,nj->gni', np.linalg.cholesky(covariance), unit)
    return values * np.sqrt(n / (n - 1)) if validation else values


def fixture(*, L=2., large_calibration=False):
    grid = np.linspace(-1., 1., 9)
    B = np.array([[.12, .025], [.025, .08]])
    N = np.array([[.04, -.005], [-.005, .06]])
    rotation = _rotation(.65 * grid)
    D = np.exp(.8 * grid)[:, None, None] ** 2 * (rotation @ np.diag([1.6, .4]) @ np.swapaxes(rotation, -1, -2))
    if large_calibration:
        B, N = np.eye(2) * .8, np.eye(2) * .3
        D = np.broadcast_to(.1 * np.eye(2), (len(grid), 2, 2))
    train, validation = samples(B + D + N), samples(B + D + N, 320, True)
    baseline = fit_baseline(grid, train, validation, B, N, bootstrap=20, L=L)
    adaptive = fit_adaptive(grid, train, validation, B, N, baseline=baseline, bootstrap=20, L=L)
    return grid, train, validation, B, N, baseline, adaptive


def run():
    rt.ensure()
    checks = {}
    grid, train, validation, B, N, baseline, adaptive = fixture()
    a, b = np.arange(len(grid))[:, None], np.arange(len(grid))[None, :]
    original = adaptive.maps(a, b)['adaptive_transport']
    for mode in cal.MODES:
        K, meta = cal.fit_cell(grid, train, validation, B, N, mode=mode, cB=1., cN=1.,
                               baseline=baseline, adaptive=adaptive, bootstrap=20)
        np.testing.assert_allclose(K, original, rtol=1e-12, atol=3e-12)
        assert meta['nominal_alias'] and not meta['geometry_refitted']
    checks['all_nominal_modes_alias_original_map'] = True

    # The frozen estimator explicitly floors the original covariance when no
    # gamma, even zero, meets the floor. A nominal archive alias must survive
    # this case without silently admitting a non-nominal fixed-gamma refit.
    singular_grid = np.linspace(-1., 1., 9)
    singular_train = np.zeros((len(singular_grid), 256, 2))
    singular_train[..., 0] = np.sqrt(2 * 255 / 256) * np.cos(2 * np.pi * np.arange(256) / 256)
    singular_val = np.zeros((len(singular_grid), 320, 2))
    singular_val[..., 0] = np.sqrt(2) * np.cos(2 * np.pi * np.arange(320) / 320)
    zero = np.zeros((2, 2))
    singular_base = fit_baseline(singular_grid, singular_train, singular_val, zero, zero, bootstrap=20)
    singular_adaptive = fit_adaptive(singular_grid, singular_train, singular_val, zero, zero,
                                    baseline=singular_base, bootstrap=20)
    assert singular_base.model.gamma == 0.
    assert singular_base.model.diagnostics['floor_count'] == len(singular_grid)
    singular_original = singular_adaptive.maps(a, b)['adaptive_transport']
    for mode in cal.MODES:
        K, meta = cal.fit_cell(singular_grid, singular_train, singular_val, zero, zero,
                              mode=mode, cB=1., cN=1., baseline=singular_base,
                              adaptive=singular_adaptive, bootstrap=20)
        np.testing.assert_array_equal(K, singular_original)
        assert meta['status'] == 'complete' and meta['map_available'] and meta['nominal_alias']
        assert not meta['geometry_refitted'] and not meta['original_sample_correction']['feasible']
        assert meta['original_nominal_floor_count'] == len(singular_grid)
        assert meta['fixed_gamma_nominal_alias_exception'] == (mode == 'fixed_gamma_refit')
        assert meta['original_sample_correction']['subtraction_operation'] == 'C - nominal_gamma * (B_input + N_input)'
    K, meta = cal.fit_cell(singular_grid, singular_train, singular_val, zero, zero,
                          mode='fixed_gamma_refit', cB=.5, cN=1., baseline=singular_base,
                          adaptive=singular_adaptive, bootstrap=20)
    assert K is None and meta['status'] == 'infeasible' and not meta['nominal_alias']
    assert not meta['fixed_gamma_nominal_alias_exception']
    checks['singular_nominal_archive_alias_preserved_without_relaxing_perturbed_feasibility'] = True

    A, D, guard = cal.fixed_geometry_components(adaptive)
    K, details = cal.fixed_geometry_map(adaptive, 0., 2.)
    expected = A @ D @ np.linalg.inv(D + 2 * adaptive.N)
    np.testing.assert_allclose(K, expected, rtol=1e-12, atol=3e-12)
    old_selected = adaptive.selected_name
    for cB, cN in [(0., .5), (.5, 2.), (2., 2.)]:
        _, meta = cal.fit_cell(grid, train, validation, B, N, mode='fixed_geometry', cB=cB, cN=cN,
                               baseline=baseline, adaptive=adaptive, bootstrap=20)
        assert meta['physical_A_sha256'] == rt.array_digest(A)
        assert meta['source_D_sha256'] == rt.array_digest(D)
        assert meta['selected_model'] == old_selected
        assert meta['effective_gamma'] == baseline.model.gamma
        assert meta['denominator_positive_definite']
    checks['fixed_geometry_changes_only_uncertainty_weighting'] = True

    g, tr, va, bb, nn, base, guarded = fixture(L=100.)
    assert guarded.selected['rotation_degree'] > 0 and guarded.selected['gain_degree'] > 0
    AA, DD, mask = cal.fixed_geometry_components(guarded)
    assert mask[0, -1]
    companion = guarded.candidates[guarded.diagnostics['guard']['fallback_model']]
    np.testing.assert_array_equal(DD[0, -1], companion['D'][0])
    assert np.max(abs(companion['D'][0] - guarded.selected['D'][0])) > .01
    K, _ = cal.fixed_geometry_map(guarded, .5, 2.)
    manual = (.5 * guarded.B + AA[0, -1] @ companion['D'][0]) @ np.linalg.inv(.5 * guarded.B + companion['D'][0] + 2 * guarded.N)
    np.testing.assert_allclose(K[0, -1], manual, rtol=1e-12, atol=3e-12)
    checks['forced_guard_uses_matching_companion_source_covariance'] = True

    g, tr, va, bb, nn, base, adapt = fixture(large_calibration=True)
    K, meta = cal.fit_cell(g, tr, va, bb, nn, mode='fixed_gamma_refit', cB=2., cN=2.,
                           baseline=base, adaptive=adapt, bootstrap=20)
    assert K is None and meta['status'] == 'infeasible' and not meta['map_available']
    assert meta['original_sample_correction']['minimum_eigenvalue'] < 0
    assert 'refitted_uncertainty' not in meta
    checks['fixed_gamma_rejects_infeasible_covariance_without_flooring'] = True
    K, meta = cal.fit_cell(g, tr, va, bb, nn, mode='recomputed_gamma_refit', cB=2., cN=2.,
                           baseline=base, adaptive=adapt, bootstrap=20)
    assert K is not None and np.isfinite(K).all()
    assert meta['effective_gamma'] < base.model.gamma
    assert len(meta['adaptive_diagnostics']['candidates']) == 16
    checks['full_refit_reselects_gamma_and_all_sixteen_models'] = True
    K, meta = cal.fit_cell(g, tr, va, bb, nn, mode='fixed_gamma_refit', cB=.5, cN=.5,
                           baseline=base, adaptive=adapt, bootstrap=20)
    assert K is not None and meta['effective_gamma'] == base.model.gamma
    np.testing.assert_allclose(meta['B_effective'], .5 * base.model.gamma * bb)
    np.testing.assert_allclose(meta['N_effective'], .5 * base.model.gamma * nn)
    assert meta['refitted_uncertainty']['floor_count'] == 0
    assert meta['bootstrap_flooring']['replicates'] == 20
    checks['feasible_fixed_gamma_refit_retains_effective_scaling_and_reports_bootstrap'] = True

    # Weighting-only cells remain meaningful when covariance subtraction would
    # be infeasible: their physical source covariance is explicitly held fixed.
    K, meta = cal.fit_cell(g, tr, va, bb, nn, mode='fixed_geometry', cB=2., cN=2.,
                           baseline=base, adaptive=adapt, bootstrap=20)
    assert K is not None and not meta['original_sample_correction']['feasible']
    assert meta['denominator_positive_definite'] and meta['denominator_floor_count'] == 0
    checks['fixed_geometry_distinguishes_positive_denominator_from_subtraction_infeasibility'] = True

    signatures = inspect.signature(cal.fit_cell).parameters
    assert set(signatures) == {'grid', 'train', 'validation', 'B', 'N', 'mode', 'cB', 'cN', 'baseline', 'adaptive', 'bootstrap', 'L'}
    assert len(cal.cells()) == 36
    assert len({cal.cell_name(*values) for values in cal.cells()}) == 36
    json.dumps(cal.native(meta), allow_nan=False)
    assert not K.dtype.hasobject
    # Simple independent loss/normalization fixture checks the evaluator unit.
    truth = np.zeros((2, 3, 2)); variance = np.ones((2, 3)) * 2
    metrics = cal._metrics(np.ones((2, 3)), truth, variance)
    assert metrics['nmse'] == .5 and metrics['mse'] == 1. and metrics['r2'] is None
    checks['declared_grid_public_fitter_and_normalization'] = True
    return checks


