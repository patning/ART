"""Independent mechanism fixtures for the factual-only adaptive transport.

Run: python -m unittest discover -s tests -v
Fixtures provide factual covariance observations to the fitter. Known target
couplings are used exclusively below, to check the returned public estimator.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from art.transport import PUBLIC_METHODS, fit_transport
from art.baselines import fit_transport as fit_baseline
from art.spectral import _rotation


def _samples(covariance, n=256):
    """Deterministic zero-mean samples with exactly specified unbiased moments."""
    t = 2 * np.pi * np.arange(n) / n
    unit = np.sqrt(2 * (n - 1) / n) * np.c_[np.cos(t), np.sin(t)]
    roots = np.linalg.cholesky(covariance)
    return np.einsum('gij,nj->gni', roots, unit)


def _fit(grid, covariance, B, N, **kwargs):
    train = _samples(covariance)
    # Validation second moments equal the desired covariance (divisor n).
    # Its deterministic design supplies an exact expected quasi-score fixture.
    validation = _samples(covariance, 320) * np.sqrt(320 / 319)
    return fit_transport(grid, train, validation, B, N, bootstrap=20, **kwargs)


def audit():
    grid = np.linspace(-1, 1, 17)
    G = len(grid)
    B = np.array([[.12, .025], [.025, .08]])
    N = np.array([[.04, -.005], [-.005, .06]])
    shape = np.array([[1.3, .2], [.2, .5]])
    a = np.array([0, 3, 8, 15])
    b = np.array([16, 13, 8, 1])
    output = {}

    constant_D = np.broadcast_to(shape, (G, 2, 2))
    constant = _fit(grid, B + constant_D + N, B, N)
    assert constant.selected_name == 'identity', constant.diagnostics
    expected = (B + shape) @ np.linalg.inv(B + shape + N)
    np.testing.assert_allclose(constant.maps(a, b)['adaptive_transport'], np.broadcast_to(expected, (len(a), 2, 2)), atol=2e-12)
    np.testing.assert_allclose(constant.maps(a, b)['adaptive_no_calibration'], np.broadcast_to(np.eye(2), (len(a), 2, 2)), atol=2e-12)
    output['constant_selects_identity_and_exact_denoiser'] = True

    gain = np.exp(.4 * grid)
    gain_D = gain[:, None, None] ** 2 * shape
    gain_fit = _fit(grid, B + gain_D + N, B, N)
    assert gain_fit.selected_name == 'gain_d1', gain_fit.diagnostics
    physical = (gain[b] / gain[a])[:, None, None] * np.eye(2)
    expected = (B + physical @ gain_D[a]) @ np.linalg.inv(B + gain_D[a] + N)
    np.testing.assert_allclose(gain_fit.maps(a, b)['adaptive_transport'], expected, atol=2e-12)
    output['positive_gain_retained_with_exact_calibration'] = True

    Q = _rotation(.65 * grid)
    lam = np.diag([1.6, .4])
    rotation_D = Q @ lam @ np.swapaxes(Q, -1, -2)
    rotation = _fit(grid, B + rotation_D + N, B, N)
    assert rotation.selected_name == 'rotation_d1', rotation.diagnostics
    physical = Q[b] @ np.swapaxes(Q[a], -1, -2)
    expected = (B + physical @ rotation_D[a]) @ np.linalg.inv(B + rotation_D[a] + N)
    np.testing.assert_allclose(rotation.maps(a, b)['adaptive_no_guard'], expected, atol=2e-12)
    output['linear_rotation_selects_minimal_degree_and_exact_map'] = True

    joint_D = gain[:, None, None] ** 2 * rotation_D
    joint = _fit(grid, B + joint_D + N, B, N)
    assert joint.selected_name == 'gain_d1_rotation_d1', joint.diagnostics
    physical = (gain[b] / gain[a])[:, None, None] * (Q[b] @ np.swapaxes(Q[a], -1, -2))
    expected = (B + physical @ joint_D[a]) @ np.linalg.inv(B + joint_D[a] + N)
    np.testing.assert_allclose(joint.maps(a, b)['adaptive_no_guard'], expected, atol=3e-12)
    output['gain_and_rotation_jointly_preserved'] = True

    guarded = _fit(grid, B + joint_D + N, B, N, L=100.)
    assert guarded.selected_name == joint.selected_name
    companion = guarded.candidates['gain_d1']
    expected_fallback = (B + (companion['gain'][b] / companion['gain'][a])[:, None, None] * companion['D'][a]) @ companion['inverse'][a]
    mask = a != b
    np.testing.assert_allclose(guarded.maps(a, b)['adaptive_transport'][mask], expected_fallback[mask], atol=2e-12)
    assert np.max(np.abs(guarded.maps(a, b)['adaptive_transport'][mask] - guarded.maps(a, b)['adaptive_no_guard'][mask])) > .05
    output['unresolved_rotation_falls_back_to_gain_companion'] = True

    # Two spherical mechanisms can share exactly these factual arrays while
    # one reuses the latent vector and the other rotates it across actions.
    # The fitter must return the same map; targets are not an accepted input.
    spherical = np.broadcast_to(np.eye(2), (G, 2, 2))
    isotope = _fit(grid, B + spherical + N, B, N)
    assert isotope.selected_name == 'identity', isotope.diagnostics
    np.testing.assert_allclose(isotope.maps(a, b)['adaptive_no_calibration'], np.broadcast_to(np.eye(2), (len(a), 2, 2)), atol=2e-12)
    latent = np.array([.7, -.2])
    assert np.linalg.norm(Q[-1] @ Q[0].T @ latent - latent) > .1
    output['spherical_facts_cannot_recover_hidden_cross_world_rotation'] = True

    # Independent random observations test noisy finite-sample selection and
    # the baseline-reuse contract without relying on exact moment fixtures.
    rng = np.random.default_rng(860123)
    train = rng.normal(size=(G, 1024, 2)) @ np.linalg.cholesky(B + shape + N).T
    validation = rng.normal(size=(G, 1024, 2)) @ np.linalg.cholesky(B + shape + N).T
    base = fit_baseline(grid, train, validation, B, N, bootstrap=20)
    reused = fit_transport(grid, train, validation, B, N, baseline=base, bootstrap=20)
    direct = fit_transport(grid, train, validation, B, N, bootstrap=20)
    assert reused.selected_name == direct.selected_name
    for name in PUBLIC_METHODS:
        np.testing.assert_array_equal(reused.maps(a, b)[name], direct.maps(a, b)[name])
    # Finite random samples need not select the population branch: the one-SE
    # rule offers no zero-false-selection guarantee. Check deterministic
    # baseline reuse, while the exact-moment fixtures check mechanism recovery.
    output['independent_constant_samples_and_baseline_reuse'] = True
    output['independent_sample_selected_model'] = reused.selected_name

    # No-noise/no-shared-error reduction and action-preserving map algebra.
    zero = np.zeros((2, 2))
    ideal = _fit(grid, joint_D, zero, zero)
    for key in ('adaptive_transport', 'adaptive_no_guard'):
        np.testing.assert_allclose(ideal.maps(a, a)[key], np.broadcast_to(np.eye(2), (len(a), 2, 2)), atol=2e-12)
    np.testing.assert_allclose(ideal.maps(a, b)['adaptive_no_guard'], physical, atol=2e-12)
    output['zero_uncertainty_recovers_physical_gain_rotation'] = True

    for bad in ((-1, 0), (G, 0), (1.2, 2)):
        try:
            ideal.maps(*bad)
        except (IndexError, ValueError):
            pass
        else:
            raise AssertionError('Invalid action index accepted')
    try:
        fit_transport(grid, train * 1.01, validation, B, N, baseline=base)
    except ValueError:
        pass
    else:
        raise AssertionError('Mismatched factual baseline accepted')
    json.dumps(reused.diagnostics, allow_nan=False)
    assert all(not value.dtype.hasobject for value in reused.array_state().values())
    output['input_bounds_factual_fit_identity_and_serializable_state'] = True
    output['candidate_count'] = len(reused.candidates)
    output['method_names'] = list(PUBLIC_METHODS)
    return output


