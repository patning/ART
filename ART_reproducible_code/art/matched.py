"""Public-only matched residual maps, with evaluator code confined to ``main``.

Fitting accepts only factual residuals and disclosed calibration matrices. No
counterfactual target, simulator callback, or evaluator-private import is used by
MatchedTransport.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from art.spectral import (  # public-only numerical module
    UncertaintyTransport, _power, _ot, _rotation, _symmetric,
)

CALIBRATION_B_SCALES = (0., .5, 1., 2.)
CALIBRATION_N_SCALES = (.5, 1., 2.)
PRIMARY = 'uncertainty_raw'
ORIGINAL_FAMILY = (
    'cwm', 'cwm_all_data', 'spectral_raw', 'wc', 'ot', 'reference',
    'known_command', 'calibrated_identity', 'calibrated_wc',
    'calibrated_ot', 'calibrated_reference', 'calibrated_known_command',
)
MATCHED_FAMILY = (
    'spectral_raw', 'corrected_spectral', 'calibrated_spectral_unpooled',
    'trace_spectral_unpooled', 'trace_spectral_pooled',
    'calibrated_identity_unpooled', 'calibrated_identity_pooled',
    'calibrated_known_command_unpooled', 'calibrated_known_command_pooled',
    'calibrated_wc_unpooled', 'calibrated_wc_pooled',
    'calibrated_ot_unpooled', 'calibrated_ot_pooled',
    'calibrated_reference_unpooled', 'calibrated_reference_pooled',
)
LEGACY_ALIASES = {
    'calibrated_identity': 'calibrated_identity_unpooled',
    'calibrated_known_command': 'calibrated_known_command_unpooled',
    'calibrated_wc': 'calibrated_wc_unpooled',
    'calibrated_ot': 'calibrated_ot_unpooled',
    'calibrated_reference': 'calibrated_reference_unpooled',
}


def transpose(a):
    return np.swapaxes(a, -1, -2)


def legacy_power(a, exponent):
    """Exact historical raw-comparator floor, retained for result reproduction."""
    values, vectors = np.linalg.eigh(_symmetric(a))
    floor = np.maximum(values.sum(axis=-1, keepdims=True) * .5e-6, 1e-15)
    return (vectors * np.maximum(values, floor)[..., None, :] ** exponent) @ transpose(vectors)


def legacy_ot(a, b):
    ah, ai = legacy_power(a, .5), legacy_power(a, -.5)
    return ai @ legacy_power(ah @ b @ ah, .5) @ ai


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted(set().union(*(row.keys() for row in rows))) if rows else []
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def broadcast_indices(ai, bi):
    a, b = np.asarray(ai, dtype=int), np.asarray(bi, dtype=int)
    if a.ndim == 1 and b.ndim == 2 and len(a) == len(b):
        a = a[:, None]
    return np.broadcast_arrays(a, b)


class _FixedEffectiveTransport(UncertaintyTransport):
    """Diagnostic: fixed effective calibration, never repair infeasible inputs.

    The caller checks feasibility on the original sample. Bootstrap covariance
    fluctuations may be floored for guard diagnostics only; these never change
    the fixed effective B/N or the fitted primary-sample correction.
    """
    def _correct(self, covariance):
        floor = np.maximum(np.trace(covariance, axis1=-2, axis2=-1) * .5e-6, 1e-15)
        raw = _symmetric(covariance - self.B_input - self.N_input)
        eigenvalues = np.linalg.eigvalsh(raw)
        return 1., _power(raw, 1., floor), floor, int(np.sum(eigenvalues < floor[:, None]))


class MatchedTransport:
    """Fit once; reuse ``maps`` on any public supported-action query indices."""
    def fit(self, grid, residual_train, residual_validation, B, N, *,
            bootstrap=100, L=2., fixed_effective=False):
        started = time.perf_counter()
        cls = _FixedEffectiveTransport if fixed_effective else UncertaintyTransport
        self.model = cls().fit(grid, residual_train, residual_validation, B, N,
                               L=L, bootstrap=bootstrap)
        self.grid = self.model.grid
        self.reference_index = int(np.argmin(abs(self.grid)))
        if abs(self.grid[self.reference_index]) > 1e-12:
            raise ValueError('The frozen matched reference requires supported q0=0')
        self.raw_covariance = legacy_power(self.model.C, 1.)
        raw_phase = np.arctan2(2 * self.raw_covariance[:, 0, 1],
                              self.raw_covariance[:, 0, 0] - self.raw_covariance[:, 1, 1])
        self.raw_frames = _rotation(np.unwrap(raw_phase) * .5)
        _, raw_vectors = np.linalg.eigh(self.raw_covariance)
        self.unsynchronized_frames = raw_vectors[..., ::-1]
        self.raw_root = legacy_power(self.raw_covariance, .5)
        self.raw_invroot = legacy_power(self.raw_covariance, -.5)
        self.raw_reference = legacy_ot(self.raw_covariance[self.reference_index], self.raw_covariance)
        self.raw_reference_inverse = np.linalg.inv(self.raw_reference)
        self.geometries = {}
        for name, covariance in [('unpooled', self.model.D), ('pooled', self.model.pooled_D)]:
            root = _power(covariance, .5, self.model.floor)
            invroot = _power(covariance, -.5, self.model.floor)
            reference = _ot(covariance[self.reference_index], covariance,
                            self.model.floor[self.reference_index], self.model.floor)
            self.geometries[name] = dict(
                covariance=covariance, root=root, invroot=invroot,
                reference=reference, reference_inverse=np.linalg.inv(reference),
                inverse=_power(self.model.B + covariance + self.model.N,
                               -1., self.model.floor),
            )
        # Check all grid pairs, not just a convenient query subset.
        aa = np.arange(len(self.grid))[:, None]
        bb = np.arange(len(self.grid))[None, :]
        rotation = self.model.Q[bb] @ transpose(self.model.Q[aa])
        pooled = self.geometries['pooled']
        generic = (self.model.B + rotation @ pooled['covariance'][aa]) @ pooled['inverse'][aa]
        direct = self.model.maps(aa, bb)[PRIMARY]
        alias_error = float(np.max(abs(generic - direct)))
        if not np.allclose(generic, direct, rtol=1e-10, atol=1e-12):
            raise AssertionError('Pooled corrected spectral map must equal UCST')
        self.diagnostics = dict(
            fit_seconds=time.perf_counter() - started,
            uncertainty=self.model.diagnostics,
            reference_index=self.reference_index,
            reference_action=float(self.grid[self.reference_index]),
            pooled_spectral_alias_max_abs_error=alias_error,
            aliases={'calibrated_spectral_pooled': PRIMARY, **LEGACY_ALIASES},
            independent_comparator_family=list(MATCHED_FAMILY),
            calibration_mode='fixed_effective_diagnostic' if fixed_effective else 'original_recomputed_gamma',
            private_inputs_used=False,
            guard='Empirical diagnostic; first-stage probe and B/N fixed. Covariance resampling reruns gamma, pooling and frame estimation in normal mode.',
        )
        return self

    def maps(self, ai, bi):
        a, b = broadcast_indices(ai, bi)
        if np.any(a < 0) or np.any(b < 0) or np.any(a >= len(self.grid)) or np.any(b >= len(self.grid)):
            raise IndexError('Query indices outside supported action grid')
        identity = np.broadcast_to(np.eye(2), a.shape + (2, 2))
        spectral = self.model.Q[b] @ transpose(self.model.Q[a])
        command = _rotation(self.grid[b] - self.grid[a])
        original = self.model.maps(a, b)
        raw_scale = np.sqrt(np.trace(self.raw_covariance[b], axis1=-2, axis2=-1) /
                            np.trace(self.raw_covariance[a], axis1=-2, axis2=-1))
        answer = dict(
            cwm=identity, spectral_raw=self.raw_frames[b] @ transpose(self.raw_frames[a]),
            corrected_spectral=spectral, uncertainty_raw=original[PRIMARY],
            uncertainty_guarded=original['uncertainty_guarded'],
            unsynchronized=self.unsynchronized_frames[b] @ transpose(self.unsynchronized_frames[a]),
            known_command=command,
            wc=self.raw_root[b] @ self.raw_invroot[a],
            ot=legacy_ot(self.raw_covariance[a], self.raw_covariance[b]),
            reference=self.raw_reference[b] @ self.raw_reference_inverse[a],
            scale=raw_scale[..., None, None] * identity,
            calibrated_scale=original['calibrated_scale'],
        )
        for convention, geometry in self.geometries.items():
            covariance = geometry['covariance']
            physical = dict(
                identity=identity, known_command=command,
                wc=geometry['root'][b] @ geometry['invroot'][a],
                ot=_ot(covariance[a], covariance[b], self.model.floor[a], self.model.floor[b]),
                reference=geometry['reference'][b] @ geometry['reference_inverse'][a],
            )
            for name, matrix in physical.items():
                answer[f'calibrated_{name}_{convention}'] = (
                    self.model.B + matrix @ covariance[a]) @ geometry['inverse'][a]
            btrace = float(np.trace(self.model.B) / 2)
            ntrace = float(np.trace(self.model.N) / 2)
            dtrace = np.trace(covariance[a], axis1=-2, axis2=-1) / 2
            answer[f'trace_spectral_{convention}'] = (
                btrace * identity + dtrace[..., None, None] * spectral
            ) / (btrace + dtrace + ntrace)[..., None, None]
            if convention == 'unpooled':
                answer['calibrated_spectral_unpooled'] = (
                    self.model.B + spectral @ covariance[a]) @ geometry['inverse'][a]
        for method, matrix in answer.items():
            if matrix.shape != a.shape + (2, 2) or not np.isfinite(matrix).all():
                raise ValueError(f'Invalid output map for {method}')
        return answer

    def query_unresolved(self, ai, bi):
        a, b = broadcast_indices(ai, bi)
        return self.model.query_unresolved(a, b)


def build_maps(grid, residual_train, residual_validation, B, N, ai, bi, bootstrap=100):
    fitted = MatchedTransport().fit(grid, residual_train, residual_validation, B, N,
                                    bootstrap=bootstrap)
    return fitted.maps(ai, bi), fitted.diagnostics


def scale_label(value):
    return str(float(value)).rstrip('0').rstrip('.').replace('.', 'p')


def fit_sensitivity(grid, residual_train, residual_validation, B, N, *,
                    baseline=None, bootstrap=100):
    """Return diagnostic fits and metadata; no errors are accepted or inspected.

    Recomputed mode reruns the complete frozen gamma rule. Fixed-gamma mode
    holds the baseline gamma fixed. Its cN=1 row isolates B and cB=1 column
    isolates N; other cells are explicitly joint controlled perturbations.
    Infeasible fixed-gamma cells return metadata only, never a repaired fit.
    """
    baseline = baseline or MatchedTransport().fit(
        grid, residual_train, residual_validation, B, N, bootstrap=bootstrap)
    fits, metadata = {}, {}
    base_gamma = float(baseline.model.gamma)
    for cB in CALIBRATION_B_SCALES:
        for cN in CALIBRATION_N_SCALES:
            for mode in ('recomputed', 'fixedgamma'):
                name = f'ucst_{mode}_B{scale_label(cB)}_N{scale_label(cN)}'
                input_B, input_N = cB * np.asarray(B), cN * np.asarray(N)
                fixed = mode == 'fixedgamma'
                effective_B = base_gamma * input_B if fixed else None
                effective_N = base_gamma * input_N if fixed else None
                raw = baseline.model.C - effective_B - effective_N if fixed else None
                eigenvalues = np.linalg.eigvalsh(_symmetric(raw)) if fixed else None
                feasible = not fixed or bool(np.all(eigenvalues >= baseline.model.floor[:, None]))
                info = dict(
                    category='sensitivity_not_method_selection', input_B_scale=cB, input_N_scale=cN,
                    calibration_rule=mode, baseline_gamma=base_gamma, feasible=feasible,
                    controlled_axis=('B_only' if cN == 1 and cB != 1 else
                                     'N_only' if cB == 1 and cN != 1 else
                                     'baseline' if cB == cN == 1 else 'joint_fixed_gamma') if fixed else 'complete_procedure',
                )
                if not feasible:
                    info.update(gamma=base_gamma, effective_B_scale=base_gamma*cB,
                                effective_N_scale=base_gamma*cN,
                                effective_B=effective_B.tolist(), effective_N=effective_N.tolist(),
                                minimum_corrected_eigenvalue=float(eigenvalues.min()),
                                floor_count=int(np.sum(eigenvalues < baseline.model.floor[:, None])),
                                status='infeasible_no_prediction', floor_applied=False)
                    metadata[name] = info
                    continue
                if cB == cN == 1:
                    fitted = baseline
                else:
                    fitted = MatchedTransport().fit(
                        grid, residual_train, residual_validation,
                        effective_B if fixed else input_B, effective_N if fixed else input_N,
                        bootstrap=bootstrap, fixed_effective=fixed)
                gamma = base_gamma if fixed else float(fitted.model.gamma)
                pre_floor = fitted.model.C - fitted.model.B - fitted.model.N
                ev = np.linalg.eigvalsh(_symmetric(pre_floor))
                info.update(
                    gamma=gamma, effective_B_scale=gamma*cB, effective_N_scale=gamma*cN,
                    effective_B=fitted.model.B.tolist(), effective_N=fitted.model.N.tolist(),
                    minimum_corrected_eigenvalue=float(ev.min()),
                    minimum_corrected_eigengap=float(np.min(ev[:, 1]-ev[:, 0])),
                    floor_count=int(np.sum(ev < fitted.model.floor[:, None])),
                    maximum_floor_adjustment=float(np.max(np.maximum(fitted.model.floor[:, None]-ev, 0.))),
                    status='complete', floor_applied=bool(np.any(ev < fitted.model.floor[:, None])),
                )
                fits[name], metadata[name] = fitted, info
    return fits, metadata


def prediction_from_maps(maps, observed, ma, mb):
    residual = np.asarray(observed) - np.asarray(ma)
    return {method: np.asarray(mb) + np.einsum('...ij,...j->...i', matrix, residual[:, None])
            for method, matrix in maps.items()}

