"""Factual-only selection of covariance-supported residual geometry.

The public fitter accepts factual residuals, supported actions and the same
calibration proxies as the v5 comparators. It accepts neither a physical-regime
label nor a cross-world target. The one-standard-error selector is a predictive
regularization heuristic, not a significance test or counterfactual guarantee.
The numerical core runs on CPU with NumPy.
"""
from __future__ import annotations

import numpy as np

from art.baselines import fit_transport as fit_baseline
from art.matched import broadcast_indices
from art.spectral import _power, _rotation


DEGREES = (1, 3, 5)
PUBLIC_METHODS = (
    'adaptive_transport', 'adaptive_no_guard', 'adaptive_full_geometry',
    'adaptive_no_calibration',
)


def _transpose(value):
    return np.swapaxes(value, -1, -2)


def _name(gain_degree, rotation_degree):
    if not gain_degree and not rotation_degree:
        return 'identity'
    if not rotation_degree:
        return f'gain_d{gain_degree}'
    if not gain_degree:
        return f'rotation_d{rotation_degree}'
    return f'gain_d{gain_degree}_rotation_d{rotation_degree}'


def _branch(gain_degree, rotation_degree):
    return ('gain_rotation' if gain_degree and rotation_degree else
            'gain' if gain_degree else 'rotation' if rotation_degree else 'identity')


def _smooth(grid, values, degree):
    """Ordinary least squares in a fixed Chebyshev basis, including intercept."""
    x = 2 * (grid - grid[0]) / (grid[-1] - grid[0]) - 1
    design = np.polynomial.chebyshev.chebvander(x, degree)
    coefficient, _, rank, _ = np.linalg.lstsq(design, values, rcond=None)
    if rank != degree + 1:
        raise ValueError('Supported action grid does not identify the declared polynomial')
    return design @ coefficient, coefficient


def _selection(losses, candidates):
    """Paired, fixed-action-stratum one-SE preference for simple covariance fits.

    All fitted candidates are evaluated on the same independent factual events.
    Actions are fixed design strata; uncertainty uses independent events within
    each stratum. A deterministic floating-point tolerance only resolves exact
    ties. It is not an extra practical-significance threshold.
    """
    names = list(candidates)
    means = {name: float(losses[name].mean()) for name in names}
    best = min(names, key=lambda name: (means[name], candidates[name]['complexity_key']))
    G, n = losses[best].shape
    if n < 2:
        raise ValueError('At least two independent validation events per action are required')
    records, eligible = [], []
    for name in names:
        difference = losses[name] - losses[best]
        delta = float(difference.mean())
        se = float(np.sqrt(np.var(difference, axis=1, ddof=1).sum() / (G * G * n)))
        tolerance = 1e-12 * max(1., abs(means[name]), abs(means[best]))
        within = bool(delta <= se + tolerance)
        if within:
            eligible.append(name)
        c = candidates[name]
        records.append(dict(
            name=name, branch=c['branch'], gain_degree=c['gain_degree'],
            rotation_degree=c['rotation_degree'],
            nominal_parameter_count=c['parameter_count'],
            validation_quasi_nll=means[name], excess_over_best=delta,
            paired_standard_error=se, one_se_eligible=within,
        ))
    selected = min(eligible, key=lambda name: candidates[name]['complexity_key'])
    return selected, best, records


class FittedAdaptiveTransport:
    """Four declared rules over one factual covariance-model selection.

    The primary keeps the original empirical frame/path diagnostic. If a
    selected rotating model has an unresolved query path, it uses the companion
    model with the same gain degree and constant orientation, including that
    companion's source covariance. This fallback can vary by query pair.
    """

    def fit(self, grid, residual_train, residual_validation, B, N, *,
            baseline=None, bootstrap=100, L=2.):
        grid = np.asarray(grid, dtype=np.float64)
        train = np.asarray(residual_train, dtype=np.float64)
        validation = np.asarray(residual_validation, dtype=np.float64)
        if grid.ndim != 1 or len(grid) < max(DEGREES) + 1 or np.any(np.diff(grid) <= 0):
            raise ValueError('At least six strictly ordered supported action levels are required')
        if train.ndim != 3 or train.shape[0] != len(grid) or train.shape[1] < 3 or train.shape[2] != 2:
            raise ValueError('train must have shape (actions, >=3 independent events, 2)')
        if validation.ndim != 3 or validation.shape[0] != len(grid) or validation.shape[1] < 2 or validation.shape[2] != 2:
            raise ValueError('validation must have shape (actions, >=2 independent events, 2)')
        if not all(np.isfinite(v).all() for v in (grid, train, validation)):
            raise ValueError('Factual inputs must be finite')
        self.baseline = baseline if baseline is not None else fit_baseline(
            grid, train, validation, B, N, bootstrap=bootstrap, L=L)
        model = self.baseline.model
        # Reusing a mismatched factual fit would invalidate the claimed matched
        # comparison. Validate the data moments and input calibration, not merely
        # dimensions. No validation outcomes or hidden mechanism are inspected.
        centered = train - train.mean(axis=1, keepdims=True)
        covariance = np.einsum('gni,gnj->gij', centered, centered) / (train.shape[1] - 1)
        for actual, expected, label in (
                (model.grid, grid, 'action grid'), (model.C, covariance, 'training covariance'),
                (model.residual_mean, train.mean(axis=1), 'training residual means'),
                (model.B_input, B, 'B proxy'), (model.N_input, N, 'N proxy')):
            if np.asarray(actual).shape != np.asarray(expected).shape or not np.allclose(actual, expected, rtol=1e-10, atol=1e-13):
                raise ValueError('Baseline does not match adaptive ' + label)
        self.grid = grid.copy()
        self.B, self.N = model.B.copy(), model.N.copy()
        self.floor = model.floor.copy()
        self.candidates = {}
        D = model.D.copy()
        trace = np.trace(D, axis1=-2, axis2=-1)
        normalized = D / trace[:, None, None]
        fixed_shape = normalized.mean(axis=0)
        constant_covariance = D.mean(axis=0)
        normalized_spectrum = np.linalg.eigvalsh(normalized)[:, ::-1].mean(axis=0)
        spectrum = np.diag(normalized_spectrum)
        phase = np.arctan2(2 * D[:, 0, 1], D[:, 0, 0] - D[:, 1, 1])
        angles = .5 * np.unwrap(phase)
        self.angle_fits, self.trace_fits = {}, {}
        self.gain_coefficients, self.rotation_coefficients = {}, {}
        for degree in DEGREES:
            fitted_log_trace, coef = _smooth(grid, np.log(trace), degree)
            # Subtracting a constant before exponentiation avoids overflow.
            # Rescaling restores the observed arithmetic mean trace exactly;
            # it has no effect on any positive gain ratio.
            fitted_trace = np.exp(fitted_log_trace - fitted_log_trace.max())
            fitted_trace *= trace.mean() / fitted_trace.mean()
            if not np.isfinite(fitted_trace).all() or np.any(fitted_trace <= 0):
                raise ValueError('Smooth positive gain fit is numerically degenerate')
            self.trace_fits[degree] = fitted_trace
            self.gain_coefficients[degree] = coef
            fitted_angle, angle_coef = _smooth(grid, angles, degree)
            self.angle_fits[degree] = fitted_angle
            self.rotation_coefficients[degree] = angle_coef
        for gain_degree in (0,) + DEGREES:
            for rotation_degree in (0,) + DEGREES:
                name = _name(gain_degree, rotation_degree)
                traces = self.trace_fits[gain_degree] if gain_degree else np.full(len(grid), trace.mean())
                gain = np.sqrt(traces / trace.mean()) if gain_degree else np.ones(len(grid))
                Q = _rotation(self.angle_fits[rotation_degree]) if rotation_degree else np.broadcast_to(np.eye(2), (len(grid), 2, 2)).copy()
                if rotation_degree:
                    fitted_D = traces[:, None, None] * (Q @ spectrum @ _transpose(Q))
                elif gain_degree:
                    fitted_D = traces[:, None, None] * fixed_shape
                else:
                    fitted_D = np.broadcast_to(constant_covariance, (len(grid), 2, 2)).copy()
                total_covariance = self.B + fitted_D + self.N
                total_eigenvalues = np.linalg.eigvalsh(total_covariance)
                # A single regularized covariance defines both terms of the
                # validation quasi-score. Mixing a floored inverse with an
                # unfloored determinant would not be a coherent score.
                effective_total = _power(total_covariance, 1., self.floor)
                parameter_count = 3 + gain_degree + rotation_degree
                self.candidates[name] = dict(
                    name=name, branch=_branch(gain_degree, rotation_degree),
                    gain_degree=gain_degree, rotation_degree=rotation_degree,
                    parameter_count=parameter_count,
                    complexity_key=(parameter_count, int(rotation_degree > 0), int(gain_degree > 0), max(gain_degree, rotation_degree), name),
                    gain=gain, Q=Q, D=fitted_D,
                    total_covariance=effective_total,
                    denominator_floor_count=int(np.sum(total_eigenvalues < self.floor[:, None])),
                    inverse=_power(total_covariance, -1., self.floor),
                )
        validation_centered = validation - model.residual_mean[:, None]
        losses = {}
        for name, candidate in self.candidates.items():
            total_covariance = candidate['total_covariance']
            sign, logdet = np.linalg.slogdet(total_covariance)
            if np.any(sign <= 0):
                raise ValueError('Candidate total covariance must be positive definite')
            losses[name] = .5 * (np.einsum('gni,gij,gnj->gn', validation_centered, candidate['inverse'], validation_centered) + logdet[:, None])
        self.selected_name, best, records = _selection(losses, self.candidates)
        for record in records:
            record['denominator_floor_count'] = self.candidates[record['name']]['denominator_floor_count']
        self.selected = self.candidates[self.selected_name]
        self.full = self.candidates[_name(max(DEGREES), max(DEGREES))]
        aa = np.arange(len(grid))[:, None]
        bb = np.arange(len(grid))[None, :]
        unresolved = self.baseline.query_unresolved(aa, bb)
        fallback = unresolved & bool(self.selected['rotation_degree'])
        self.diagnostics = dict(
            version='adaptive_transport_v6', public_method_names=list(PUBLIC_METHODS),
            private_inputs_used=False,
            selected_model=self.selected_name, selected_branch=self.selected['branch'],
            selected_degree=max(self.selected['gain_degree'], self.selected['rotation_degree']),
            selected_degrees=dict(gain=self.selected['gain_degree'], rotation=self.selected['rotation_degree']),
            best_validation_model=best, candidates=records,
            train_events_per_action=int(train.shape[1]), validation_events_per_action=int(validation.shape[1]),
            nominal_gamma=float(model.gamma), B_effective=self.B.tolist(), N_effective=self.N.tolist(),
            calibration='Exactly the effective v5 proxy B,N and maximal-feasible gamma; neither recalibrated nor selected.',
            selection=dict(
                criterion='Independent factual Gaussian covariance quasi-NLL; common training action-group centering.',
                rule='Select smallest nominal parameter count within one paired stratified standard error of the best score.',
                tie_order=['parameter_count', 'absence_of_rotation', 'absence_of_gain', 'maximum_degree', 'model_name'],
                standard_error='sqrt(sum_q sample_var_n(loss_candidate-loss_best)/(G^2*n_validation))',
                status='Predictive regularization heuristic; not a significance test or counterfactual superiority guarantee.',
                refit_after_selection=False,
            ),
            geometry=dict(
                polynomial_basis='Chebyshev on the affine-rescaled supported grid [-1,1], intercept included',
                degrees=list(DEGREES), fitting='Ordinary least squares on training log trace and unwrapped eigenframe angle.',
                gain_normalization='Predicted positive traces rescaled to the training arithmetic mean trace.',
                identity='Arithmetic mean corrected physical covariance; exactly identity physical transport.',
                gain='Mean trace-normalized covariance shape; fitted positive trace ratio.',
                rotation='Mean trace-normalized ordered spectrum; fitted smooth angle; constant mean trace.',
                gain_rotation='Mean trace-normalized ordered spectrum; fitted positive trace and smooth angle.',
                formula='A_ba=(g_b/g_a)Q_b Q_a^T; K_ba=(B+A_ba D_a)(B+D_a+N)^(-1)',
                numerical_floor='Original source-action eigenvalue floor applied consistently to total covariance for its inverse and validation log determinant.',
            ),
            guard=dict(
                source='Unchanged v5 raw-angle bootstrap/path diagnostic; no smoothed-bootstrap replacement.',
                fallback_model=_name(self.selected['gain_degree'], 0),
                fallback='Same gain degree, constant-orientation companion, including its source covariance; query-pair dependent.',
                selected_rotation_present=bool(self.selected['rotation_degree']),
                all_supported_pairs_fallback_fraction=float(fallback.mean()),
                unresolved_edge_count=int(model.unresolved_edges.sum()),
                declared_smoothness_L=float(L),
                interpretation='Empirical frame-lift diagnostic only; it does not certify covariance-model validity or no harm.',
            ),
            ablations=dict(
                adaptive_no_guard='Same selected covariance model; never apply the path fallback.',
                adaptive_full_geometry='Fixed degree-5 gain and degree-5 rotation model with the same path fallback; no selection.',
                adaptive_no_calibration='Use the primary selected/guarded physical A directly; omit B,N from the residual map, retain their covariance correction.',
            ),
            assumptions='Shared-error/independent-noise approximation and common-shape positive gain plus smooth SO(2) frame. Factual marginals do not identify a spherical hidden rotation or validate cross-world coupling.',
        )
        self.maps(aa, bb)
        return self

    def _candidate_maps(self, candidate, a, b):
        physical = (candidate['gain'][b] / candidate['gain'][a])[..., None, None] * (candidate['Q'][b] @ _transpose(candidate['Q'][a]))
        calibrated = (self.B + physical @ candidate['D'][a]) @ candidate['inverse'][a]
        return calibrated, physical

    def _guarded_maps(self, candidate, a, b):
        calibrated, physical = self._candidate_maps(candidate, a, b)
        if candidate['rotation_degree']:
            fallback = self.candidates[_name(candidate['gain_degree'], 0)]
            fallback_calibrated, fallback_physical = self._candidate_maps(fallback, a, b)
            mask = self.baseline.query_unresolved(a, b)[..., None, None]
            calibrated = np.where(mask, fallback_calibrated, calibrated)
            physical = np.where(mask, fallback_physical, physical)
        return calibrated, physical

    def maps(self, ai, bi):
        for value in (ai, bi):
            array = np.asarray(value)
            if array.dtype.kind not in 'iu':
                raise ValueError('Supported action indices must be integers')
        a, b = broadcast_indices(ai, bi)
        if np.any(a < 0) or np.any(b < 0) or np.any(a >= len(self.grid)) or np.any(b >= len(self.grid)):
            raise IndexError('Query indices outside the supported action grid')
        primary, physical = self._guarded_maps(self.selected, a, b)
        unguarded, _ = self._candidate_maps(self.selected, a, b)
        full, _ = self._guarded_maps(self.full, a, b)
        answer = dict(adaptive_transport=primary, adaptive_no_guard=unguarded,
                      adaptive_full_geometry=full, adaptive_no_calibration=physical)
        for name, value in answer.items():
            if value.shape != a.shape + (2, 2) or not np.isfinite(value).all():
                raise ValueError('Invalid adaptive residual map: ' + name)
        return answer

    def query_unresolved(self, ai, bi):
        a, b = broadcast_indices(ai, bi)
        return self.baseline.query_unresolved(a, b) & bool(self.selected['rotation_degree'])

    def array_state(self):
        """Public fitted arrays, with stable keys for caller-prefixed NPZ storage."""
        arrays = dict(grid=self.grid.copy(), B=self.B.copy(), N=self.N.copy(), floor=self.floor.copy(),
                      selected_name=np.asarray(self.selected_name),
                      unresolved_edges=self.baseline.model.unresolved_edges.copy())
        for name, candidate in self.candidates.items():
            for field in ('gain', 'Q', 'D', 'inverse', 'total_covariance'):
                arrays[name + '_' + field] = candidate[field].copy()
        for degree in DEGREES:
            arrays[f'gain_coefficients_d{degree}'] = self.gain_coefficients[degree].copy()
            arrays[f'rotation_coefficients_d{degree}'] = self.rotation_coefficients[degree].copy()
        return arrays


def fit_transport(grid, residual_train, residual_validation, B, N, *,
                  baseline=None, bootstrap=100, L=2.):
    """Fit and select without mechanism labels, paired targets, or file access."""
    return FittedAdaptiveTransport().fit(grid, residual_train, residual_validation, B, N,
                                       baseline=baseline, bootstrap=bootstrap, L=L)
