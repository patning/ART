"""Matched 2-D residual rules and explicitly separate evaluator diagnostics.

Public fitting receives only factual residuals and supplied calibration proxies.
The neural factual predictor/readout is owned by the caller and is never refit
or replaced here. Functions beginning ``oracle_`` and ``noncentral_oracle_``
are privileged evaluator helpers: call them only after public maps are frozen,
using calibration events disjoint from the scored test events.

No simulator import, file loading, model selection, or numerical execution is
performed at import time. The numerical core runs on CPU with NumPy.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


from art.matched import MatchedTransport, broadcast_indices
from art.spectral import _power, _symmetric


PUBLIC_METHODS = (
    'mean', 'cwm', 'spectral_raw', 'corrected_spectral',
    'calibrated_spectral_unpooled', 'uncertainty_raw', 'uncertainty_guarded',
    'noise_only', 'shared_only', 'trace_spectral_unpooled',
    'trace_spectral_pooled', 'calibrated_identity_unpooled',
    'calibrated_identity_pooled', 'calibrated_known_command_unpooled',
    'calibrated_known_command_pooled', 'calibrated_wc_unpooled',
    'calibrated_wc_pooled', 'calibrated_ot_unpooled', 'calibrated_ot_pooled',
    'calibrated_reference_unpooled', 'calibrated_reference_pooled',
    'unsynchronized', 'known_command', 'wc', 'ot', 'reference', 'scale',
    'calibrated_scale',
)


def _finite(value, name):
    value = np.asarray(value, dtype=np.float64)
    if not np.isfinite(value).all():
        raise ValueError(name + ' must be finite')
    return value


def _psd(value, name):
    value = _finite(value, name)
    if value.shape[-2:] != (2, 2):
        raise ValueError(name + ' must end in a 2x2 matrix')
    value = _symmetric(value)
    eig, vec = np.linalg.eigh(value)
    tolerance = 1e-10 * np.maximum(np.max(np.abs(eig), axis=-1), 1e-12)
    if np.any(eig[..., 0] < -tolerance):
        raise ValueError(name + ' must be positive semidefinite')
    return (vec * np.maximum(eig, 0.)[..., None, :]) @ np.swapaxes(vec, -1, -2)


def _ids(value, n, G):
    value = np.asarray(value)
    if value.shape != (n,) or value.dtype.kind not in 'iu':
        raise ValueError('ids must be an integer array with one entry per event')
    if np.any(value < 0) or np.any(value >= G):
        raise ValueError('ids are outside the supported action grid')
    return value.astype(np.int64, copy=False)


def _covariance(value):
    centered = value - value.mean(axis=0, keepdims=True)
    return centered.T @ centered / (len(value) - 1)


class FittedTransport(MatchedTransport):
    """Original matched geometry plus two fixed-geometry calibration ablations.

    ``nominalB`` and ``nominalN`` are the effective gamma-scaled matrices, not
    the input proxies. ``Q``, ``Dpooled``, ``Dunpooled``, ``Lambda`` and ``floor``
    expose the nominal fit for reporting and explicitly privileged diagnostics.
    No method uses a physical-regime label.
    """

    def fit(self, grid, residual_train, residual_validation, B, N, *,
            bootstrap=100, L=2.):
        super().fit(grid, residual_train, residual_validation, B, N,
                    bootstrap=bootstrap, L=L)
        self.nominalB = self.model.B.copy()
        self.nominalN = self.model.N.copy()
        self.Q = self.model.Q.copy()
        self.Dpooled = self.model.pooled_D.copy()
        self.Dunpooled = self.model.D.copy()
        self.Lambda = self.model.Lambda.copy()
        self.floor = self.model.floor.copy()
        self.noise_only_inverse = _power(self.Dpooled + self.nominalN, -1., self.floor)
        self.shared_only_inverse = _power(self.nominalB + self.Dpooled, -1., self.floor)
        self.diagnostics.update(
            version='faithful_cwm_v5_fixed_neural_mean',
            public_method_names=list(PUBLIC_METHODS),
            nominal_gamma=float(self.model.gamma),
            calibration_proxy_interpretation=(
                'Auxiliary state-LS propagated source-noise proxy transferred to '
                'the fixed neural predictor; not its identified mean-error or '
                'posterior covariance. The auxiliary LS does not predict outcomes.'),
            fixed_geometry_ablations=dict(
                noise_only='A Dpooled (Dpooled + nominalN)^(-1)',
                shared_only='(nominalB + A Dpooled) (nominalB + Dpooled)^(-1)',
                geometry='The same nominal corrected Q and pooled D; no refit.',
                calibration='Effective nominal gamma-scaled B,N; gamma is not reselected.',
                inverse_floor='The nominal factual source-action eigenvalue floor.'),
            guard=(
                'Original empirical bootstrap/path diagnostic with identity/CWM '
                'fallback; no true frame, eigengap, physical regime, or test error. '
                'The bootstrap reruns gamma/covariance/angles, not spectrum pooling.'),
            means='The caller supplies the same q-conditioned neural means to every rule.',
        )
        aa = np.arange(len(self.grid))[:, None]
        bb = np.arange(len(self.grid))[None, :]
        # Full supported-pair coverage is cheap in two dimensions.
        self.maps(aa, bb)
        return self

    def maps(self, ai, bi):
        a, b = broadcast_indices(ai, bi)
        answer = super().maps(a, b)
        A = self.Q[b] @ np.swapaxes(self.Q[a], -1, -2)
        answer['mean'] = np.zeros(a.shape + (2, 2), dtype=np.float64)
        answer['noise_only'] = A @ self.Dpooled[a] @ self.noise_only_inverse[a]
        answer['shared_only'] = (self.nominalB + A @ self.Dpooled[a]) @ self.shared_only_inverse[a]
        if set(answer) != set(PUBLIC_METHODS):
            raise AssertionError('Public residual-map family differs from its declared registry')
        for name, matrix in answer.items():
            if matrix.shape != a.shape + (2, 2) or not np.isfinite(matrix).all():
                raise ValueError('Invalid map: ' + name)
        return answer

    def query_unresolved(self, ai, bi):
        a, b = broadcast_indices(ai, bi)
        if np.any(a < 0) or np.any(b < 0) or np.any(a >= len(self.grid)) or np.any(b >= len(self.grid)):
            raise IndexError('Query indices outside the supported action grid')
        return self.model.query_unresolved(a, b)


def fit_transport(grid, residual_train, residual_validation, B, N, *, bootstrap=100, L=2.):
    """Fit factual-only geometry; no predictor, counterfactual or regime input."""
    return FittedTransport().fit(grid, residual_train, residual_validation, B, N,
                                 bootstrap=bootstrap, L=L)


def auxiliary_proxy(decodedpublic, N, *, dt=.5):
    """Original source-noise proxy, exclusively for residual-map calibration.

    Accept either ``{'mean': {'p','v','u','y',...}, ...}`` or that mean dictionary.
    All four fields are decoded/public arrays of shape (events,2). The optional
    q field is deliberately unused by this auxiliary fit; q remains an input
    to the caller's neural factual predictor. No physical source truth is used.
    """
    d = decodedpublic['mean'] if 'mean' in decodedpublic else decodedpublic
    arrays = {k: _finite(d[k], 'decoded mean ' + k) for k in ('p', 'v', 'u', 'y')}
    n = len(arrays['y'])
    if n < 3 or any(v.shape != (n, 2) for v in arrays.values()):
        raise ValueError('Auxiliary mean-fit arrays must all have shape (events>=3,2)')
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError('Source-frame spacing dt must be positive')
    N = _psd(N, 'N')
    if N.shape != (2, 2):
        raise ValueError('The nominal readout calibration N must be 2x2')
    X = np.c_[np.ones(n), arrays['p'], arrays['v'], arrays['u']]
    coef, _, rank, singular = np.linalg.lstsq(X, arrays['y'], rcond=None)
    J = coef[1:5].T
    P = np.block([[N, N/dt], [N/dt, 2*N/dt**2]])
    B = _psd(J @ P @ J.T, 'propagated auxiliary B')
    return dict(B=B, N=N.copy(), J=J, P=P, auxiliary_coef=coef,
                diagnostics=dict(
                    role='Auxiliary residual-map calibration only; never the neural factual mean.',
                    events=n, design_columns=['intercept', 'p_x', 'p_y', 'v_x', 'v_y', 'u_x', 'u_y'],
                    design_rank=int(rank), design_singular_values=singular.tolist(), dt=float(dt),
                    q_excluded_only_from_auxiliary_fit=True,
                    interpretation='Transferred source-noise proxy, not identified neural mean-error covariance.',
                    private_inputs_used=False))


def noncentral_oracle_matrices(r, t_by_b, ids, G=None, *,
                              relative_floor=1e-6, absolute_floor=1e-15,
                              return_diagnostics=False):
    """Privileged finite-sample homogeneous moment oracle, indexed [a,b,i,j].

    r: (N,2) factual residual; t_by_b: (N,G,2) evaluator target residual for
    every supported b on each calibration event; ids: (N,) factual a indices.
    Fit E[t_b r_a^T] E[r_a r_a^T]^{-1}, without centering or an intercept.
    Calibration events MUST be disjoint from the test events used to score it.
    This is neither an analytic true K* nor a guaranteed test-risk lower bound.
    The denominator uses a declared spectral floor, not a target-selected ridge.
    """
    r, targets = _finite(r, 'oracle r'), _finite(t_by_b, 'oracle target residuals')
    if r.ndim != 2 or r.shape[1] != 2 or targets.ndim != 3 or targets.shape[0] != len(r) or targets.shape[2] != 2:
        raise ValueError('Oracle inputs require r[N,2] and t_by_b[N,G,2]')
    G = targets.shape[1] if G is None else int(G)
    if G < 2 or targets.shape[1] != G:
        raise ValueError('Oracle target action dimension differs from G')
    if not np.isfinite(relative_floor) or relative_floor < 0 or not np.isfinite(absolute_floor) or absolute_floor <= 0:
        raise ValueError('Oracle relative floor must be nonnegative and absolute floor positive')
    ids = _ids(ids, len(r), G)
    maps = np.empty((G, G, 2, 2), dtype=np.float64)
    counts, floors, minima, floor_counts = [], [], [], []
    for a in range(G):
        chosen = ids == a
        ra, ta = r[chosen], targets[chosen]
        n = len(ra)
        if n < 3:
            raise ValueError('At least three oracle-calibration events are required for every factual action')
        C = ra.T @ ra / n
        S = np.einsum('nbi,nj->bij', ta, ra) / n
        floor = max(relative_floor * float(np.trace(C)) / 2, absolute_floor)
        eig = np.linalg.eigvalsh(_symmetric(C))
        maps[a] = S @ _power(C, -1., floor)
        counts.append(n); floors.append(float(floor)); minima.append(float(eig[0]))
        floor_counts.append(int(np.sum(eig < floor)))
    if not np.isfinite(maps).all():
        raise ValueError('Nonfinite privileged oracle matrix')
    diagnostics = dict(
        information='Privileged evaluator-only paired calibration targets; not a deployable baseline.',
        estimator='Noncentral homogeneous moment regression; no intercept or centering.',
        status='finite_sample_calibration_estimate_not_analytic_true_optimum',
        requires_disjoint_calibration_events=True,
        caller_obligation='Caller must verify calibration/test event-ID disjointness.',
        action_counts=counts, relative_floor=float(relative_floor), absolute_floor=float(absolute_floor),
        denominator_floor=floors, raw_denominator_minimum_eigenvalue=minima,
        floored_eigenvalue_count=floor_counts,
        tensor_index_order=['factual_action_a', 'target_action_b', 'output_coordinate', 'input_coordinate'])
    return (maps, diagnostics) if return_diagnostics else maps


def oracle_calibration_diagnostics(r, ea, eb_by_b, wa, wb_by_b, nu, ids, G=None):
    """JSON-ready evaluator moments; does not alter a public map or predictor.

    Per-event factual quantities have shape (N,2); eb_by_b and wb_by_b are
    (N,G,2). Centered empirical covariances use denominator n-1. Pooled B and N
    are measured calibration moments, not identified population parameters.
    """
    r, ea, wa, nu = [_finite(x, name) for x, name in
                      [(r, 'r'), (ea, 'ea'), (wa, 'wa'), (nu, 'nu')]]
    eb, wb = _finite(eb_by_b, 'eb_by_b'), _finite(wb_by_b, 'wb_by_b')
    n = len(r)
    G = eb.shape[1] if G is None and eb.ndim == 3 else int(G) if G is not None else -1
    if G < 2 or n < 3 or any(x.shape != (n, 2) for x in [r, ea, wa, nu]) or eb.shape != (n, G, 2) or wb.shape != eb.shape:
        raise ValueError('Oracle diagnostic inputs have inconsistent event/action shapes')
    ids = _ids(ids, n, G)
    identity_error = float(np.max(np.abs(r - ea - wa - nu)))
    np.testing.assert_allclose(r, ea + wa + nu, atol=2e-11, rtol=2e-9)
    result = dict(information='Privileged calibration moments; not supplied to public fitting.',
                  interpretation='Neural ea and eb may differ; empirical pooled B is not a shared-error theorem.',
                  factual_residual_identity_max_abs_error=identity_error,
                  pooled_empirical_B=_covariance(ea).tolist(),
                  pooled_empirical_N=_covariance(nu).tolist(), by_factual_action=[])
    for a in range(G):
        ix = ids == a
        if int(ix.sum()) < 3:
            raise ValueError('Insufficient oracle-calibration events at a supported action')
        e, ee, w, nn, rr = ea[ix], eb[ix], wa[ix], nu[ix], r[ix]
        ec, nc, wc, rc = [v-v.mean(0) for v in [e, nn, w, rr]]
        ebc = ee-ee.mean(0)
        target = ee + wb[ix]
        tc = target-target.mean(0)
        result['by_factual_action'].append(dict(
            action_index=a, events=int(ix.sum()), e_a_mean=e.mean(0).tolist(),
            e_b_mean_by_target=ee.mean(0).tolist(), nu_mean=nn.mean(0).tolist(),
            r_mean=rr.mean(0).tolist(), target_residual_mean_by_target=target.mean(0).tolist(),
            B_a=(ec.T@ec/(len(e)-1)).tolist(), N_a=(nc.T@nc/(len(e)-1)).tolist(),
            C_a=(rc.T@rc/(len(e)-1)).tolist(),
            e_b_e_a_cross_by_target=(np.einsum('nbi,nj->bij', ebc, ec)/(len(e)-1)).tolist(),
            target_r_cross_by_target=(np.einsum('nbi,nj->bij', tc, rc)/(len(e)-1)).tolist(),
            e_nu=(ec.T@nc/(len(e)-1)).tolist(),
            e_w=(ec.T@wc/(len(e)-1)).tolist(),
            w_nu=(wc.T@nc/(len(e)-1)).tolist(),
            action_contrast_mse_by_target=np.mean(np.sum((ee-e[:, None])**2, axis=-1), axis=0).tolist()))
    return result


def oracle_hybrid_matrices(fitted, true_Q, true_Lambda=None, empirical_B=None, empirical_N=None):
    """Privileged one-component substitutions, returned over all [a,b] pairs.

    true_Q is (G,2,2). true_Lambda is the exact local-frame disturbance covariance
    in endpoint units, either common (2,2) or action-indexed (G,2,2). Its symmetric
    square roots must describe the simulator's actual common-innovation loading
    (as for a positive scalar gain times one fixed diagonal spectrum). Covariance
    alone would not identify that coupling in an arbitrary simulator.

    empirical_B is a single pooled 2x2 mean-error covariance; empirical_N may be
    pooled or action-indexed. These measured substitutions retain the structured
    shared-error approximation even for a neural mean. They are NOT true K*;
    use noncentral_oracle_matrices for the separately estimated general moments.
    Nominal geometry/spectrum is never re-estimated from these private inputs.
    """
    G = len(fitted.grid)
    true_Q = _finite(true_Q, 'true_Q')
    if true_Q.shape != (G, 2, 2):
        raise ValueError('true_Q must have shape (G,2,2)')
    np.testing.assert_allclose(true_Q @ np.swapaxes(true_Q, -1, -2),
                               np.broadcast_to(np.eye(2), (G, 2, 2)), atol=1e-10, rtol=1e-10)
    a, b = np.arange(G)[:, None], np.arange(G)[None, :]

    def local_covariance(value, name):
        value = _psd(value, name)
        if value.shape == (2, 2):
            return np.broadcast_to(value, (G, 2, 2))
        if value.shape != (G, 2, 2):
            raise ValueError(name + ' must be common 2x2 or have shape (G,2,2)')
        return value

    def structured(Q, local, B, N):
        local = local_covariance(local, 'local disturbance covariance')
        B = _psd(B, 'structured pooled B')
        if B.shape != (2, 2):
            raise ValueError('Structured B substitution must be pooled 2x2')
        N = local_covariance(N, 'structured N')
        root = _power(local, .5, np.zeros(G))
        D = Q @ local @ np.swapaxes(Q, -1, -2)
        physical_cross = Q[b] @ root[b] @ root[a] @ np.swapaxes(Q[a], -1, -2)
        inverse = _power(B + D + N, -1., fitted.floor)
        return (B + physical_cross) @ inverse[a]

    answer = {'oracle_true_frame': structured(true_Q, fitted.Lambda,
                                               fitted.nominalB, fitted.nominalN)}
    if true_Lambda is not None:
        answer['oracle_true_spectrum'] = structured(fitted.Q, true_Lambda,
                                                      fitted.nominalB, fitted.nominalN)
        answer['oracle_true_frame_spectrum'] = structured(true_Q, true_Lambda,
                                                           fitted.nominalB, fitted.nominalN)
    if empirical_B is not None:
        answer['oracle_empirical_pooled_B'] = structured(fitted.Q, fitted.Lambda,
                                                         empirical_B, fitted.nominalN)
    if empirical_N is not None:
        answer['oracle_empirical_N'] = structured(fitted.Q, fitted.Lambda,
                                                  fitted.nominalB, empirical_N)
    if true_Lambda is not None and empirical_B is not None and empirical_N is not None:
        answer['oracle_structured_all_substitutions'] = structured(true_Q, true_Lambda,
                                                                    empirical_B, empirical_N)
    for name, value in answer.items():
        if value.shape != (G, G, 2, 2) or not np.isfinite(value).all():
            raise ValueError('Invalid privileged hybrid map: ' + name)
    return answer


def decomposition_audit(K, ea, eb, wa, wb, nu, *, actual_error=None,
                        atol=2e-11, rtol=2e-9, return_arrays=False):
    """Exact evaluator error budget for action-dependent neural mean errors.

    The three components are K ea-eb, K wa-wb, and K nu. Event-only factual
    vectors (E,2) broadcast across alternative-action matrices (E,A,2,2).
    eb/wb may be (E,A,2); all quantities may instead have one common batch shape.
    Supply actual_error=prediction-truth to independently check reconstruction.
    Default output is JSON-ready; return_arrays=True additionally includes
    component and six per-query term arrays for evaluator-only saved diagnostics.
    """
    K = _finite(K, 'K')
    ea, eb, wa, wb, nu = [_finite(x, name) for x, name in
                           [(ea, 'ea'), (eb, 'eb'), (wa, 'wa'), (wb, 'wb'), (nu, 'nu')]]
    if K.shape[-2:] != (2, 2) or any(x.shape[-1:] != (2,) for x in [ea, eb, wa, wb, nu]):
        raise ValueError('Decomposition requires 2-D vectors and 2x2 matrices')
    batch_shapes = [K.shape[:-2]] + [x.shape[:-1] for x in [ea, eb, wa, wb, nu]]
    rank = max(map(len, batch_shapes))
    longest = np.broadcast_shapes(*[shape for shape in batch_shapes if len(shape) == rank])

    def aligned(shape):
        # The one-dimensional batch axis is the event axis, including when a
        # caller supplies one matrix per event and several target actions.
        if rank > 1 and len(shape) == 1 and shape[0] in (1, longest[0]):
            return shape + (1,)*(rank-1)
        return shape

    prefix = np.broadcast_shapes(*[aligned(shape) for shape in batch_shapes])
    if any(size == 0 for size in prefix):
        raise ValueError('Decomposition requires at least one query')

    def vector(value):
        value = value.reshape(aligned(value.shape[:-1])+(2,))
        return np.broadcast_to(value, prefix+(2,))

    K = np.broadcast_to(K.reshape(aligned(K.shape[:-2])+(2, 2)), prefix+(2, 2))
    ea, eb, wa, wb, nu = [vector(x) for x in [ea, eb, wa, wb, nu]]
    d1 = np.einsum('...ij,...j->...i', K, ea) - eb
    d2 = np.einsum('...ij,...j->...i', K, wa) - wb
    d3 = np.einsum('...ij,...j->...i', K, nu)
    reconstructed = d1+d2+d3
    terms = dict(term_mean=np.sum(d1*d1, axis=-1),
                 term_physical=np.sum(d2*d2, axis=-1),
                 term_readout=np.sum(d3*d3, axis=-1),
                 cross_mean_physical=2*np.sum(d1*d2, axis=-1),
                 cross_mean_readout=2*np.sum(d1*d3, axis=-1),
                 cross_physical_readout=2*np.sum(d2*d3, axis=-1))
    error = reconstructed if actual_error is None else vector(_finite(actual_error, 'actual_error'))
    if actual_error is not None:
        np.testing.assert_allclose(reconstructed, error, atol=atol, rtol=rtol)
    budget = sum(terms.values())
    squared = np.sum(error*error, axis=-1)
    np.testing.assert_allclose(budget, squared, atol=atol, rtol=rtol)
    result = {key:float(value.mean()) for key, value in terms.items()}
    result.update(total_mse=float(squared.mean()), six_term_sum=float(budget.mean()),
                  query_count=int(squared.size),
                  component_mean_vectors=[x.reshape(-1, 2).mean(0).tolist() for x in [d1,d2,d3]],
                  action_contrast_mse=float(np.mean(np.sum((eb-ea)**2, axis=-1))),
                  reconstruction_max_abs_error=float(np.max(np.abs(reconstructed-error))),
                  budget_max_abs_error=float(np.max(np.abs(budget-squared))),
                  independently_checked_against_actual_error=actual_error is not None,
                  first_component='K e_a - e_b; no shared-e assumption',
                  information='Evaluator-only decomposition; not a calibration input')
    if return_arrays:
        result['arrays'] = dict(component_mean=d1, component_physical=d2,
                                component_readout=d3, **terms)
    return result
