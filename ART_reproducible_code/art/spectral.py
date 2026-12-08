"""Public-data residual transport with separately calibrated uncertainty.

The supplied B and N are *estimates*, not identified from unpaired marginal
covariances by this module. B approximates action-shared state/mean error and N
approximates fresh readout error. The model assumes these components are centered
and mutually independent of the physical disturbance. Correlated image errors,
systematic conditional-mean bias, and action-dependent state error violate that
model. All calibrated baselines receive exactly the same effective B and N.

No true rotations, latent disturbances, private outcome labels, or simulator
callbacks enter the estimator. Validation is used for diagnostic likelihood only;
there is no selection on counterfactual errors or even validation hyperparameter
search here. Bootstrap flags are empirical diagnostics, not coverage guarantees.
"""
import numpy as np


def _transpose(a):
    return np.swapaxes(a, -1, -2)


def _rotation(angle):
    angle = np.asarray(angle)
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([c, -s, s, c], axis=-1).reshape(angle.shape + (2, 2))


def _symmetric(a):
    return (a + _transpose(a)) * .5


def _power(a, exponent, floor):
    values, vectors = np.linalg.eigh(_symmetric(a))
    safe = np.maximum(values, np.asarray(floor)[..., None])
    return (vectors * safe[..., None, :] ** exponent) @ _transpose(vectors)


def _ot(a, b, floor_a, floor_b):
    ah = _power(a, .5, floor_a)
    ai = _power(a, -.5, floor_a)
    # The middle covariance product has squared physical units.
    middle_floor = np.asarray(floor_a) * np.asarray(floor_b)
    return ai @ _power(ah @ b @ ah, .5, middle_floor) @ ai


def _sample_covariance(samples):
    centered = samples - samples.mean(axis=1, keepdims=True)
    return np.einsum('gni,gnj->gij', centered, centered) / (samples.shape[1] - 1)


def _calibration_psd(value, name):
    value = np.asarray(value, dtype=np.float64)
    if value.shape != (2, 2) or not np.isfinite(value).all():
        raise ValueError(name + ' must be a finite 2x2 calibration covariance')
    value = _symmetric(value)
    eigenvalues, eigenvectors = np.linalg.eigh(value)
    tolerance = 1e-10 * max(float(np.linalg.norm(value, 2)), 1e-12)
    if eigenvalues.min() < -tolerance:
        raise ValueError(name + ' must be positive semidefinite')
    return (eigenvectors * np.maximum(eigenvalues, 0.)) @ eigenvectors.T


class UncertaintyTransport:
    """Fit residual covariance geometry using disjoint factual observations.

    ``maps(a, b)`` returns linear residual maps K_ba for array-valued supported
    action indices. The caller uses the same fitted means for every method:
    prediction = mean_b + K_ba @ (observed_a - mean_a).

    ``uncertainty_guarded`` uses the original identity/CWM residual rule when
    any grid edge between a and b has an unresolved empirical frame lift.
    ``uncertainty_raw`` always exposes the fitted uncertainty model's prediction.
    """
    gamma_grid = (0., .25, .5, .75, 1.)
    methods = (
        'corrected_spectral', 'uncertainty_raw', 'uncertainty_guarded',
        'calibrated_identity', 'calibrated_wc', 'calibrated_ot',
        'calibrated_reference', 'calibrated_scale', 'calibrated_known_command',
    )

    def _correct(self, covariance):
        floor = np.maximum(np.trace(covariance, axis1=-2, axis2=-1) * .5e-6, 1e-15)
        subtraction = self.B_input + self.N_input
        selected = 0.
        for gamma in self.gamma_grid:
            eigenvalues = np.linalg.eigvalsh(_symmetric(covariance - gamma * subtraction))
            if np.all(eigenvalues >= floor[:, None]):
                selected = gamma
        uncorrected = _symmetric(covariance - selected * subtraction)
        eigenvalues = np.linalg.eigvalsh(uncorrected)
        corrected = _power(uncorrected, 1., floor)
        return selected, corrected, floor, int(np.sum(eigenvalues < floor[:, None]))

    def fit(self, grid, train, validation, B, N, *, L=2., bootstrap=100):
        grid = np.asarray(grid, dtype=np.float64)
        train = np.asarray(train, dtype=np.float64)
        validation = np.asarray(validation, dtype=np.float64)
        if grid.ndim != 1 or len(grid) < 2 or np.any(np.diff(grid) <= 0):
            raise ValueError('grid must have at least two strictly ordered action levels')
        if train.ndim != 3 or train.shape[0] != len(grid) or train.shape[2] != 2 or train.shape[1] < 3:
            raise ValueError('train must have shape (actions, >=3 independent events, 2)')
        if validation.ndim != 3 or validation.shape[0] != len(grid) or validation.shape[2] != 2 or validation.shape[1] < 1:
            raise ValueError('validation must have shape (actions, >=1 independent events, 2)')
        if not all(np.isfinite(x).all() for x in [grid, train, validation]):
            raise ValueError('Factual observations and grid must be finite')
        if not np.isfinite(L) or L < 0 or int(bootstrap) < 20:
            raise ValueError('L must be nonnegative and bootstrap must have >=20 replicates')

        self.grid = grid.copy()
        self.B_input = _calibration_psd(B, 'B')
        self.N_input = _calibration_psd(N, 'N')
        self.residual_mean = train.mean(axis=1)
        self.C = _sample_covariance(train)
        self.gamma, self.D, self.floor, floor_count = self._correct(self.C)
        self.B = self.gamma * self.B_input
        self.N = self.gamma * self.N_input
        eigenvalues = np.linalg.eigvalsh(self.D)
        self.pooled_eigenvalues = eigenvalues[:, ::-1].mean(axis=0)
        self.Lambda = np.diag(self.pooled_eigenvalues)
        phase = np.arctan2(2 * self.D[:, 0, 1], self.D[:, 0, 0] - self.D[:, 1, 1])
        self.phi = np.unwrap(phase) * .5
        self.Q = _rotation(self.phi)
        self.pooled_D = self.Q @ self.Lambda @ _transpose(self.Q)
        self.raw_denom = self.B + self.D + self.N
        self.raw_inverse = _power(self.raw_denom, -1., self.floor)
        self.pooled_denom = self.B + self.pooled_D + self.N
        self.pooled_inverse = _power(self.pooled_denom, -1., self.floor)
        self.root = _power(self.D, .5, self.floor)
        self.invroot = _power(self.D, -.5, self.floor)
        self.ref = int(np.argmin(abs(grid)))
        self.reference = _ot(self.D[self.ref], self.D, self.floor[self.ref], self.floor)
        self.reference_inverse = np.linalg.inv(self.reference)

        # Independent resampling within every action. Reapply the same factual
        # gamma feasibility rule to propagate its finite-sample discontinuity.
        br = np.random.default_rng(51421)
        angles, gammas = [], []
        G, n, _ = train.shape
        for _ in range(int(bootstrap)):
            indices = br.integers(n, size=(G, n))
            sample = train[np.arange(G)[:, None], indices]
            gamma, bc, _, _ = self._correct(_sample_covariance(sample))
            bp = np.arctan2(2 * bc[:, 0, 1], bc[:, 0, 0] - bc[:, 1, 1])
            angles.append(abs(np.angle(np.exp(1j * (bp - phase)))) * .5)
            gammas.append(gamma)
        self.eta = np.quantile(angles, .95, axis=0)
        self.unresolved_edges = L * np.diff(grid) + self.eta[:-1] + self.eta[1:] >= np.pi / 2
        self.edge_prefix = np.r_[0, np.cumsum(self.unresolved_edges.astype(int))]

        centered_validation = validation - self.residual_mean[:, None]
        def likelihood(covariance):
            inv = _power(covariance, -1., self.floor)
            quadratic = np.einsum('gni,gij,gnj->gn', centered_validation, inv, centered_validation)
            return float(.5 * np.mean(quadratic + np.linalg.slogdet(covariance)[1][:, None]))
        self.diagnostics = dict(
            gamma=float(self.gamma), gamma_grid=list(self.gamma_grid),
            B_input=self.B_input.tolist(), N_input=self.N_input.tolist(),
            B_effective=self.B.tolist(), N_effective=self.N.tolist(),
            eigenvalue_floor_relative=1e-6, eigenvalue_floor_absolute=1e-15,
            floor_count=floor_count, pooled_physical_eigenvalues=self.pooled_eigenvalues.tolist(),
            minimum_corrected_eigengap=float(np.min(eigenvalues[:, 1] - eigenvalues[:, 0])),
            max_angle_uncertainty=float(np.max(self.eta)), angle_uncertainty=self.eta.tolist(),
            unresolved_edges=self.unresolved_edges.tolist(), unresolved_edge_count=int(self.unresolved_edges.sum()),
            declared_smoothness_L=float(L), bootstrap_replicates=int(bootstrap),
            bootstrap_gamma_counts={str(g):int(np.sum(np.asarray(gammas)==g)) for g in self.gamma_grid},
            validation_nll_raw_covariance=likelihood(self.C),
            validation_nll_pooled_uncertainty_model=likelihood(self.pooled_denom),
            model_selection='None; maximal feasible gamma on fixed grid uses training covariance only; validation likelihood is diagnostic.',
            assumptions='B and N supplied factual calibration estimates. Shared centered state error, fresh observation noise and physical disturbance assumed independent; constant physical spectrum and smooth orthogonal frame assumed. Components are not identified from factual covariance alone.',
            guard='Local path bootstrap flag; unresolved paths use identity/CWM, never conditional-mean fallback.',
        )
        return self

    def query_unresolved(self, a, b):
        a, b = np.broadcast_arrays(np.asarray(a, dtype=int), np.asarray(b, dtype=int))
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        return self.edge_prefix[hi] - self.edge_prefix[lo] > 0

    def maps(self, a, b):
        a, b = np.broadcast_arrays(np.asarray(a, dtype=int), np.asarray(b, dtype=int))
        if np.any(a < 0) or np.any(b < 0) or np.any(a >= len(self.grid)) or np.any(b >= len(self.grid)):
            raise IndexError('Only supported action indices are accepted')
        identity = np.broadcast_to(np.eye(2), a.shape + (2, 2))
        A = self.Q[b] @ _transpose(self.Q[a])
        K = (self.B + self.Q[b] @ self.Lambda @ _transpose(self.Q[a])) @ self.pooled_inverse[a]
        wc = self.root[b] @ self.invroot[a]
        gaussian_ot = _ot(self.D[a], self.D[b], self.floor[a], self.floor[b])
        reference = self.reference[b] @ self.reference_inverse[a]
        scale = np.sqrt(np.trace(self.D[b], axis1=-2, axis2=-1) / np.trace(self.D[a], axis1=-2, axis2=-1))[..., None, None] * identity
        calibrated = lambda mapping: (self.B + mapping @ self.D[a]) @ self.raw_inverse[a]
        return dict(
            corrected_spectral=A,
            uncertainty_raw=K,
            uncertainty_guarded=np.where(self.query_unresolved(a, b)[..., None, None], identity, K),
            calibrated_identity=calibrated(identity),
            calibrated_wc=calibrated(wc), calibrated_ot=calibrated(gaussian_ot),
            calibrated_reference=calibrated(reference), calibrated_scale=calibrated(scale),
            calibrated_known_command=calibrated(_rotation(self.grid[b]-self.grid[a])),
        )


def audit():
    """Meaningful deterministic and independent-sampling checks, run on CPU.

    These are evaluator-only synthetic test fixtures; none of their hidden
    mechanisms are arguments to ``fit``. The returned dictionary is JSON-ready.
    """
    grid = np.linspace(-1., 1., 9)
    angles = .6 * grid
    Q = _rotation(angles)
    lam = np.diag([1.5, .5])
    # Four balanced points yield exact unbiased covariance Lambda, independently
    # of eigendecomposition or transport code.
    points = np.sqrt(1.5) * np.array([[np.sqrt(1.5),0.],[-np.sqrt(1.5),0.],[0.,np.sqrt(.5)],[0.,-np.sqrt(.5)]])
    samples = np.einsum('gij,nj->gni', Q, points)
    fit = UncertaintyTransport().fit(grid, samples, samples, np.zeros((2,2)), np.zeros((2,2)), bootstrap=20)
    a, b = np.array([0,2,7]), np.array([8,6,1])
    expected = Q[b] @ _transpose(Q[a])
    maps = fit.maps(a,b)
    checks = dict(
        zero_nuisance_true_rotation=float(np.max(abs(maps['uncertainty_raw']-expected))),
        zero_nuisance_identity_baseline=float(np.max(abs(maps['calibrated_identity']-np.eye(2)))),
        identity_action_spectral=float(np.max(abs(fit.maps(a,a)['corrected_spectral']-np.eye(2)))),
    )
    for key in ['calibrated_wc','calibrated_ot']:
        A = maps[key]
        checks[key+'_covariance_matching'] = float(np.max(abs(A@fit.D[a]@_transpose(A)-fit.D[b])))
    forced = UncertaintyTransport().fit(grid,samples,samples,np.zeros((2,2)),np.zeros((2,2)),L=100.,bootstrap=20)
    checks['unresolved_guard_is_CWM'] = float(np.max(abs(forced.maps(a,b)['uncertainty_guarded']-np.eye(2))))
    if not all(checks[k] < 1e-9 for k in checks):
        raise AssertionError(checks)

    # Analytic isotropic case: quarter-turn physical disturbance, shared state
    # variance beta, sensor variance nu. K=(beta*I+R)/(beta+1+nu).
    R = _rotation(np.pi/2)
    beta, nu = 3., .7
    analytic = (beta*np.eye(2)+R)/(beta+1+nu)
    direct = (beta*np.eye(2)+R)@np.linalg.inv((beta+1+nu)*np.eye(2))
    checks['analytic_shared_noise_map'] = float(np.max(abs(analytic-direct)))
    dominant = (1e8*np.eye(2)+R)@np.linalg.inv((1e8+1)*np.eye(2))
    checks['common_uncertainty_identity_limit'] = float(np.max(abs(dominant-np.eye(2))))
    checks['noise_only_shrinkage'] = float(np.max(abs(np.eye(2)@np.linalg.inv(5*np.eye(2))-.2*np.eye(2))))
    assert checks['common_uncertainty_identity_limit'] < 2e-8

    # End-to-end nonzero B/N fixture: factual moments contain nuisance covariance
    # but no mechanism metadata is passed to the estimator.
    B=np.array([[.3,.04],[.04,.2]]);N=np.diag([.06,.09])
    population=B+Q@lam@_transpose(Q)+N
    roots=np.linalg.cholesky(population)
    unit_points=np.sqrt(1.5)*np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
    nuisance_samples=np.einsum('gij,nj->gni',roots,unit_points)
    nuisance_fit=UncertaintyTransport().fit(grid,nuisance_samples,nuisance_samples,B,N,bootstrap=20)
    exact=(B+Q[b]@lam@_transpose(Q[a]))@np.linalg.inv(population[a])
    checks['nonzero_nuisance_end_to_end']=float(np.max(abs(nuisance_fit.maps(a,b)['uncertainty_raw']-exact)))
    assert checks['nonzero_nuisance_end_to_end'] < 1e-9
    assert nuisance_fit.gamma==1.
    # Deliberately overlarge calibrated noise must trigger the declared PSD bound.
    limited=UncertaintyTransport().fit(grid,samples,samples,10*np.eye(2),10*np.eye(2),bootstrap=20)
    assert limited.gamma==0.
    checks['overlarge_calibration_gamma']=float(limited.gamma)

    # Independent Gaussian draw: cross-covariance regression is checked against
    # the closed-form K, and posterior innovation must be uncorrelated with r_a.
    rr=np.random.default_rng(43817);n=200000
    common=rr.normal(size=(n,2))*np.sqrt(beta);physical=rr.normal(size=(n,2));sensor=rr.normal(size=(n,2))*np.sqrt(nu)
    observed=common+physical+sensor
    target=common+physical@R.T
    predicted=observed@analytic.T
    innovation=target-predicted
    products=innovation[:,:,None]*observed[:,None,:]
    moment=products.mean(0);se=products.std(0,ddof=1)/np.sqrt(n)
    assert np.all(abs(moment)<6*se+1e-12),(moment,se)
    mse=np.sum(innovation**2,axis=1)
    target_cov=(beta+1)*np.eye(2)
    cross=beta*np.eye(2)+R
    expected_risk=float(np.trace(target_cov-cross@np.linalg.inv((beta+1+nu)*np.eye(2))@cross.T))
    assert abs(float(mse.mean())-expected_risk)<6*float(mse.std(ddof=1))/np.sqrt(n)
    checks['MC_risk']=float(mse.mean());checks['analytic_risk']=expected_risk
    checks['MC_max_cross_moment_z']=float(np.max(abs(moment)/np.maximum(se,1e-15)))
    return dict(status='passed',checks=checks,monte_carlo_events=n,
                caveat='Audit validates formulas and implementation limits, not the real visual calibration assumptions or counterfactual identifiability.')
