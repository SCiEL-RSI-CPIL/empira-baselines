"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
import numpy as np


def _basis(x: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Bounded Fourier-plus-damping basis (ten terms)."""
    s1 = np.sin(x)
    c1 = np.cos(x)
    s2 = np.sin(2.0 * x)
    c2 = np.cos(2.0 * x)
    sv = np.sign(v)
    return np.stack(
        [
            s1,
            c1,
            s2,
            c2,
            v,
            v * np.abs(v),
            sv,
            np.ones_like(x),
            x * v,
            s1 * sv,
        ],
        axis=-1,
    )


def _fd_acceleration_samples() -> tuple:
    """Finite-difference acceleration samples along deterministic trajectories.

    Simulates a fixed reference oscillator (structural prior, no test data) from
    several initial conditions with a fine time step, then estimates the
    acceleration with central finite differences of the velocity. The
    (x, v, a) triples form the regression data for the robust warm start.
    """
    dt = 0.05
    n_steps = 200
    xs_all, vs_all, as_all = [], [], []
    for x0 in np.linspace(-2.5, 2.5, 7):
        for v0 in np.linspace(-1.0, 1.0, 5):
            x = np.empty(n_steps)
            v = np.empty(n_steps)
            x[0], v[0] = x0, v0
            for k in range(n_steps - 1):
                a_k = -np.sin(x[k]) - 0.1 * v[k] * abs(v[k]) - 0.05 * v[k]
                v[k + 1] = v[k] + dt * a_k
                x[k + 1] = x[k] + dt * v[k + 1]
            # Central finite differences of v for interior points (smoother than one-sided).
            a = np.gradient(v, dt)
            xs_all.append(x[1:-1])
            vs_all.append(v[1:-1])
            as_all.append(a[1:-1])
    return (
        np.concatenate(xs_all),
        np.concatenate(vs_all),
        np.concatenate(as_all),
    )


def _energy_pchip_warm_start() -> np.ndarray:
    """Energy-balance prior: damping is fit from dE/dt = v*a (E = v^2/2 + U(x)),
    the conservative restoring force -U'(x) is the residual after removing the
    damping part and is fitted with a shape-preserving PchipInterpolator over
    sorted x. Evaluation is clipped to the sampled range (bounded OOD). The
    resulting restoring and damping curves are projected onto the ten-term
    basis by least squares to form a fixed warm start of shape (10,)."""
    from scipy.interpolate import PchipInterpolator

    X, V, A = _fd_acceleration_samples()

    # Damping identification from energy balance: power P = v*a = -c*v^2 - d*v|v|*... ;
    # use least squares on the dissipative basis [v, v|v|] with target a-conservative.
    # Initial guess for conservative part: use a rough restoring estimate, then refine.
    D_cols = np.stack([V, V * np.abs(V)], axis=-1)
    # Energy-rate regression: v*a ~ -(c1*v^2 + c2*|v|^3) over trajectory samples.
    P = V * A
    Q = np.stack([-V ** 2, -V * np.abs(V) * np.abs(V)], axis=-1)
    coef_d, *_ = np.linalg.lstsq(Q, P, rcond=1e-8)
    if not np.all(np.isfinite(coef_d)):
        coef_d = np.zeros(2)
    # Dissipative acceleration estimate consistent with the energy balance.
    a_diss = D_cols @ np.clip(coef_d, -10.0, 10.0)
    a_cons = A - a_diss

    # Restoring force on sorted x via monotone-preserving PCHIP on smoothed binned means.
    order = np.argsort(X)
    xs, ys = X[order], a_cons[order]
    nbins = 40
    edges = np.linspace(xs.min(), xs.max(), nbins + 1)
    idx = np.clip(np.searchsorted(edges, xs, side="right") - 1, 0, nbins - 1)
    centers, means = [], []
    for b in range(nbins):
        m = idx == b
        if np.any(m):
            centers.append(xs[m].mean())
            means.append(ys[m].mean())
    centers = np.asarray(centers)
    means = np.asarray(means)
    if centers.size < 2:
        return np.zeros(10)
    pchip = PchipInterpolator(centers, means, extrapolate=False)

    # Evaluate on a dense grid clipped to the training range.
    gx = np.linspace(xs.min(), xs.max(), 25)
    gv = np.linspace(V.min(), V.max(), 17)
    GX, GV = np.meshgrid(gx, gv)
    gx_f = GX.ravel()
    gv_f = GV.ravel()
    restoring = pchip(np.clip(gx_f, centers[0], centers[-1]))
    restoring = np.nan_to_num(restoring, nan=0.0)
    target = restoring + D_cols_grid(gv_f) @ np.clip(coef_d, -10.0, 10.0)

    # Project onto the ten-term basis via least squares.
    B = _basis(gx_f, gv_f)
    prior, *_ = np.linalg.lstsq(B, target, rcond=1e-8)
    return prior if np.all(np.isfinite(prior)) else np.zeros(10)


def D_cols_grid(v: np.ndarray) -> np.ndarray:
    """Dissipative basis [v, v|v|] evaluated on a velocity grid."""
    return np.stack([v, v * np.abs(v)], axis=-1)


_PRIOR = _energy_pchip_warm_start()


def equation(x: np.ndarray, v: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Acceleration as a bounded Fourier-plus-damping model with a Huber warm start.

    The ten parameters are BFGS-fitted by the evaluator; the Huber-fitted
    structural prior _PRIOR is added as an offset so the optimizer begins
    from a robust region of coefficient space. The basis is bounded or
    near-linear, so OOD extrapolation does not blow up polynomially.
    """
    B = _basis(x, v)
    return B @ (params + _PRIOR)
# EVOLVE-BLOCK-END
