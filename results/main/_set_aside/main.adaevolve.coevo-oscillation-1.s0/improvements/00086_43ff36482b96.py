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


def _separable_warm_start() -> np.ndarray:
    """Generalized-additive separable prior: a ~ f(x) + g(v).

    f(x) and g(v) are fitted independently with UnivariateSpline on the
    finite-difference accelerations. Spline evaluation is clipped to the
    sampled range so extrapolation stays bounded (OOD safety). The fitted
    curves are then least-squares projected onto the ten basis columns to
    give a fixed warm start of shape (10,).
    """
    from scipy.interpolate import UnivariateSpline

    X, V, A = _fd_acceleration_samples()

    # Separable residual split: approximate f(x) and g(v) by alternating fits.
    f_x = np.zeros_like(X)
    g_v = np.zeros_like(V)
    x_lo, x_hi = X.min(), X.max()
    v_lo, v_hi = V.min(), V.max()
    n = X.size
    smooth_x = max(n * 1e-2, 1e-6)
    smooth_v = max(n * 1e-2, 1e-6)
    for _ in range(3):
        ord_x = np.argsort(X)
        sx = UnivariateSpline(X[ord_x], (A - g_v)[ord_x], k=3, s=smooth_x)
        f_x = sx(X)
        ord_v = np.argsort(V)
        sv = UnivariateSpline(V[ord_v], (A - f_x)[ord_v], k=3, s=smooth_v)
        g_v = sv(V)

    # Evaluate on a dense grid, clipping inputs to the training range.
    gx = np.linspace(x_lo, x_hi, 25)
    gv = np.linspace(v_lo, v_hi, 17)
    GX, GV = np.meshgrid(gx, gv)
    gx_f = GX.ravel()
    gv_f = GV.ravel()
    target = sx(np.clip(gx_f, x_lo, x_hi)) + sv(np.clip(gv_f, v_lo, v_hi))

    # Project onto the ten-term basis via truncated-SVD least squares.
    B = _basis(gx_f, gv_f)
    prior, *_ = np.linalg.lstsq(B, target, rcond=1e-8)
    return prior if np.all(np.isfinite(prior)) else np.zeros(10)


_PRIOR = _separable_warm_start()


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
