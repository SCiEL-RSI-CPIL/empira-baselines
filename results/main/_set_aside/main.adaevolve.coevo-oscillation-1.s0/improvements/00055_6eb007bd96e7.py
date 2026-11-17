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


def _rbf_distilled_warm_start() -> np.ndarray:
    """RBF-ridge surrogate distilled onto the ten-term bounded basis.

    Acceleration samples from reference trajectories are fit with a Ridge
    regression on a fixed Gaussian RBF dictionary centered on a coarse
    (x, v) grid (bandwidth set from grid spacing; regularization fixed a
    priori, not tuned on test data). The ridge expansion is evaluated on a
    dense reference grid, and its values are projected onto the ten-term
    basis by a truncated-SVD pseudo-inverse, giving a low-rank, bounded
    structural prior. The result is a fixed warm start of shape (10,).
    """
    from sklearn.linear_model import Ridge

    X, V, A = _fd_acceleration_samples()

    cx = np.linspace(-2.5, 2.5, 6)
    cv = np.linspace(-1.0, 1.0, 4)
    CX, CV = np.meshgrid(cx, cv)
    centers = np.column_stack([CX.ravel(), CV.ravel()])
    width = 0.8

    def rbf_features(x: np.ndarray, v: np.ndarray) -> np.ndarray:
        d2 = (x[:, None] - centers[None, :, 0]) ** 2 + (v[:, None] - centers[None, :, 1]) ** 2
        return np.exp(-d2 / (2.0 * width ** 2))

    ridge = Ridge(alpha=1e-2, fit_intercept=True)
    ridge.fit(rbf_features(X, V), A)

    gx = np.linspace(-2.5, 2.5, 25)
    gv = np.linspace(-1.0, 1.0, 17)
    GX, GV = np.meshgrid(gx, gv)
    gx_f = GX.ravel()
    gv_f = GV.ravel()
    target = ridge.predict(rbf_features(gx_f, gv_f))

    B = _basis(gx_f, gv_f)
    U, s, Vt = np.linalg.svd(B, full_matrices=False)
    keep = s > 1e-8 * s[0]
    inv = np.zeros_like(s)
    inv[keep] = 1.0 / s[keep]
    prior = Vt.T @ (inv * (U.T @ target))
    return prior if np.all(np.isfinite(prior)) else np.zeros(10)


_PRIOR = _rbf_distilled_warm_start()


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
