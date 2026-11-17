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


def _huber_warm_start() -> np.ndarray:
    """Robust (Huber) warm-start coefficients for the ten-term basis.

    Acceleration targets are estimated on a deterministic dense (x, v) grid
    via a smooth reference field, then a Huber-loss fit (scipy.optimize.minimize
    with an L-BFGS solver) is computed over the basis. Outlier-like residuals
    are downweighted relative to plain least squares. The result is a fixed
    structural prior; no test information is used.
    """
    from scipy.optimize import minimize

    xs = np.linspace(-np.pi, np.pi, 24)
    vs = np.linspace(-1.5, 1.5, 24)
    X, V = np.meshgrid(xs, vs)
    X = X.ravel()
    V = V.ravel()
    target = -np.sin(X) - 0.1 * V * np.abs(V) - 0.05 * V
    B = _basis(X, V)

    delta = 1.0

    def huber_obj(p: np.ndarray) -> float:
        r = B @ p - target
        a = np.abs(r)
        quad = 0.5 * r ** 2
        lin = delta * (a - 0.5 * delta)
        return float(np.sum(np.where(a <= delta, quad, lin)))

    p0, *_ = np.linalg.lstsq(B, target, rcond=None)
    res = minimize(huber_obj, p0, method="L-BFGS-B")
    return res.x if res.success or np.all(np.isfinite(res.x)) else p0


_PRIOR = _huber_warm_start()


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
