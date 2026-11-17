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


def _de_global_warm_start() -> np.ndarray:
    """Global differential-evolution warm start over bounded coefficients.

    Finite-difference acceleration samples are fit with a Huber-style robust
    objective. Instead of a single local solve, scipy's differential_evolution
    searches a box of +/-3 around the least-squares estimate with a fixed seed
    and modest population/iteration counts, so the returned prior lies in the
    globally best basin found. The result is a fixed structural prior; no test
    data is used.
    """
    from scipy.optimize import differential_evolution

    X, V, A = _fd_acceleration_samples()
    B = _basis(X, V)
    delta = 1.0

    def huber_obj(p: np.ndarray) -> float:
        r = B @ p - A
        a = np.abs(r)
        quad = 0.5 * r ** 2
        lin = delta * (a - 0.5 * delta)
        val = float(np.sum(np.where(a <= delta, quad, lin)))
        return val if np.isfinite(val) else 1e12

    p0, *_ = np.linalg.lstsq(B, A, rcond=None)
    p0 = np.where(np.isfinite(p0), p0, 0.0)
    bounds = [(float(c - 3.0), float(c + 3.0)) for c in p0]
    res = differential_evolution(
        huber_obj,
        bounds,
        seed=0,
        maxiter=60,
        popsize=8,
        tol=1e-8,
        polish=True,
    )
    cand = res.x
    return cand if np.all(np.isfinite(cand)) else p0


_PRIOR = _de_global_warm_start()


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
