"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
import numpy as np


def equation(x: np.ndarray, v: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Acceleration as a linear-in-parameters expansion over physically motivated nonlinear terms.

    Approach: linear restoring force (x), linear damping (v), constant forcing,
    cubic stiffness (x^3), sinusoidal restoring force (sin x), quadratic/Coulomb-like
    damping (v*|v|), and a cross coupling term (x*v). BFGS fits all coefficients.
    Only the first seven of the ten parameters are used; the rest are left inert.
    """
    return (
        params[0] * x
        + params[1] * v
        + params[2]
        + params[3] * x ** 3
        + params[4] * np.sin(x)
        + params[5] * v * np.abs(v)
        + params[6] * x * v
    )
# EVOLVE-BLOCK-END
