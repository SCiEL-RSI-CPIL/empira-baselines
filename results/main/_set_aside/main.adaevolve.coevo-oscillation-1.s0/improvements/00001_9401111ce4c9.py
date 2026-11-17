"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
import numpy as np


def equation(x: np.ndarray, v: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Acceleration as a sum of nonlinear basis terms in position and velocity.

    Approach: a linear-in-parameters expansion with ten terms covering the
    standard nonlinear oscillator structure: linear restoring force (x),
    linear damping (v), nonlinear stiffness (x^3), sinusoidal restoring
    force (sin x), quadratic/Coulomb-like damping (v*|v|), cross and
    quadratic coupling (x*v, x^2), and a constant forcing offset. BFGS
    fits all ten coefficients on the training data.
    """
    return (
        params[0] * x
        + params[1] * v
        + params[2]
        + params[3] * x ** 3
        + params[4] * np.sin(x)
        + params[5] * v * np.abs(v)
        + params[6] * x * v
        + params[7] * x ** 2
        + params[8] * np.cos(v)
        + params[9] * x * np.abs(x)
    )
# EVOLVE-BLOCK-END
