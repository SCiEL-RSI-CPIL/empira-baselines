"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
import numpy as np


def equation(x: np.ndarray, v: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Acceleration as a bounded Fourier-plus-damping linear-in-parameters model.

    Approach: a low-order Fourier-like basis in position (sin x, cos x, sin 2x,
    cos 2x), linear and Coulomb-like damping in velocity (v, v*|v|, sign(v)),
    a constant offset, and a position-velocity cross term (x*v). All ten
    terms are bounded or near-linear, so extrapolation to the OOD split does
    not blow up polynomially. Coefficients are fitted by BFGS in the evaluator,
    which starts from the least-squares structure implied by this basis.
    """
    s1 = np.sin(x)
    c1 = np.cos(x)
    s2 = np.sin(2.0 * x)
    c2 = np.cos(2.0 * x)
    sv = np.sign(v)
    return (
        params[0] * s1
        + params[1] * c1
        + params[2] * s2
        + params[3] * c2
        + params[4] * v
        + params[5] * v * np.abs(v)
        + params[6] * sv
        + params[7]
        + params[8] * x * v
        + params[9] * s1 * sv
    )
# EVOLVE-BLOCK-END
