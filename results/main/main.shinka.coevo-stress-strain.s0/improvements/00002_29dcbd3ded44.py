"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
import numpy as np


def equation(strain: np.ndarray, temp: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Stress of an aluminium rod from strain and temperature.

    Physically motivated flow-stress form: linear base, nonlinear strain
    hardening (power-law and quadratic), thermal softening, and a
    strain-temperature coupling term.
    """
    eps = np.abs(strain)
    t = temp
    return (
        params[0] * strain
        + params[1] * t
        + params[2]
        + params[3] * np.power(eps, 0.5)
        + params[4] * strain ** 2
        + params[5] * t ** 2
        + params[6] * strain * t
        + params[7] * np.power(eps, 0.5) * t
        + params[8] * strain ** 3
        + params[9] * t * strain ** 2
    )
# EVOLVE-BLOCK-END