"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
import numpy as np


def equation(strain: np.ndarray, temp: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Stress of an aluminium rod from strain and temperature."""
    return (
        params[0] * strain
        + params[1] * temp
        + params[2]
        + params[3] * strain ** 2
        + params[4] * temp ** 2
        + params[5] * strain * temp
        + params[6] * np.sqrt(np.abs(strain) + 1e-12)
        + params[7] * strain ** 3
        + params[8] * np.exp(-params[9] * np.abs(temp))
    )
# EVOLVE-BLOCK-END