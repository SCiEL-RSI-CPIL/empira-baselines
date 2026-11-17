"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
import numpy as np


def equation(strain: np.ndarray, temp: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Stress of an aluminium rod from strain and temperature.

    Hollomon-type power-law hardening with a temperature- and strain-dependent
    exponent, plus a thermally softened Voce saturation term. A single linear
    temperature correction and a strain-temperature cross term capture the
    residual trends; the remaining parameters are kept inert to preserve the
    10-parameter interface.
    """
    eps = np.abs(strain) + 1e-6
    # Temperature-dependent strength coefficient (positive via exp)
    K = np.exp(params[0]) + params[1] * temp
    # Strain- and temperature-dependent hardening exponent in (0, 1)
    n = 1.0 / (1.0 + np.exp(-(params[2] + params[3] * temp + params[7] * strain)))
    # Hollomon power-law hardening term with multiplicative saturation factor
    c = np.exp(params[5]) * (1.0 + params[6] * temp)
    saturation = 1.0 - np.exp(-c * eps)
    hardening = K * np.power(eps, n) * saturation * np.exp(params[4])
    # Minimal linear temperature and strain-temperature cross correction
    linear = params[8] * temp + params[9] * strain * temp
    return hardening + linear
# EVOLVE-BLOCK-END