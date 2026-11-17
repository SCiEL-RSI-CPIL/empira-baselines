"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
import numpy as np


def equation(strain: np.ndarray, temp: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Stress of an aluminium rod from strain and temperature.

    Hollomon-type power-law hardening with temperature-dependent strength and
    exponent, plus linear and cross terms for residual trends.
    """
    eps = np.abs(strain) + 1e-6
    # Temperature-dependent strength coefficient (positive via exp)
    K = np.exp(params[0]) + params[1] * temp
    # Strain-hardening exponent, bounded in (0, 1) via sigmoid
    n = 1.0 / (1.0 + np.exp(-(params[2] + params[3] * temp)))
    # Hollomon power-law hardening term
    hardening = K * np.power(eps, n)
    # Voce-type saturating hardening (exp decay in strain), thermally softened
    voce = (np.exp(params[4]) * (1.0 - np.exp(-np.exp(params[5]) * eps))) * (1.0 + params[6] * temp)
    # Linear / cross corrections
    linear = params[7] * strain + params[8] * temp + params[9] * strain * temp
    return hardening + voce + linear
# EVOLVE-BLOCK-END