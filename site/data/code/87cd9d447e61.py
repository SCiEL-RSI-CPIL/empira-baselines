"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
import numpy as np


def _strength(t: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Positive, temperature-dependent strength coefficient K(T) = exp(p0) * (1 + p1*T)."""
    return np.exp(params[0]) * (1.0 + params[1] * t)


def _exponent(eps: np.ndarray, t: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Hardening exponent n in (0, 1), weakly strain and temperature dependent."""
    z = params[2] + params[3] * t + params[9] * eps
    return 1.0 / (1.0 + np.exp(-z))


def _saturation(eps: np.ndarray, t: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Multiplicative tanh saturation with thermally modulated rate q(T) = exp(p4)*(1 + p6*T)."""
    q = np.exp(params[4]) * (1.0 + params[6] * t)
    return np.tanh(q * eps)


def _correction(strain: np.ndarray, t: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Linear strain/temperature correction absorbing residual trends."""
    return params[5] * strain + params[7] * t + params[8] * strain * t


def equation(strain: np.ndarray, temp: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Stress of an aluminium rod from strain and temperature.

    Stress = K(T) * |eps|^n(T, eps) * tanh(q(T) * eps) + linear correction,
    a multiplicative flow-stress form with bounded saturation and a
    temperature-coupled hardening exponent.
    """
    eps = np.abs(strain) + 1e-6
    t = temp
    K = _strength(t, params)
    n = _exponent(eps, t, params)
    sat = _saturation(eps, t, params)
    hardening = K * np.power(eps, n) * sat
    return hardening + _correction(strain, t, params)
# EVOLVE-BLOCK-END