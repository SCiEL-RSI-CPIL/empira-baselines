"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
import numpy as np
from scipy.stats import norm


def acquisition(mu, sigma, f_best, cost):
    # Expected improvement; cost penalty applied only above a threshold
    # (power-law scaling for expensive candidates), and the exploration
    # bonus is scaled by the same cost factor.
    sigma = np.maximum(sigma, 1e-12)
    z = (f_best - mu) / sigma
    ei = (f_best - mu) * norm.cdf(z) + sigma * norm.pdf(z)
    ei = np.maximum(ei, 0.0)
    c0 = 1.5
    discount = np.where(cost > c0, np.power(np.maximum(cost, 1e-12), 0.3), 1.0)
    bonus = 0.01 * sigma * discount
    return (ei + bonus) / discount
# EVOLVE-BLOCK-END