"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
import numpy as np
from scipy.stats import norm


def acquisition(mu, sigma, f_best, cost):
    # Expected improvement with a tempered cost penalty (exponent 0.4) and a
    # small exploration bonus (0.008 * sigma), both divided by cost^alpha.
    beta = 0.3
    explore = 0.005
    sigma = np.maximum(np.asarray(sigma, dtype=float), 1e-9)
    cost = np.maximum(np.asarray(cost, dtype=float), 1e-9)
    mu = np.asarray(mu, dtype=float)

    z = (f_best - mu) / sigma
    ei = (f_best - mu) * norm.cdf(z) + sigma * norm.pdf(z)
    # Discount only candidates above the median cost; cheap points stay undiscounted.
    c0 = np.median(cost)
    rel_cost = cost / (np.mean(cost) + 1e-9)
    discount = np.where(cost > c0, 1.0 + beta * np.log1p(rel_cost), 1.0)
    return (ei + explore * sigma) / discount
# EVOLVE-BLOCK-END