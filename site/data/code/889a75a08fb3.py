"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
import numpy as np
from scipy.stats import norm


def acquisition(mu, sigma, f_best, cost):
    # Expected improvement with a tempered cost penalty plus a small
    # exploration bonus, so cheap corner points do not dominate the search.
    alpha = 0.3
    c0 = 1.5
    explore = 0.01
    sigma = np.maximum(np.asarray(sigma, dtype=float), 1e-9)
    cost = np.maximum(np.asarray(cost, dtype=float), 1e-9)
    mu = np.asarray(mu, dtype=float)

    z = (f_best - mu) / sigma
    ei = np.maximum((f_best - mu) * norm.cdf(z) + sigma * norm.pdf(z), 0.0)
    # Power-law discount only above a fixed cost threshold; cheap points stay undiscounted.
    discount = np.where(cost > c0, np.power(cost, alpha), 1.0)
    return (ei + explore * sigma) / discount
# EVOLVE-BLOCK-END