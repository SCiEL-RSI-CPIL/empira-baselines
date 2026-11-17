"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
import numpy as np
from scipy.stats import norm


def acquisition(mu, sigma, f_best, cost):
    # Cost-aware EI with an exploration bonus that decays with cost,
    # plus a small penalty so cheap regions are not over-sampled.
    sigma = np.maximum(sigma, 1e-9)
    improvement = f_best - mu
    z = improvement / sigma
    ei = improvement * norm.cdf(z) + sigma * norm.pdf(z)
    # Log-cost scaling: EI per unit cost, tempered so expensive but
    # promising points are not discounted too aggressively.
    eipc = ei / np.power(cost, 0.8)
    # Upper-confidence exploration term, scaled by cost.
    ucb = (f_best - mu + 2.0 * sigma) / np.power(cost, 0.8)
    return 0.7 * eipc + 0.3 * np.maximum(ucb, 0.0)
# EVOLVE-BLOCK-END
