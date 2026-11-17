"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
import numpy as np
from scipy.stats import norm


def acquisition(mu, sigma, f_best, cost):
    # Cost-aware expected improvement with an exploration bonus that
    # decays as cost grows, balancing EI-per-cost against uncertainty.
    sigma = np.maximum(sigma, 1e-9)
    improvement = f_best - mu
    z = improvement / sigma
    ei = improvement * norm.cdf(z) + sigma * norm.pdf(z)
    # Log-scaled cost penalty: keeps cheap regions attractive without
    # letting cost completely dominate the decision.
    cost_pen = np.log1p(cost)
    # Small UCB-style exploration term to avoid premature convergence.
    ucb = np.maximum(-mu, 0.0) + 1.5 * sigma
    score = (ei + 0.1 * ucb) / (cost_pen + 1e-9)
    return score
# EVOLVE-BLOCK-END
