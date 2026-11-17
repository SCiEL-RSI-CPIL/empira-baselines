"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
import numpy as np
from scipy.stats import norm


def acquisition(mu, sigma, f_best, cost):
    # Cost-aware expected improvement with an exploration bonus that decays
    # with cost, and a mild penalty on very cheap points so the search does
    # not exhaust the budget on the cheapest corner of the box.
    sigma = np.maximum(sigma, 1e-9)
    improvement = f_best - mu
    z = improvement / sigma
    ei = improvement * norm.cdf(z) + sigma * norm.pdf(z)

    # Probability-of-improvement tie-breaker favours points that are likely
    # to beat the incumbent even when expected gain is small.
    pi = norm.cdf(z)

    # Log-scaled cost normalisation keeps the cost effect from dominating
    # when costs are close to 1 across the box.
    cost_factor = np.log1p(cost)

    score = (ei + 0.1 * sigma * pi) / (cost_factor + 1e-9)
    return score
# EVOLVE-BLOCK-END
