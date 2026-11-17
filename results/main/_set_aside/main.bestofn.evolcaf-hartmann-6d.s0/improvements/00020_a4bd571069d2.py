"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
import numpy as np
from scipy.stats import norm


def acquisition(mu, sigma, f_best, cost):
    # Cost-aware expected improvement with an exploration bonus that
    # decays with cost, plus a mild UCB term for robustness on
    # multimodal shifted Hartmann instances.
    sigma = np.maximum(sigma, 1e-9)
    improvement = f_best - mu
    z = improvement / sigma
    ei = improvement * norm.cdf(z) + sigma * norm.pdf(z)
    ucb = -mu + 0.5 * sigma
    # Blend EI and UCB, then normalise by a softened cost so that cheap
    # points are preferred without starving expensive but promising ones.
    blended = 0.8 * ei + 0.2 * np.maximum(ucb, 0.0)
    return blended / np.power(cost, 0.7)
# EVOLVE-BLOCK-END
