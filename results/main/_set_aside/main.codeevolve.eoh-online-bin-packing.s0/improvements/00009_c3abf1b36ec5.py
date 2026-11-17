"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
import numpy as np


def priority(item: float, bins: np.ndarray) -> np.ndarray:
    # Balanced-fit with dead-zone avoidance:
    # gap = leftover space if the item is placed in each bin.
    gap = bins - item
    # Typical item size scale used to define "dead zones" (leftovers too small
    # to host any future item of typical size).
    dead_zone = 0.15 * 100.0
    # Smooth penalty for leftovers that land in the dead zone (near-full bins
    # with unusable slivers). Logistic in gap around the dead-zone threshold.
    dead_penalty = 1.0 / (1.0 + np.exp((gap - dead_zone) / 3.0))
    # Reward near-exact fills: exponential decay of the gap.
    exact_reward = np.exp(-gap / 4.0)
    # Mild preference for bins that stay moderately filled (worst-fit flavour)
    # so mid-sized future items still have room: favour gaps around the
    # item-size scale rather than zero or very large.
    mid_pref = np.exp(-((gap - 0.5 * item) ** 2) / (2.0 * (0.5 * item + 1.0) ** 2))
    score = 2.0 * exact_reward + 1.0 * mid_pref - 1.5 * dead_penalty
    # Tiny tie-breaker on fill level (fuller bins slightly preferred).
    fill = (100.0 - bins) / 100.0
    score = score + 0.05 * fill
    return score
# EVOLVE-BLOCK-END
