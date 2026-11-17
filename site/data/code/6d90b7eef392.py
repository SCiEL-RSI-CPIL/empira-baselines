"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
import numpy as np


def priority(item: float, bins: np.ndarray) -> np.ndarray:
    # Size-class / harmonic-style scoring with sharp dead-zone avoidance.
    # gap = leftover space if the item is placed in each bin.
    gap = bins - item
    # Dead zone: leftovers smaller than the smallest plausible future item
    # (Weibull items are mostly small/mid) are unusable slivers.
    sliver = 8.0
    # Sharp threshold penalty (steep logistic) on slivers.
    sliver_penalty = 1.0 / (1.0 + np.exp((gap - sliver) / 1.0))
    # Exact/near-exact fill reward: sharp Gaussian in the gap.
    exact = np.exp(-(gap / 2.0) ** 2)
    # Size-class matching: prefer bins whose remaining capacity (bins) is
    # close to a multiple of the item size class, so large items reserve
    # bins with large remaining capacity while small items fill slivers.
    # Harmonic-style ratio of remaining capacity to item size.
    ratio = bins / (item + 1e-9)
    harmonic = 1.0 / (1.0 + np.abs(ratio - np.round(ratio)))
    # Keep the bin fill level as a mild tie-breaker (fuller bins preferred).
    fill = (100.0 - bins) / 100.0
    score = 2.5 * exact + 0.8 * harmonic - 2.0 * sliver_penalty + 0.1 * fill
    # Guarantee finite, well-defined scores for all feasible bins.
    return np.nan_to_num(score, nan=0.0, posinf=0.0, neginf=-10.0)
# EVOLVE-BLOCK-END
