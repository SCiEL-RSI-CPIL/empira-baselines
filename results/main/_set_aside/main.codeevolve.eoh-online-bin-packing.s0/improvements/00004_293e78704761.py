"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
import numpy as np


def priority(item: float, bins: np.ndarray) -> np.ndarray:
    # Multi-signal scoring: fill-quality, residual-gap usability, and item-size fit.
    bins = np.asarray(bins, dtype=float)
    cap = 100.0
    residual = bins - item  # slack left after placing the item (>= 0 for feasible bins)

    # Fill level of each bin after placement (higher = tighter packing).
    fill_after = (cap - residual) / cap

    # Ratio signal: how much of the bin the item occupies relative to remaining room.
    ratio = item / np.maximum(bins, 1e-9)

    # Penalise leftover gaps that are "dead" (too small to host typical items),
    # while mildly rewarding gaps that remain large enough to be useful later.
    dead_zone = 0.15 * cap
    dead_penalty = np.where(residual < dead_zone, 1.0, 0.0)
    usable_bonus = 1.0 / (1.0 + np.exp(-(residual - 2.0 * dead_zone) / (0.1 * cap)))

    # Sigmoid-shaped reward for near-exact fits, decaying smoothly with slack.
    tight_fit = np.exp(-residual / (0.05 * cap))

    score = (
        2.0 * fill_after
        + 1.5 * ratio
        + 1.0 * tight_fit
        + 0.5 * usable_bonus
        - 1.2 * dead_penalty
    )
    return score
# EVOLVE-BLOCK-END
