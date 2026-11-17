"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
import numpy as np


def priority(item: float, bins: np.ndarray) -> np.ndarray:
    # Gaussian tightness on residual gap, a bonus for residuals landing near
    # well-packable targets (capacity/2, capacity/3), and a penalty for residuals
    # in a dead zone that few typical items can fill.
    bins = np.asarray(bins, dtype=float)
    residual = bins - item
    feasible = residual >= 0.0

    r = np.where(feasible, residual, 0.0)
    cap = max(float(np.max(bins)), 1e-9)
    r_norm = np.clip(r / cap, 0.0, 1.0)

    # (a) Gaussian kernel over the residual gap: favors near-zero leftovers
    # while staying smooth enough to trade off against flexibility.
    width = 0.03 + 0.05 * float(np.clip(item / cap, 0.0, 1.0))
    tight = np.exp(-(r_norm ** 2) / (2 * width ** 2))

    # (b) Well-packable residual targets: leftovers near cap/2 or cap/3 can be
    # completed by common item sizes, so give them a modest bonus.
    targ = np.maximum(np.exp(-((r_norm - 0.5) ** 2) / (2 * 0.04 ** 2)),
                      np.exp(-((r_norm - 1.0 / 3.0) ** 2) / (2 * 0.04 ** 2)))
    # Leftovers that are too large to be refilled by a typical item are less
    # useful targets, so taper the bonus for very large residuals.
    targ = targ * np.exp(-((r_norm - 0.4) ** 2) / (2 * 0.35 ** 2))

    # (c) Dead zone: leftovers smaller than the current item are hard to refill
    # with similarly sized items, so penalize them in proportion to how small
    # they are relative to the item.
    gap_ratio = np.clip(r / max(item, 1e-9), 0.0, 1.0)
    dead = np.where((r > 0) & (r < item), -0.6 * (1.0 - gap_ratio), 0.0)

    # (d) Item-relative fill: a high item/capacity ratio indicates a snug fit
    # in relative terms, which helps when bin sizes vary.
    fill = np.clip(item / np.maximum(bins, 1e-9), 0.0, 1.0)

    score = tight + 0.25 * targ + 0.2 * fill + dead

    # Infeasible bins get a score far below any feasible one.
    return np.where(feasible, score, -1e9)
# EVOLVE-BLOCK-END
