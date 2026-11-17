"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
N = 38

# EVOLVE-BLOCK-START
import numpy as np


def _lj_energy(X):
    d = X[:, None, :] - X[None, :, :]
    r2 = np.sum(d * d, axis=-1)
    iu = np.triu_indices(len(X), 1)
    r2 = r2[iu]
    inv6 = 1.0 / r2 ** 3
    return float(np.sum(4.0 * (inv6 * inv6 - inv6)))


def _fcc_seeds():
    seeds = []
    r = 4
    grid = [(i, j, k) for i in range(-r, r + 1) for j in range(-r, r + 1) for k in range(-r, r + 1)]
    base = np.array(grid, dtype=float)
    fcc_mask = (np.round(base).astype(int).sum(axis=1) % 2 == 0)
    fcc_pts = base[fcc_mask]
    # Lattice site-centred and octahedral-hole-centred variants
    offsets = [np.zeros(3), np.array([0.5, 0.5, 0.5])]
    for off in offsets:
        for spacing in (1.08, 1.10, 1.12):
            a = spacing * np.sqrt(2.0)
            pts = (fcc_pts + off) * (a / 2.0)
            for cut in ("max", "l1"):
                if cut == "max":
                    s = np.max(np.abs(pts), axis=1)
                else:
                    s = np.sum(np.abs(pts), axis=1) * (2.0 / 3.0)
                order = np.argsort(s + 1e-9 * np.linalg.norm(pts, axis=1))
                seed = pts[order[:N]]
                seeds.append(seed - seed.mean(axis=0))
    return seeds


def construct():
    # Multi-start: several FCC truncated-octahedron cuts, each locally relaxed;
    # keep the lowest-energy basin.
    best, best_e = None, np.inf
    for seed in _fcc_seeds():
        try:
            cand = np.asarray(science_chemistry.relax(seed), dtype=float)
        except Exception:
            cand = np.asarray(seed, dtype=float)
        if not np.all(np.isfinite(cand)):
            continue
        e = _lj_energy(cand)
        if e < best_e:
            best_e, best = e, cand
    if best is None:
        best = np.asarray(_fcc_seeds()[0], dtype=float)
    return best
# EVOLVE-BLOCK-END