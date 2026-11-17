"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
N = 38

# EVOLVE-BLOCK-START
import numpy as np


def construct():
    # fcc lattice sites closest to the centre (truncated-octahedron-like), relaxed locally.
    r_nn = 2 ** (1 / 6)  # LJ nearest-neighbour distance
    a = r_nn * np.sqrt(2)  # fcc conventional lattice constant
    rng = range(-4, 5)
    pts = []
    for i in rng:
        for j in rng:
            for k in rng:
                if (i + j + k) % 2 == 0:  # fcc sublattice
                    pts.append((i, j, k))
    pts = np.array(pts, dtype=float) * (a / 2)
    order = np.argsort(np.sum(pts ** 2, axis=1) + 1e-9 * np.arange(len(pts)))
    pos = pts[order[:N]]
    pos -= pos.mean(axis=0)
    try:
        pos = science_chemistry.relax(pos)
    except Exception:
        pass
    return np.asarray(pos, dtype=float)
# EVOLVE-BLOCK-END