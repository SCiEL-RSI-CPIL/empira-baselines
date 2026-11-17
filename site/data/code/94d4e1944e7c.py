"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
N = 38

# EVOLVE-BLOCK-START
import numpy as np


def construct():
    # fcc lattice (nearest-neighbour spacing ~ 2^(1/6)); take the N sites closest to a
    # central lattice site -> truncated octahedron, the known LJ38 global minimum motif.
    a = 2 ** (1 / 6) * np.sqrt(2)  # conventional cubic cell edge
    r = 4
    pts = []
    for i in range(-r, r + 1):
        for j in range(-r, r + 1):
            for k in range(-r, r + 1):
                if (i + j + k) % 2 == 0:
                    pts.append((i, j, k))
    pts = np.array(pts, dtype=float) * (a / 2)
    def lj_energy(X):
        d = X[:, None, :] - X[None, :, :]
        r2 = np.sum(d ** 2, axis=-1)
        iu = np.triu_indices(len(X), 1)
        inv6 = 1.0 / r2[iu] ** 3
        return float(np.sum(4.0 * (inv6 * inv6 - inv6)))

    best, best_e = None, np.inf
    # Octahedral-shell norms: |x|+|y|+|z| and max-norm mixtures give truncated-octahedron shapes.
    for w in (0.0, 0.3, 0.5, 0.7, 1.0):
        d1 = np.sum(np.abs(pts), axis=1)
        dinf = np.max(np.abs(pts), axis=1)
        key = d1 + w * dinf + 1e-9 * np.arange(len(pts))
        order = np.argsort(key, kind="stable")
        cluster = pts[order[:N]]
        cluster = cluster - cluster.mean(axis=0)
        cand = cluster
        try:
            cand = np.asarray(science_chemistry.relax(cluster), dtype=float)
        except Exception:
            pass
        e = lj_energy(cand)
        if e < best_e:
            best_e, best = e, cand
    return best
# EVOLVE-BLOCK-END