"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
N = 38

# EVOLVE-BLOCK-START
import numpy as np


def _lj_energy_grad(x):
    p = x.reshape(-1, 3)
    d = p[:, None, :] - p[None, :, :]
    r2 = (d ** 2).sum(-1)
    np.fill_diagonal(r2, 1.0)
    inv2 = 1.0 / r2
    inv6 = inv2 ** 3
    e = 4.0 * (inv6 * inv6 - inv6)
    np.fill_diagonal(e, 0.0)
    energy = 0.5 * e.sum()
    # dE/dr_ij * (1/r) factor: -24*(2 r^-14 - r^-8) ... expressed via inv2
    f = 24.0 * (2.0 * inv6 * inv6 - inv6) * inv2
    np.fill_diagonal(f, 0.0)
    grad = -(f[:, :, None] * d).sum(1)
    return energy, grad.ravel()


def _relax(pos, steps=3000, lr=2e-3):
    x = pos.ravel().copy()
    v = np.zeros_like(x)
    for _ in range(steps):
        e, g = _lj_energy_grad(x)
        gn = np.max(np.abs(g))
        if gn < 1e-7:
            break
        step = min(lr, 0.05 / gn)
        v = 0.9 * v - step * g
        x = x + v
    return x.reshape(-1, 3)


def _energy(pos):
    e, _ = _lj_energy_grad(pos.ravel())
    return e


def _fcc_points(a, r):
    pts = []
    for i in range(-r, r + 1):
        for j in range(-r, r + 1):
            for k in range(-r, r + 1):
                if (i + j + k) % 2 == 0:
                    pts.append((i, j, k))
    return np.array(pts, dtype=float) * (a / 2.0)


def _truncated_octahedron_seeds():
    a = np.sqrt(2.0) * 1.09
    pts = _fcc_points(a, 4)
    seeds = []
    centres = [np.zeros(3), np.array([0.5, 0, 0]) * a, np.array([0.5, 0.5, 0.5]) * a]
    for c in centres:
        d = pts - c
        # octahedral-ish shell ordering with max-norm tie-breaking (truncated octahedron)
        key = np.abs(d).sum(1) + 0.25 * np.abs(d).max(1) + 1e-6 * np.linalg.norm(d, axis=1)
        idx = np.argsort(key)[:N]
        s = pts[idx] - pts[idx].mean(axis=0)
        seeds.append(s)
    return seeds


def construct():
    best_pos, best_e = None, np.inf
    for seed in _truncated_octahedron_seeds():
        pos = _relax(seed)
        e = _energy(pos)
        if e < best_e:
            best_e, best_pos = e, pos
    # guard against any numerical failure
    if best_pos is None or not np.all(np.isfinite(best_pos)) or best_pos.shape != (N, 3):
        side = int(np.ceil(N ** (1 / 3)))
        points = [(i, j, k) for i in range(side) for j in range(side) for k in range(side)]
        points.sort(key=lambda p: (p[0] - (side - 1) / 2) ** 2 + (p[1] - (side - 1) / 2) ** 2 + (p[2] - (side - 1) / 2) ** 2)
        return np.array(points[:N], dtype=float) * 1.12
    return best_pos
# EVOLVE-BLOCK-END