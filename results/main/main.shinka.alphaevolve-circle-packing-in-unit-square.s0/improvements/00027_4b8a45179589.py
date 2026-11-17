"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
N = 26

# EVOLVE-BLOCK-START
import numpy as np


def _make_feasible(c, r):
    # Clip radii to walls, then shrink pairs so no two circles overlap.
    r = np.minimum(r, np.minimum.reduce([c[:, 0], 1 - c[:, 0], c[:, 1], 1 - c[:, 1]]))
    r = np.maximum(r, 0.0)
    n = len(c)
    for _ in range(5):
        changed = False
        for i in range(n):
            for j in range(i + 1, n):
                d = np.hypot(*(c[i] - c[j]))
                s = r[i] + r[j]
                if s > d and s > 0:
                    f = d / s
                    r[i] *= f
                    r[j] *= f
                    changed = True
        if not changed:
            break
    return np.maximum(r, 0.0)


def _grid_seed(rng=None, jitter=0.0):
    side = int(np.ceil(np.sqrt(N)))
    cells = [((i + 0.5) / side, (j + 0.5) / side) for i in range(side) for j in range(side)]
    c = np.array(cells[:N], dtype=float)
    if rng is not None and jitter > 0:
        c += rng.uniform(-jitter, jitter, size=c.shape)
    c = np.clip(c, 1e-3, 1 - 1e-3)
    r = np.full(N, 0.5 / side)
    return c, r


def _local_refine(c, r, maxiter=200):
    # Maximize sum of radii with SLSQP over variables (x, y, r).
    try:
        from scipy.optimize import minimize
    except Exception:
        return c, r
    n = len(c)
    iu, ju = np.triu_indices(n, 1)

    def obj(v):
        return -np.sum(v[2 * n:])

    def obj_grad(v):
        g = np.zeros_like(v)
        g[2 * n:] = -1.0
        return g

    def pair_cons(v):
        x = v[:n]
        y = v[n:2 * n]
        rr = v[2 * n:]
        d = np.hypot(x[iu] - x[ju], y[iu] - y[ju])
        return d - rr[iu] - rr[ju]

    def wall_cons(v):
        x = v[:n]
        y = v[n:2 * n]
        rr = v[2 * n:]
        return np.concatenate([x - rr, 1 - x - rr, y - rr, 1 - y - rr])

    cons = [
        {"type": "ineq", "fun": pair_cons},
        {"type": "ineq", "fun": wall_cons},
    ]
    v0 = np.concatenate([c[:, 0], c[:, 1], r])
    bounds = [(0, 1)] * (2 * n) + [(0, 0.5)] * n
    try:
        res = minimize(obj, v0, jac=obj_grad, bounds=bounds, constraints=cons,
                       method="SLSQP", options={"maxiter": maxiter, "ftol": 1e-12})
        v = res.x
        c2 = np.column_stack([v[:n], v[n:2 * n]])
        r2 = v[2 * n:]
        return np.clip(c2, 0, 1), r2
    except Exception:
        return c, r


def _score(c, r):
    r = _make_feasible(c, r.copy())
    return r.sum(), r


def construct():
    rng = np.random.default_rng(0)
    best_c, best_r = _grid_seed()
    best_s, best_r = _score(best_c, best_r)
    candidates = [(best_c, best_r)]
    for t in range(6):
        c, r = _grid_seed(rng, jitter=0.03)
        candidates.append((c, r))
    for c, r in candidates:
        c2, r2 = _local_refine(c, r)
        s, r2f = _score(c2, r2)
        if s > best_s:
            best_s, best_c, best_r = s, c2, r2f
    # Basin hopping around the incumbent: relocate small circles, re-refine, keep improvements.
    for _ in range(30):
        c = best_c.copy()
        r = best_r.copy()
        k = rng.integers(1, 4)
        idx = np.argsort(r)[:k]
        c[idx] = rng.uniform(0.05, 0.95, size=(k, 2))
        r[idx] = 0.02
        c2, r2 = _local_refine(c, r)
        s, r2f = _score(c2, r2)
        if s > best_s + 1e-9:
            best_s, best_c, best_r = s, c2, r2f
    return np.column_stack([best_c, best_r])
# EVOLVE-BLOCK-END