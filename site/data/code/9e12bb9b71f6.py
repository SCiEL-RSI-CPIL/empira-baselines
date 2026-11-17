"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
N = 26

# EVOLVE-BLOCK-START
import numpy as np


def _grid_seed():
    side = int(np.ceil(np.sqrt(N)))
    cells = [((i + 0.5) / side, (j + 0.5) / side, 0.5 / side - 1e-3) for i in range(side) for j in range(side)]
    return np.array(cells[:N])


def _feasible(c, tol=1e-9):
    x, y, r = c[:, 0], c[:, 1], c[:, 2]
    if np.any(r < 0):
        return False
    if np.any(x - r < -tol) or np.any(x + r > 1 + tol):
        return False
    if np.any(y - r < -tol) or np.any(y + r > 1 + tol):
        return False
    for i in range(N):
        for j in range(i + 1, N):
            d = np.hypot(x[i] - x[j], y[i] - y[j])
            if d < r[i] + r[j] - tol:
                return False
    return True


def _repair(c):
    # Shrink radii so the configuration is strictly feasible.
    c = c.copy()
    c[:, 2] = np.maximum(c[:, 2], 0.0)
    c[:, 2] = np.minimum(c[:, 2], np.minimum.reduce([c[:, 0], 1 - c[:, 0], c[:, 1], 1 - c[:, 1]]))
    for _ in range(200):
        changed = False
        for i in range(N):
            for j in range(i + 1, N):
                d = np.hypot(c[i, 0] - c[j, 0], c[i, 1] - c[j, 1])
                s = c[i, 2] + c[j, 2]
                if d < s and s > 0:
                    f = d / s * (1 - 1e-12)
                    c[i, 2] *= f
                    c[j, 2] *= f
                    changed = True
        if not changed:
            break
    return c


def _optimize(init, iters=1000):
    from scipy.optimize import minimize

    iu = np.triu_indices(N, 1)

    def obj(v):
        return -np.sum(v[2 * N:])

    def obj_grad(v):
        g = np.zeros_like(v)
        g[2 * N:] = -1.0
        return g

    def cons(v):
        x = v[:N]
        y = v[N:2 * N]
        r = v[2 * N:]
        dx = x[iu[0]] - x[iu[1]]
        dy = y[iu[0]] - y[iu[1]]
        pair = dx * dx + dy * dy - (r[iu[0]] + r[iu[1]]) ** 2
        bnd = np.concatenate([x - r, 1 - x - r, y - r, 1 - y - r])
        return np.concatenate([pair, bnd])

    v0 = np.concatenate([init[:, 0], init[:, 1], init[:, 2]])
    res = minimize(obj, v0, jac=obj_grad, method="SLSQP",
                   constraints=[{"type": "ineq", "fun": cons}],
                   bounds=[(0, 1)] * (2 * N) + [(0, 0.5)] * N,
                   options={"maxiter": iters, "ftol": 1e-12})
    v = res.x
    return np.stack([v[:N], v[N:2 * N], v[2 * N:]], axis=1)


def construct():
    rng = np.random.default_rng(0)
    best = _grid_seed()
    best_score = np.sum(best[:, 2]) if _feasible(best) else -1.0
    starts = [best]
    for _ in range(40):
        starts.append(np.column_stack([rng.uniform(0.05, 0.95, N),
                                       rng.uniform(0.05, 0.95, N),
                                       rng.uniform(0.01, 0.08, N)]))
    for s in starts:
        try:
            cand = _optimize(s)
            cand = _repair(cand)
            if _feasible(cand):
                sc = np.sum(cand[:, 2])
                if sc > best_score:
                    best, best_score = cand, sc
        except Exception:
            continue
    return best
# EVOLVE-BLOCK-END