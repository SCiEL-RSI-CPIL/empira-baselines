"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
N = 26

# EVOLVE-BLOCK-START
import numpy as np


def _grid_seed():
    side = int(np.ceil(np.sqrt(N)))
    cells = [((i + 0.5) / side, (j + 0.5) / side, 0.5 / side - 1e-3)
             for i in range(side) for j in range(side)]
    return np.array(cells[:N])


def _feasible(c, tol=1e-9):
    x, y, r = c[:, 0], c[:, 1], c[:, 2]
    if np.any(r < 0):
        return False
    if np.any(x - r < -tol) or np.any(x + r > 1 + tol):
        return False
    if np.any(y - r < -tol) or np.any(y + r > 1 + tol):
        return False
    d = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
    s = r[:, None] + r[None, :]
    np.fill_diagonal(s, 0.0)
    np.fill_diagonal(d, np.inf)
    return bool(np.all(d >= s - tol))


def _repair(c):
    # Shrink radii (vectorized pairwise pass) until strictly feasible.
    c = c.copy()
    c[:, 2] = np.maximum(c[:, 2], 0.0)
    c[:, 2] = np.minimum(c[:, 2], np.minimum.reduce(
        [c[:, 0], 1 - c[:, 0], c[:, 1], 1 - c[:, 1]]))
    for _ in range(500):
        d = np.hypot(c[:, 0][:, None] - c[:, 0][None, :],
                     c[:, 1][:, None] - c[:, 1][None, :])
        s = c[:, 2][:, None] + c[:, 2][None, :]
        np.fill_diagonal(d, np.inf)
        np.fill_diagonal(s, 0.0)
        bad = d < s
        if not np.any(bad):
            break
        f = np.where(bad, d / np.maximum(s, 1e-300) * (1 - 1e-12), 1.0)
        fac = np.min(f, axis=1)
        c[:, 2] *= np.minimum(fac, 1.0)
    return c


def _optimize(init, iters=1000):
    from scipy.optimize import minimize

    iu0, iu1 = np.triu_indices(N, 1)
    M = len(iu0)
    idx = np.arange(N)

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
        dx = x[iu0] - x[iu1]
        dy = y[iu0] - y[iu1]
        pair = dx * dx + dy * dy - (r[iu0] + r[iu1]) ** 2
        bnd = np.concatenate([x - r, 1 - x - r, y - r, 1 - y - r])
        return np.concatenate([pair, bnd])

    def cons_jac(v):
        x = v[:N]
        y = v[N:2 * N]
        r = v[2 * N:]
        m = M + 4 * N
        J = np.zeros((m, 3 * N))
        dx = x[iu0] - x[iu1]
        dy = y[iu0] - y[iu1]
        s = r[iu0] + r[iu1]
        rows = np.arange(M)
        # pairwise non-overlap
        J[rows, iu0] = 2 * dx
        J[rows, iu1] = -2 * dx
        J[rows, N + iu0] = 2 * dy
        J[rows, N + iu1] = -2 * dy
        J[rows, 2 * N + iu0] = -2 * s
        J[rows, 2 * N + iu1] = -2 * s
        # x - r >= 0
        J[M + idx, idx] = 1.0
        J[M + idx, 2 * N + idx] = -1.0
        # 1 - x - r >= 0
        J[M + N + idx, idx] = -1.0
        J[M + N + idx, 2 * N + idx] = -1.0
        # y - r >= 0
        J[M + 2 * N + idx, N + idx] = 1.0
        J[M + 2 * N + idx, 2 * N + idx] = -1.0
        # 1 - y - r >= 0
        J[M + 3 * N + idx, N + idx] = -1.0
        J[M + 3 * N + idx, 2 * N + idx] = -1.0
        return J

    v0 = np.concatenate([init[:, 0], init[:, 1], init[:, 2]])
    res = minimize(obj, v0, jac=obj_grad, method="SLSQP",
                   constraints=[{"type": "ineq", "fun": cons, "jac": cons_jac}],
                   bounds=[(0, 1)] * (2 * N) + [(0, 0.5)] * N,
                   options={"maxiter": iters, "ftol": 1e-12})
    v = res.x
    return np.stack([v[:N], v[N:2 * N], v[2 * N:]], axis=1)


def construct():
    rng = np.random.default_rng(0)
    best = _grid_seed()
    best_score = np.sum(best[:, 2]) if _feasible(best) else -1.0
    starts = [best]
    side = int(np.ceil(np.sqrt(N)))
    for _ in range(60):
        # jittered grid seeds explore near-lattice basins
        g = _grid_seed()
        g[:, :2] += rng.normal(0, 0.03, (N, 2))
        g[:, :2] = np.clip(g[:, :2], 0.05, 0.95)
        g[:, 2] = rng.uniform(0.02, 0.09, N)
        starts.append(g)
    for _ in range(60):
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