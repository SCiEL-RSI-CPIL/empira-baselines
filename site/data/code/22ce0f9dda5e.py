"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
N = 26

# EVOLVE-BLOCK-START
import numpy as np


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


def _grow_radii(c, rounds=50):
    # Greedy: set each radius to the largest value allowed by walls and neighbours.
    c = c.copy()
    x, y = c[:, 0], c[:, 1]
    d = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
    np.fill_diagonal(d, np.inf)
    for _ in range(rounds):
        r = c[:, 2]
        wall = np.minimum.reduce([x, 1 - x, y, 1 - y])
        # neighbour limit: r_i <= d_ij - r_j
        nb = np.min(d - r[None, :], axis=1)
        new = np.clip(np.minimum(wall, nb), 0.0, 0.5)
        if np.max(np.abs(new - r)) < 1e-14:
            c[:, 2] = new
            break
        c[:, 2] = new
    # Enforce exact feasibility by a tiny uniform shrink.
    c[:, 2] = np.maximum(c[:, 2] * (1 - 1e-12), 0.0)
    return c


def _relax(init, iters=400):
    # Stage 1: soft-penalty spreading of centers, maximizing radii via penalty.
    from scipy.optimize import minimize
    iu, ju = np.triu_indices(N, 1)

    def energy(v):
        x, y, r = v[:N], v[N:2 * N], v[2 * N:]
        dx = x[iu] - x[ju]
        dy = y[iu] - y[ju]
        d = np.sqrt(dx * dx + dy * dy + 1e-18)
        ov = np.maximum(0.0, r[iu] + r[ju] - d)
        wall = (np.maximum(0.0, r - x) + np.maximum(0.0, x + r - 1)
                + np.maximum(0.0, r - y) + np.maximum(0.0, y + r - 1))
        e = np.sum(ov * ov) + np.sum(wall * wall) - 0.02 * np.sum(r)
        gx = np.zeros(N); gy = np.zeros(N); gr = np.zeros(N)
        coef = 2 * ov
        ux = dx / d; uy = dy / d
        np.add.at(gx, iu, -coef * ux)
        np.add.at(gx, ju, coef * ux)
        np.add.at(gy, iu, -coef * uy)
        np.add.at(gy, ju, coef * uy)
        np.add.at(gr, iu, coef)
        np.add.at(gr, ju, coef)
        gx += 2 * (np.maximum(0.0, r - x) * -1 + np.maximum(0.0, x + r - 1))
        gy += 2 * (np.maximum(0.0, r - y) * -1 + np.maximum(0.0, y + r - 1))
        gr += 2 * (np.maximum(0.0, r - x) + np.maximum(0.0, x + r - 1)
                   + np.maximum(0.0, r - y) + np.maximum(0.0, y + r - 1))
        gr -= 0.02
        return e, np.concatenate([gx, gy, gr])

    v0 = np.concatenate([init[:, 0], init[:, 1], np.minimum(init[:, 2], 0.08)])
    res = minimize(energy, v0, jac=True, method="L-BFGS-B",
                   bounds=[(0, 1)] * (2 * N) + [(0, 0.5)] * N,
                   options={"maxiter": iters})
    v = res.x
    return np.stack([v[:N], v[N:2 * N], v[2 * N:]], axis=1)


def _polish(init, iters=500):
    # Stage 2: exact SLSQP with analytic Jacobian.
    from scipy.optimize import minimize
    I, J = np.triu_indices(N, 1)
    P = len(I)

    def obj(v):
        return -np.sum(v[2 * N:])

    def obj_grad(v):
        g = np.zeros_like(v)
        g[2 * N:] = -1.0
        return g

    def cons(v):
        x = v[:N]; y = v[N:2 * N]; r = v[2 * N:]
        dx = x[I] - x[J]; dy = y[I] - y[J]
        pair = dx * dx + dy * dy - (r[I] + r[J]) ** 2
        bnd = np.concatenate([x - r, 1 - x - r, y - r, 1 - y - r])
        return np.concatenate([pair, bnd])

    def cons_jac(v):
        x = v[:N]; y = v[N:2 * N]; r = v[2 * N:]
        dx = x[I] - x[J]; dy = y[I] - y[J]
        rs = r[I] + r[J]
        Jm = np.zeros((P + 4 * N, 3 * N))
        rows = np.arange(P)
        Jm[rows, I] = 2 * dx
        Jm[rows, J] = -2 * dx
        Jm[rows, N + I] = 2 * dy
        Jm[rows, N + J] = -2 * dy
        Jm[rows, 2 * N + I] = -2 * rs
        Jm[rows, 2 * N + J] = -2 * rs
        eye = np.eye(N)
        b = P
        Jm[b:b + N, :N] = eye
        Jm[b:b + N, 2 * N:] = -eye
        Jm[b + N:b + 2 * N, :N] = -eye
        Jm[b + N:b + 2 * N, 2 * N:] = -eye
        Jm[b + 2 * N:b + 3 * N, N:2 * N] = eye
        Jm[b + 2 * N:b + 3 * N, 2 * N:] = -eye
        Jm[b + 3 * N:b + 4 * N, N:2 * N] = -eye
        Jm[b + 3 * N:b + 4 * N, 2 * N:] = -eye
        return Jm

    v0 = np.concatenate([init[:, 0], init[:, 1], init[:, 2]])
    res = minimize(obj, v0, jac=obj_grad, method="SLSQP",
                   constraints=[{"type": "ineq", "fun": cons, "jac": cons_jac}],
                   bounds=[(0, 1)] * (2 * N) + [(0, 0.5)] * N,
                   options={"maxiter": iters, "ftol": 1e-15})
    v = res.x
    return np.stack([v[:N], v[N:2 * N], v[2 * N:]], axis=1)


def _grid_seed():
    side = int(np.ceil(np.sqrt(N)))
    cells = [((i + 0.5) / side, (j + 0.5) / side, 0.5 / side - 1e-3)
             for i in range(side) for j in range(side)]
    return np.array(cells[:N])


def construct():
    rng = np.random.default_rng(0)
    seeds = [_grid_seed()]
    base = _grid_seed()
    for _ in range(20):
        jit = base.copy()
        jit[:, :2] += rng.normal(0, 0.03, (N, 2))
        jit[:, :2] = np.clip(jit[:, :2], 0.05, 0.95)
        jit[:, 2] = 0.05
        seeds.append(jit)
    for _ in range(40):
        seeds.append(np.column_stack([rng.uniform(0.05, 0.95, N),
                                      rng.uniform(0.05, 0.95, N),
                                      rng.uniform(0.01, 0.08, N)]))
    # Stage 1: cheap relaxation for all seeds, rank by grown radius sum.
    pool = []
    for s in seeds:
        try:
            c = _relax(s)
            c = _grow_radii(c)
            pool.append((np.sum(c[:, 2]) if _feasible(c) else -1.0, c))
        except Exception:
            continue
    pool.sort(key=lambda t: -t[0])
    # Stage 2: exact polish on the top candidates only.
    best = _grid_seed()
    best_score = np.sum(best[:, 2]) if _feasible(best) else -1.0
    for _, c in pool[:16]:
        try:
            cand = _polish(c, iters=1000)
            cand = _grow_radii(cand)
            if _feasible(cand):
                sc = np.sum(cand[:, 2])
                if sc > best_score:
                    best, best_score = cand, sc
        except Exception:
            continue
    return best
# EVOLVE-BLOCK-END