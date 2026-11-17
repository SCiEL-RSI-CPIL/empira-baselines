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


def _optimize(init, iters=300):
    from scipy.optimize import minimize

    iu = np.triu_indices(N, 1)

    def obj(v):
        return -np.sum(v[2 * N:])

    def obj_grad(v):
        g = np.zeros_like(v)
        g[2 * N:] = -1.0
        return g

    I, J = iu
    P = len(I)

    def cons(v):
        x = v[:N]
        y = v[N:2 * N]
        r = v[2 * N:]
        dx = x[I] - x[J]
        dy = y[I] - y[J]
        pair = dx * dx + dy * dy - (r[I] + r[J]) ** 2
        bnd = np.concatenate([x - r, 1 - x - r, y - r, 1 - y - r])
        return np.concatenate([pair, bnd])

    def cons_jac(v):
        x = v[:N]
        y = v[N:2 * N]
        r = v[2 * N:]
        dx = x[I] - x[J]
        dy = y[I] - y[J]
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
        # x - r
        Jm[b:b + N, :N] = eye
        Jm[b:b + N, 2 * N:] = -eye
        # 1 - x - r
        Jm[b + N:b + 2 * N, :N] = -eye
        Jm[b + N:b + 2 * N, 2 * N:] = -eye
        # y - r
        Jm[b + 2 * N:b + 3 * N, N:2 * N] = eye
        Jm[b + 2 * N:b + 3 * N, 2 * N:] = -eye
        # 1 - y - r
        Jm[b + 3 * N:b + 4 * N, N:2 * N] = -eye
        Jm[b + 3 * N:b + 4 * N, 2 * N:] = -eye
        return Jm

    v0 = np.concatenate([init[:, 0], init[:, 1], init[:, 2]])
    res = minimize(obj, v0, jac=obj_grad, method="SLSQP",
                   constraints=[{"type": "ineq", "fun": cons, "jac": cons_jac}],
                   bounds=[(0, 1)] * (2 * N) + [(0, 0.5)] * N,
                   options={"maxiter": max(iters, 500), "ftol": 1e-15})
    v = res.x
    return np.stack([v[:N], v[N:2 * N], v[2 * N:]], axis=1)


def _feasible_radii(c):
    # Largest radii consistent with walls and nearest-neighbour gaps (halved).
    n = len(c)
    r = np.minimum.reduce([c[:, 0], 1 - c[:, 0], c[:, 1], 1 - c[:, 1]])
    d = np.sqrt(((c[:, None, :] - c[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(d, np.inf)
    r = np.minimum(r, 0.5 * d.min(axis=1))
    return np.maximum(r, 1e-3)


def _center_seed():
    # 5x5 grid plus one center circle (25 + 1 = 26 circles).
    pts = [((i + 0.5) / 5, (j + 0.5) / 5) for i in range(5) for j in range(5)]
    pts = pts[:N - 1] + [(0.5, 0.5)]
    return np.array([[x, y, 0.09] for x, y in pts[:N]])


def _hex_seed():
    # Hexagonal-offset rows: 5,6,5,6,4 style layout trimmed to N circles.
    rows = [5, 6, 5, 6, 4]
    pts = []
    for k, cnt in enumerate(rows):
        y = (k + 0.5) / len(rows)
        off = 0.5 / cnt if k % 2 else 0.0
        for m in range(cnt):
            pts.append(((m + 0.5) / cnt + off * 0.0, y))
    pts = pts[:N]
    while len(pts) < N:
        pts.append((0.5, 0.5))
    return np.array([[x, y, 0.08] for x, y in pts])


def construct():
    rng = np.random.default_rng(0)
    best = _grid_seed()
    best_score = np.sum(best[:, 2]) if _feasible(best) else -1.0
    starts = [best, _center_seed(), _hex_seed()]
    base = _grid_seed()
    for _ in range(8):
        jit = base.copy()
        jit[:, :2] += rng.uniform(-0.03, 0.03, (N, 2))
        jit[:, :2] = np.clip(jit[:, :2], 0.05, 0.95)
        jit[:, 2] = _feasible_radii(jit[:, :2])
        starts.append(jit)
    cen = _center_seed()
    for _ in range(4):
        jit = cen.copy()
        jit[:, :2] += rng.uniform(-0.02, 0.02, (N, 2))
        jit[:, :2] = np.clip(jit[:, :2], 0.05, 0.95)
        jit[:, 2] = _feasible_radii(jit[:, :2])
        starts.append(jit)
    for _ in range(6):
        starts.append(np.column_stack([rng.uniform(0.05, 0.95, N),
                                       rng.uniform(0.05, 0.95, N),
                                       np.full(N, 0.05)]))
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