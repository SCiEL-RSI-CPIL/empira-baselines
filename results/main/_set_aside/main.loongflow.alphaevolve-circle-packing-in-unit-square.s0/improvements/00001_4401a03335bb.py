"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
N = 26

# EVOLVE-BLOCK-START
import numpy as np
from scipy.optimize import minimize, linprog


def _lp_radii(centers):
    """Given fixed centers, solve LP for max sum of radii (safe, feasible)."""
    n = centers.shape[0]
    x = centers[:, 0]
    y = centers[:, 1]
    # variables r_0..r_{n-1}; maximize sum r -> minimize -sum r
    c = -np.ones(n)
    rows = []
    b = []
    for i in range(n):
        for j in range(i + 1, n):
            d = np.hypot(x[i] - x[j], y[i] - y[j])
            row = np.zeros(n)
            row[i] = 1.0
            row[j] = 1.0
            rows.append(row)
            b.append(d)
    for i in range(n):
        for bound in (x[i], 1 - x[i], y[i], 1 - y[i]):
            row = np.zeros(n)
            row[i] = 1.0
            rows.append(row)
            b.append(max(bound, 0.0))
    A = np.array(rows)
    b = np.array(b)
    res = linprog(c, A_ub=A, b_ub=b, bounds=[(0, None)] * n, method="highs")
    if not res.success:
        return None
    return np.maximum(res.x - 1e-12, 0.0)


def _pack_slsqp(X0, n):
    iu, ju = np.triu_indices(n, 1)
    m = len(iu)

    def f(X):
        return -np.sum(X[2 * n:])

    def grad_f(X):
        g = np.zeros_like(X)
        g[2 * n:] = -1.0
        return g

    def pair_con(X):
        x = X[:n]
        y = X[n:2 * n]
        r = X[2 * n:]
        dx = x[iu] - x[ju]
        dy = y[iu] - y[ju]
        rs = r[iu] + r[ju]
        return dx * dx + dy * dy - rs * rs

    def pair_jac(X):
        x = X[:n]
        y = X[n:2 * n]
        r = X[2 * n:]
        J = np.zeros((m, 3 * n))
        dx = x[iu] - x[ju]
        dy = y[iu] - y[ju]
        rs = r[iu] + r[ju]
        idx = np.arange(m)
        J[idx, iu] = 2 * dx
        J[idx, ju] = -2 * dx
        J[idx, n + iu] = 2 * dy
        J[idx, n + ju] = -2 * dy
        J[idx, 2 * n + iu] = -2 * rs
        J[idx, 2 * n + ju] = -2 * rs
        return J

    def bound_con(X):
        x = X[:n]
        y = X[n:2 * n]
        r = X[2 * n:]
        return np.concatenate([x - r, 1 - x - r, y - r, 1 - y - r])

    def bound_jac(X):
        J = np.zeros((4 * n, 3 * n))
        ar = np.arange(n)
        # x - r
        J[ar, ar] = 1.0
        J[ar, 2 * n + ar] = -1.0
        # 1 - x - r
        J[n + ar, ar] = -1.0
        J[n + ar, 2 * n + ar] = -1.0
        # y - r
        J[2 * n + ar, n + ar] = 1.0
        J[2 * n + ar, 2 * n + ar] = -1.0
        # 1 - y - r
        J[3 * n + ar, n + ar] = -1.0
        J[3 * n + ar, 2 * n + ar] = -1.0
        return J

    bounds = [(0, 1)] * (2 * n) + [(0, 0.5)] * n
    cons = [
        {"type": "ineq", "fun": pair_con, "jac": pair_jac},
        {"type": "ineq", "fun": bound_con, "jac": bound_jac},
    ]
    try:
        res = minimize(f, X0, method="SLSQP", jac=grad_f, constraints=cons,
                       bounds=bounds, options={"maxiter": 500, "ftol": 1e-12})
        return res.x
    except Exception:
        return None


def _grid_seed(n, rng, jitter):
    # roughly 6x5 grid of centers (for n=26), then jitter
    cols = 6
    rows_n = int(np.ceil(n / cols))
    pts = []
    for k in range(n):
        i, j = k % cols, k // cols
        pts.append(((i + 0.5) / cols, (j + 0.5) / rows_n))
    pts = np.array(pts) + jitter * rng.standard_normal((n, 2))
    return np.clip(pts, 0.05, 0.95)


def _valid(centers, r):
    n = len(r)
    if np.any(r < -1e-12):
        return False
    for i in range(n):
        x, y = centers[i]
        if x - r[i] < -1e-9 or x + r[i] > 1 + 1e-9:
            return False
        if y - r[i] < -1e-9 or y + r[i] > 1 + 1e-9:
            return False
        for j in range(i + 1, n):
            d = np.hypot(x - centers[j, 0], y - centers[j, 1])
            if d < r[i] + r[j] - 1e-9:
                return False
    return True


def construct():
    n = N
    best_val = -1.0
    best_arr = None
    for seed in range(30):
        rng = np.random.default_rng(seed)
        if seed % 2 == 0:
            C0 = rng.uniform(0.1, 0.9, size=(n, 2))
        else:
            C0 = _grid_seed(n, rng, 0.02)
        r0 = np.full(n, 0.05)
        X0 = np.concatenate([C0[:, 0], C0[:, 1], r0])
        X = _pack_slsqp(X0, n)
        if X is None:
            continue
        centers = np.stack([X[:n], X[n:2 * n]], axis=1)
        centers = np.clip(centers, 0.0, 1.0)
        r = _lp_radii(centers)
        if r is None or not _valid(centers, r):
            continue
        val = float(np.sum(r))
        if val > best_val:
            best_val = val
            best_arr = np.column_stack([centers, r])

    if best_arr is None:
        # fallback: 5x5+1 grid seed
        side = 5
        cells = [((i + 0.5) / side, (j + 0.5) / side, 0.5 / side - 1e-3)
                 for i in range(side) for j in range(side)]
        cells.append((0.5, 0.5, 0.01))
        return np.array(cells[:n])
    return best_arr
# EVOLVE-BLOCK-END