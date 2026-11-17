"""Child solution v3: parent multi-start pipeline (30 starts, uniform/grid/
symmetric/row seeds), top-4 distinct basins, deep single-incumbent basin-hopping
with escalating perturbation sigma after stalls."""
N = 26

# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize, linprog


def _lp_radii(centers):
    n = centers.shape[0]
    x = centers[:, 0]
    y = centers[:, 1]
    c = -np.ones(n)
    iu, ju = np.triu_indices(n, 1)
    m = len(iu)
    A_pair = np.zeros((m, n))
    A_pair[np.arange(m), iu] = 1.0
    A_pair[np.arange(m), ju] = 1.0
    b_pair = np.hypot(x[iu] - x[ju], y[iu] - y[ju])
    ar = np.arange(n)
    A_bnd = np.zeros((4 * n, n))
    A_bnd[ar, ar] = 1.0
    A_bnd[n + ar, ar] = 1.0
    A_bnd[2 * n + ar, ar] = 1.0
    A_bnd[3 * n + ar, ar] = 1.0
    b_bnd = np.maximum(np.concatenate([x, 1 - x, y, 1 - y]), 0.0)
    A = np.vstack([A_pair, A_bnd])
    b = np.concatenate([b_pair, b_bnd])
    try:
        res = linprog(c, A_ub=A, b_ub=b, bounds=[(0, None)] * n, method="highs")
    except Exception:
        return None
    if not res.success:
        return None
    return np.maximum(res.x - 1e-12, 0.0)


def _pack_slsqp(X0, n, maxiter=500):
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
        J[ar, ar] = 1.0
        J[ar, 2 * n + ar] = -1.0
        J[n + ar, ar] = -1.0
        J[n + ar, 2 * n + ar] = -1.0
        J[2 * n + ar, n + ar] = 1.0
        J[2 * n + ar, 2 * n + ar] = -1.0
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
                       bounds=bounds, options={"maxiter": maxiter, "ftol": 1e-12})
        return res.x
    except Exception:
        return None


def _grid_seed(n, rng, jitter):
    cols = 6
    rows_n = int(np.ceil(n / cols))
    pts = []
    for k in range(n):
        i, j = k % cols, k // cols
        pts.append(((i + 0.5) / cols, (j + 0.5) / rows_n))
    pts = np.array(pts) + jitter * rng.standard_normal((n, 2))
    return np.clip(pts, 0.05, 0.95)


def _symmetric_seed(n, rng):
    # Devised from Plan: point-symmetric about (0.5,0.5).
    half = n // 2
    pts = rng.uniform(0.05, 0.5, size=(half, 2))
    pts = np.vstack([pts, 1 - pts])
    if n % 2 == 1:
        pts = np.vstack([pts, [[0.5, 0.5]]])
    pts = pts + 0.01 * rng.standard_normal(pts.shape)
    return np.clip(pts, 0.05, 0.95)


def _row_seed(n, rng, jitter=0.01):
    # Devised from Plan: row layouts, counts from {4,5,6,7} summing to n.
    while True:
        counts = []
        total = 0
        while total < n:
            c = int(rng.choice([4, 5, 6, 7]))
            counts.append(c)
            total += c
        if total == n:
            break
    n_rows = len(counts)
    ys = np.linspace(0.1, 0.9, n_rows)
    pts = []
    for ri, c in enumerate(counts):
        xs = np.linspace(0.1, 0.9, c)
        for x in xs:
            pts.append((x, ys[ri]))
    pts = np.array(pts)[:n]
    pts = pts + jitter * rng.standard_normal(pts.shape)
    return np.clip(pts, 0.05, 0.95)


def _lattice_seed(n, rng, jitter=0.015):
    while True:
        counts = []
        total = 0
        while total < n:
            c = int(rng.choice([4, 5, 6]))
            counts.append(c)
            total += c
        if total == n:
            break
    n_rows = len(counts)
    ys = np.linspace(0.1, 0.9, n_rows)
    pts = []
    for ri, c in enumerate(counts):
        width = 0.8
        spacing = width / max(c, 1)
        shift = 0.5 * spacing if ri % 2 == 1 else 0.0
        for k in range(c):
            x = 0.1 + shift + (k + 0.5) * spacing
            pts.append((x, ys[ri]))
    pts = np.array(pts)[:n]
    pts = pts + jitter * rng.standard_normal(pts.shape)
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


def _repair(X, n):
    """Safety valve: take SLSQP centers, re-solve radii via LP, verify."""
    if X is None:
        return None
    centers = np.clip(np.stack([X[:n], X[n:2 * n]], axis=1), 0.0, 1.0)
    r = _lp_radii(centers)
    if r is None or not _valid(centers, r):
        return None
    return float(np.sum(r)), np.column_stack([centers, r])


def _fallback(n):
    side = 5
    cells = [((i + 0.5) / side, (j + 0.5) / side, 0.5 / side - 1e-3)
             for i in range(side) for j in range(side)]
    cells.append((0.5, 0.5, 0.01))
    return np.array(cells[:n])


def construct():
    n = N
    t0 = time.time()
    best_val = -1.0
    best_arr = None
    elites = []  # (val, arr, X)

    # Stage A: multi-start (uniform, grid, symmetric, row, lattice seeds)
    for seed in range(30):
        if time.time() - t0 > 40.0:
            break
        rng = np.random.default_rng(seed)
        if seed < 10:
            C0 = rng.uniform(0.1, 0.9, size=(n, 2))
        elif seed < 15:
            C0 = _grid_seed(n, rng, 0.02)
        elif seed < 19:
            C0 = _symmetric_seed(n, rng)
        elif seed < 23:
            C0 = _row_seed(n, rng, 0.01)
        else:
            C0 = _lattice_seed(n, rng)
        r0 = np.full(n, 0.05)
        X0 = np.concatenate([C0[:, 0], C0[:, 1], r0])
        X = _pack_slsqp(X0, n)
        out = _repair(X, n)
        if out is None:
            continue
        val, arr = out
        elites.append((val, arr, X))
        if val > best_val:
            best_val, best_arr = val, arr

    # Keep top-4 distinct basins
    elites.sort(key=lambda t: -t[0])
    distinct = []
    for val, arr, X in elites:
        if all(abs(val - d[0]) > 1e-4 for d in distinct):
            distinct.append((val, arr, X))
        if len(distinct) >= 4:
            break

    # Stage B: elite basin-hopping; deep budget on the best basin
    for b, (bval, barr, bX) in enumerate(distinct):
        budget = 150 if b == 0 else 30
        no_improve = 0
        cur_val, cur_arr, cur_X = bval, barr, bX.copy()
        for k in range(budget):
            if time.time() - t0 > 82.0 or no_improve >= 40:
                break
            rng = np.random.default_rng(7000 + 100 * b + k)
            X = cur_X.copy()
            C = np.stack([X[:n], X[n:2 * n]], axis=1)
            m_sel = int(rng.integers(2, 5))
            idx = rng.choice(n, size=m_sel, replace=False)
            # Escalating perturbation after stalls to escape the 2.632 attractor
            if no_improve >= 20:
                sigma = rng.uniform(0.07, 0.10)
            else:
                sigma = rng.uniform(0.04, 0.07)
            C[idx] += rng.normal(0.0, sigma, size=(m_sel, 2))
            C = np.clip(C, 0.0, 1.0)
            r = X[2 * n:].copy()  # keep current radii
            X0 = np.concatenate([C[:, 0], C[:, 1], r])
            Xn = _pack_slsqp(X0, n, maxiter=300)
            out = _repair(Xn, n)
            if out is not None and out[0] > cur_val + 1e-10:
                cur_val, cur_arr = out
                cur_X = Xn
                no_improve = 0
            else:
                no_improve += 1
        if cur_val > best_val + 1e-10:
            best_val, best_arr = cur_val, cur_arr

    if best_arr is None:
        return _fallback(n)
    return best_arr
# EVOLVE-BLOCK-END
