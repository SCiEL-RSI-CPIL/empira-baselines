"""Child solution: multi-start SLSQP + LP safety valve + symmetric/row seeds +
two-chain basin-hopping with reflection/rotation restart."""
N = 26

# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize, linprog


def _lp_radii(centers):
    """Given fixed centers, solve LP for max sum of radii (safe, feasible)."""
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


def _symmetric_seed(n, rng):
    # Point-symmetric about (0.5,0.5). Odd n puts one point at centre.
    half = n // 2
    pts = rng.uniform(0.05, 0.5, size=(half, 2))
    pts = np.vstack([pts, 1.0 - pts])
    if n % 2 == 1:
        pts = np.vstack([pts, [[0.5, 0.5]]])
    return np.clip(pts + 0.01 * rng.standard_normal(pts.shape), 0.05, 0.95)


def _row_seed(n, rng):
    # Row layouts with row counts from {4,5,6,7} summing to n.
    while True:
        counts = []
        total = 0
        while total < n:
            c = int(rng.choice([4, 5, 6, 7]))
            counts.append(c)
            total += c
        if total == n:
            break
    ys = np.linspace(0.1, 0.9, len(counts))
    pts = []
    for ri, c in enumerate(counts):
        for k in range(c):
            pts.append(((k + 0.5) / c, ys[ri]))
    pts = np.array(pts) + 0.01 * rng.standard_normal((n, 2))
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


def _chain(start_X, start_val, start_arr, n, seed_base, iters, t0, deadline,
           reflect_every=25):
    """Basin-hopping chain on one incumbent; radii kept on perturbation.
    Every reflect_every non-improving iterations: reflect/rotate the incumbent."""
    cur_val, cur_arr, cur_X = start_val, start_arr, start_X.copy()
    no_improve = 0
    restarts = 0
    for k in range(iters):
        if time.time() - t0 > deadline or no_improve >= 30:
            break
        if no_improve > 0 and no_improve % reflect_every == 0:
            # Devised from Plan: reflection/rotation restart (plan's restart move).
            C = np.stack([cur_X[:n], cur_X[n:2 * n]], axis=1)
            if restarts % 2 == 0:
                C = np.stack([1.0 - C[:, 0], C[:, 1]], axis=1)
            else:
                C = np.stack([C[:, 1], C[:, 0]], axis=1)
            restarts += 1
            r = cur_X[2 * n:].copy()
            X0 = np.concatenate([C[:, 0], C[:, 1], r])
            Xn = _pack_slsqp(X0, n, maxiter=300)
            out = _repair(Xn, n)
            if out is not None and out[0] > cur_val + 1e-10:
                cur_val, cur_arr, cur_X = out[0], out[1], Xn
                no_improve = 0
            else:
                no_improve += 1
            continue
        rng = np.random.default_rng(seed_base + k)
        X = cur_X.copy()
        C = np.stack([X[:n], X[n:2 * n]], axis=1)
        m_sel = int(rng.integers(2, 5))
        idx = rng.choice(n, size=m_sel, replace=False)
        sigma = rng.uniform(0.03, 0.07)
        C[idx] += rng.normal(0.0, sigma, size=(m_sel, 2))
        C = np.clip(C, 0.0, 1.0)
        r = X[2 * n:].copy()
        X0 = np.concatenate([C[:, 0], C[:, 1], r])
        Xn = _pack_slsqp(X0, n, maxiter=300)
        out = _repair(Xn, n)
        if out is not None and out[0] > cur_val + 1e-10:
            cur_val, cur_arr = out
            cur_X = Xn
            no_improve = 0
        else:
            no_improve += 1
    return cur_val, cur_arr, cur_X


def construct():
    n = N
    t0 = time.time()
    elites = []

    # Stage A: 12 starts (parent's proven seed families)
    for seed in range(12):
        if time.time() - t0 > 30.0:
            break
        rng = np.random.default_rng(seed)
        if seed < 3:
            C0 = rng.uniform(0.1, 0.9, size=(n, 2))
        elif seed < 6:
            C0 = _symmetric_seed(n, rng)
        elif seed < 9:
            C0 = _row_seed(n, rng)
        else:
            cols = 6
            rows_n = 5
            pts = np.array([((k % cols + 0.5) / cols, (k // cols + 0.5) / rows_n)
                            for k in range(n)])
            C0 = np.clip(pts + 0.02 * rng.standard_normal((n, 2)), 0.05, 0.95)
        r0 = np.full(n, 0.05)
        X0 = np.concatenate([C0[:, 0], C0[:, 1], r0])
        X = _pack_slsqp(X0, n)
        out = _repair(X, n)
        if out is None:
            continue
        val, arr = out
        elites.append((val, arr, X))

    # Top-2 distinct basins (|diff| > 1e-4)
    elites.sort(key=lambda t: -t[0])
    distinct = []
    for val, arr, X in elites:
        if all(abs(val - d[0]) > 1e-4 for d in distinct):
            distinct.append((val, arr, X))
        if len(distinct) >= 2:
            break

    best_val, best_arr, best_X = -1.0, None, None
    if elites:
        best_val, best_arr, best_X = elites[0][0], elites[0][1], elites[0][2]

    # Stage B: two-chain basin-hopping (C0 best, C1 second)
    for b, (sv, sarr, sX) in enumerate(distinct[:2]):
        iters = 120 if b == 0 else 40
        cv, carr, cX = _chain(sX, sv, sarr, n, 7000 + 100 * b, iters, t0, 75.0)
        if cv > best_val + 1e-10:
            best_val, best_arr, best_X = cv, carr, cX
        if time.time() - t0 > 75.0:
            break

    if best_arr is None:
        return _fallback(n)
    return best_arr
# EVOLVE-BLOCK-END
