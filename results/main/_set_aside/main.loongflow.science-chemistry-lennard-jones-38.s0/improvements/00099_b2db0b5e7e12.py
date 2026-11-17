"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
N = 38

# EVOLVE-BLOCK-START
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import pdist


def _energy_grad(x):
    X = x.reshape(-1, 3)
    diff = X[:, None, :] - X[None, :, :]
    r2 = np.sum(diff * diff, axis=-1)
    np.fill_diagonal(r2, 1.0)
    inv2 = 1.0 / r2
    inv6 = inv2 ** 3
    inv12 = inv6 * inv6
    e_mat = 4.0 * (inv12 - inv6)
    np.fill_diagonal(e_mat, 0.0)
    energy = 0.5 * np.sum(e_mat)
    coef = (-48.0 * inv12 + 24.0 * inv6) * inv2
    np.fill_diagonal(coef, 0.0)
    grad = np.sum(coef[:, :, None] * diff, axis=1)
    return energy, grad.ravel()


def _relax(X):
    res = minimize(_energy_grad, np.asarray(X, dtype=float).ravel(), jac=True,
                   method="L-BFGS-B", options={"maxiter": 5000, "gtol": 1e-10})
    return res.x.reshape(-1, 3), float(res.fun)


def _energy(X):
    d = pdist(X)
    return 4.0 * np.sum(d ** -12 - d ** -6)


def _valid(X):
    X = np.asarray(X, dtype=float)
    return bool(np.all(np.isfinite(X))) and pdist(X).min() >= 0.5


def _fcc_points(R=4):
    pts = []
    for i in range(-R, R + 1):
        for j in range(-R, R + 1):
            for k in range(-R, R + 1):
                if (i + j + k) % 2 == 0:
                    pts.append((i, j, k))
    return np.array(pts, dtype=float)


def _seed_shell():
    pts = _fcc_points()
    shell = np.max(np.abs(pts), axis=1) + 0.5 * np.sum(np.abs(pts), axis=1) / 3.0
    norms = np.sum(pts ** 2, axis=1)
    order = np.lexsort((pts[:, 2], pts[:, 1], pts[:, 0], norms, shell))
    X = pts[order[:N]] / np.sqrt(2.0) * 1.1
    return X - X.mean(axis=0)


def _seed_norm():
    pts = _fcc_points()
    norms = np.sum(pts ** 2, axis=1)
    order = np.lexsort((pts[:, 2], pts[:, 1], pts[:, 0], norms))
    X = pts[order[:N]] / np.sqrt(2.0) * 1.1
    return X - X.mean(axis=0)


def _perturb(X, rng):
    Y = X.copy()
    if rng.random() < 0.5:
        i = rng.integers(N)
        Y[i] += rng.uniform(-0.4, 0.4, size=3)
    else:
        c = Y.mean(axis=0)
        d = np.linalg.norm(Y - c, axis=1)
        i = int(np.argmax(d))
        v = rng.normal(size=3)
        v /= np.linalg.norm(v)
        Y[i] = c + v * d.max()
    return Y


def _search(X0, rng, hops):
    best_X, best_E = _relax(X0)
    if not _valid(best_X):
        best_X, best_E = np.asarray(X0, dtype=float), _energy(X0)
    X, E = best_X.copy(), best_E
    T = 0.8
    for _ in range(hops):
        Y = _perturb(X, rng)
        if pdist(Y).min() < 0.3:
            continue
        Y, EY = _relax(Y)
        if not _valid(Y):
            continue
        dE = EY - E
        if dE < 0 or rng.random() < np.exp(-dE / T):
            X, E = Y, EY
        if E < best_E:
            best_X, best_E = X.copy(), E
    return best_X, best_E


def construct():
    seeds = [_seed_shell(), _seed_norm()]
    best_X, best_E = None, np.inf
    results = []
    for s, X0 in enumerate(seeds):
        rng = np.random.default_rng(s)
        X, E = _search(X0, rng, 300)
        if _valid(X):
            results.append((E, X))
            if E < best_E:
                best_X, best_E = X, E
    # Extra basin-hopping restarts from the best structure found so far.
    if best_X is not None:
        for s in range(2, 4):
            rng = np.random.default_rng(s)
            X, E = _search(best_X, rng, 150)
            if _valid(X) and E < best_E:
                best_X, best_E = X, E
    if best_X is None:
        best_X = _seed_shell()
    # Final polish of the best structure with a tight tolerance.
    P, PE = _relax(best_X)
    if _valid(P) and PE < best_E:
        best_X, best_E = P, PE
    out = np.asarray(best_X, dtype=float)
    out = out - out.mean(axis=0)
    if not (np.all(np.isfinite(out)) and _valid(out)):
        out = _seed_shell()
    return out
# EVOLVE-BLOCK-END