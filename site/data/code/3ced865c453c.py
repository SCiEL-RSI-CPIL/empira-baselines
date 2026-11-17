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
    # dE/dr_ij * (r_ij vector)/r : f_ij = (-48 inv12 + 24 inv6) * inv2 * diff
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


def _seed():
    # fcc lattice points closest to origin -> truncated-octahedron-like cluster
    pts = []
    R = 4
    for i in range(-R, R + 1):
        for j in range(-R, R + 1):
            for k in range(-R, R + 1):
                if (i + j + k) % 2 == 0:
                    pts.append((i, j, k))
    pts = np.array(pts, dtype=float) / np.sqrt(2.0)
    norms = np.sum(pts ** 2, axis=1)
    order = np.lexsort((pts[:, 2], pts[:, 1], pts[:, 0], norms))
    X = pts[order[:N]] * 1.1
    return X - X.mean(axis=0)


def _valid(X):
    return pdist(X).min() >= 0.5


def construct():
    rng_base = np.random.default_rng(0)
    best_X = _seed()
    best_X, best_E = _relax(best_X)
    if not _valid(best_X):
        best_X = _seed()
        best_E = _energy(best_X)

    for s in range(20):
        rng = np.random.default_rng(s)
        X, E = _relax(_seed())
        if not _valid(X):
            continue
        T = 0.8
        for _ in range(100):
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
            # repair: push atoms apart if too close
            for _rep in range(20):
                dm = pdist(Y)
                if dm.min() >= 0.5:
                    break
                c = Y.mean(axis=0)
                D = np.linalg.norm(Y[:, None] - Y[None], axis=-1)
                np.fill_diagonal(D, np.inf)
                a, b = np.unravel_index(np.argmin(D), D.shape)
                Y[a] += (Y[a] - c) * 0.05 + 1e-3
            if not _valid(Y):
                continue
            Y, EY = _relax(Y)
            if not _valid(Y):
                continue
            dE = EY - E
            if dE < 0 or rng.random() < np.exp(-dE / T):
                X, E = Y, EY
            if E < best_E and _valid(X):
                best_X, best_E = X.copy(), E

    out = np.asarray(best_X, dtype=float)
    if not (np.all(np.isfinite(out)) and _valid(out)):
        out = _seed()
    return out
# EVOLVE-BLOCK-END