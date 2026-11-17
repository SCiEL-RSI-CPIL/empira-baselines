"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
N = 38

# EVOLVE-BLOCK-START
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import pdist


def _lj_energy_grad(x):
    X = x.reshape(-1, 3)
    diff = X[:, None, :] - X[None, :, :]
    r2 = np.sum(diff ** 2, axis=-1)
    np.fill_diagonal(r2, 1.0)
    inv2 = 1.0 / r2
    inv6 = inv2 ** 3
    inv12 = inv6 ** 2
    E = 0.5 * 4.0 * np.sum(inv12 - inv6)
    # dE/dr_ij * (1/r) factor: 4*(-12 r^-14 + 6 r^-8)
    f = 4.0 * (-12.0 * inv12 + 6.0 * inv6) * inv2
    np.fill_diagonal(f, 0.0)
    G = np.sum(f[:, :, None] * diff, axis=1)
    return E, G.ravel()


def _relax(X):
    res = minimize(_lj_energy_grad, X.ravel(), jac=True, method="L-BFGS-B",
                   options={"maxiter": 5000, "gtol": 1e-8})
    return res.x.reshape(-1, 3)


def _energy(X):
    d = pdist(X)
    return float(4.0 * np.sum(d ** -12 - d ** -6))


def _fcc_seed():
    pts = []
    R = 4
    for i in range(-R, R + 1):
        for j in range(-R, R + 1):
            for k in range(-R, R + 1):
                if (i + j + k) % 2 == 0:
                    pts.append((i, j, k))
    pts = np.array(pts, dtype=float) / np.sqrt(2.0)
    order = sorted(range(len(pts)),
                   key=lambda t: (np.sum(pts[t] ** 2), tuple(pts[t])))
    X = pts[order[:N]] * 1.1
    return X - X.mean(axis=0)


def _repair(X):
    d = pdist(X)
    if d.min() >= 0.5:
        return X
    c = X.mean(axis=0)
    X = X.copy()
    for _ in range(100):
        D = np.linalg.norm(X[:, None] - X[None], axis=-1)
        np.fill_diagonal(D, np.inf)
        if D.min() >= 0.5:
            break
        i, j = np.unravel_index(np.argmin(D), D.shape)
        X = X * 1.02
    return X


def construct():
    rng = np.random.default_rng(0)
    seed = _relax(_fcc_seed())
    best = seed
    best_E = _energy(best)
    for s in range(8):
        rng = np.random.default_rng(s)
        cur = best.copy()
        cur_E = best_E
        T = 0.8
        for _ in range(150):
            trial = cur.copy()
            c = trial.mean(axis=0)
            if rng.random() < 0.5:
                i = rng.integers(N)
                trial[i] += rng.uniform(-0.4, 0.4, 3)
            else:
                # move the atom farthest from centroid to a random surface site
                i = int(np.argmax(np.linalg.norm(trial - c, axis=1)))
                R = np.max(np.linalg.norm(trial - c, axis=1))
                v = rng.normal(size=3)
                v /= np.linalg.norm(v)
                trial[i] = c + v * R
            trial = _repair(trial)
            trial = _relax(trial)
            E = _energy(trial)
            dE = E - cur_E
            if dE < 0 or rng.random() < np.exp(-dE / T):
                cur, cur_E = trial, E
                if E < best_E:
                    best, best_E = trial.copy(), E
    if not np.all(np.isfinite(best)) or pdist(best).min() < 0.5:
        best = seed
    return np.asarray(best, dtype=float)
# EVOLVE-BLOCK-END