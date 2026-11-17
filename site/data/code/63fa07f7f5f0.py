"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
import numpy as np


def _cut_values(n, edges):
    # Precompute the MaxCut value for every computational basis state.
    idx = np.arange(2 ** n, dtype=np.int64)
    cut = np.zeros(2 ** n, dtype=np.float64)
    for (u, v) in edges:
        bu = (idx >> u) & 1
        bv = (idx >> v) & 1
        cut += (bu != bv)
    return cut


def _apply_mixer(psi, n, beta):
    # exp(-i beta X) on each qubit, applied via reshape and 2x2 mixing.
    c = np.cos(beta)
    s = -1j * np.sin(beta)
    for q in range(n):
        psi = psi.reshape(2 ** (n - q - 1), 2, 2 ** q)
        a0 = psi[:, 0, :]
        a1 = psi[:, 1, :]
        psi = np.stack((c * a0 + s * a1, s * a0 + c * a1), axis=1)
        psi = psi.reshape(-1)
    return psi


def _expected_cut(params, n, cut, p):
    dim = 2 ** n
    psi = np.full(dim, 1.0 / np.sqrt(dim), dtype=np.complex128)
    for layer in range(p):
        gamma, beta = params[2 * layer], params[2 * layer + 1]
        psi = psi * np.exp(-1j * gamma * cut)
        psi = _apply_mixer(psi, n, beta)
    probs = np.abs(psi) ** 2
    return float(np.dot(probs, cut))


def _flat_to_rows(x, p):
    return np.array(x, dtype=float).reshape(p, 2)


def angles(n, edges, p):
    # Graph-adaptive parameter search: exact statevector expected-cut
    # maximization over (gamma, beta) with grid search + local refinement.
    if n <= 0 or len(edges) == 0:
        return np.tile([0.35, 0.25], (p, 1))
    cut = _cut_values(n, edges)

    best_x = None
    best_val = -np.inf
    gammas = np.linspace(0.0, np.pi, 16)
    betas = np.linspace(0.0, np.pi / 2, 12)

    if p == 1:
        for g in gammas:
            for b in betas:
                val = _expected_cut(np.array([g, b]), n, cut, 1)
                if val > best_val:
                    best_val, best_x = val, np.array([g, b])
    else:
        # Ramp-inspired seeds plus a small grid of uniform seeds.
        seeds = []
        for g0 in np.linspace(0.2, 0.6, 5):
            for b0 in np.linspace(0.2, 0.5, 4):
                x = []
                for layer in range(p):
                    t = (layer + 0.5) / p
                    x.extend([g0 * (0.5 + t), b0 * (1.0 - 0.5 * t)])
                seeds.append(np.array(x))
        for g0 in np.linspace(0.1, 1.0, 4):
            for b0 in np.linspace(0.1, 0.8, 4):
                seeds.append(np.array([g0, b0] * p, dtype=float))
        scored = []
        for x in seeds:
            val = _expected_cut(x, n, cut, p)
            scored.append((val, x.copy()))
            if val > best_val:
                best_val, best_x = val, x.copy()
        scored.sort(key=lambda t: -t[0])
        top = [s[1] for s in scored[:3]]

    def _refine(x0):
        x = x0.copy()
        val = _expected_cut(x, n, cut, p)
        step = 0.15
        for _ in range(200):
            improved = False
            for i in range(x.size):
                for d in (step, -step):
                    trial = x.copy()
                    trial[i] += d
                    v = _expected_cut(trial, n, cut, p)
                    if v > val + 1e-14:
                        val, x = v, trial
                        improved = True
            if not improved:
                step *= 0.5
                if step < 1e-6:
                    break
        return val, x

    starts = [best_x] if p == 1 else top
    final_val, final_x = -np.inf, None
    for x0 in starts:
        v, xr = _refine(x0)
        if v > final_val:
            final_val, final_x = v, xr

    # Random-perturbation restarts around the incumbent to escape
    # diagonal ridges that coordinate moves can miss.
    rng = np.random.default_rng(0)
    for _ in range(12):
        x0 = final_x + rng.normal(0.0, 0.12, size=final_x.shape)
        v, xr = _refine(x0)
        if v > final_val + 1e-12:
            final_val, final_x = v, xr
    return _flat_to_rows(final_x, p)
# EVOLVE-BLOCK-END
