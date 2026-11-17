"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
import numpy as np


def _cut_values(n, edges):
    # Precompute cut value of every computational basis state.
    idx = np.arange(2 ** n)
    bits = ((idx[:, None] >> np.arange(n)[None, :]) & 1).astype(np.int8)
    cut = np.zeros(2 ** n, dtype=float)
    for (u, v) in edges:
        cut += (bits[:, u] != bits[:, v])
    return cut


def _expected_cut(params, cut, n, p):
    # Exact statevector simulation of the fixed QAOA circuit.
    state = np.full(2 ** n, 1.0 / np.sqrt(2 ** n), dtype=complex)
    for layer in range(p):
        gamma, beta = params[2 * layer], params[2 * layer + 1]
        state = state * np.exp(-1j * gamma * cut)
        c, s = np.cos(beta), -1j * np.sin(beta)
        psi = state.reshape([2] * n)
        for q in range(n):
            psi = np.moveaxis(psi, q, 0)
            a0, a1 = psi[0].copy(), psi[1].copy()
            psi[0] = c * a0 + s * a1
            psi[1] = s * a0 + c * a1
            psi = np.moveaxis(psi, 0, q)
        state = psi.reshape(-1)
    probs = np.abs(state) ** 2
    return float(np.dot(probs, cut))


def angles(n, edges, p):
    edges = [tuple(e) for e in edges]
    if len(edges) == 0 or n > 14:
        return np.tile([0.35, 0.25], (p, 1))
    cut = _cut_values(n, edges)

    # Deterministic coarse p=1 grid for warm start.
    best1, best_val = None, -np.inf
    for g in np.linspace(0.05, np.pi, 24):
        for b in np.linspace(0.05, np.pi / 2, 16):
            val = _expected_cut([g, b], cut, n, 1)
            if val > best_val:
                best_val, best1 = val, (g, b)

    if p == 1:
        x = np.array(best1)
    else:
        # Candidate warm starts: linear ramp (gamma rises, beta falls) and
        # repeated p=1 solution; refine each and keep the best.
        g1, b1 = best1
        cands = []
        for scale in (0.5, 1.0, 1.5):
            ramp = []
            for layer in range(p):
                t = (layer + 0.5) / p
                ramp += [scale * g1 * (2 * t), b1 * (1.0 - 0.8 * t) + 0.1]
            cands.append(np.array(ramp))
        cands.append(np.tile(np.array(best1), p))

        best_x, best_f = None, np.inf
        for x0 in cands:
            z = _nelder_mead(lambda z: -_expected_cut(z, cut, n, p), x0,
                             step=0.2, iters=300)
            fz = -_expected_cut(z, cut, n, p)
            if fz < best_f:
                best_f, best_x = fz, z
        x = best_x

    out = np.asarray(x, dtype=float).reshape(p, 2)
    if not np.all(np.isfinite(out)):
        return np.tile([0.35, 0.25], (p, 1))
    return out


def _nelder_mead(f, x0, step=0.3, iters=200):
    # Small deterministic Nelder-Mead.
    d = len(x0)
    simplex = [np.array(x0, dtype=float)]
    for i in range(d):
        y = np.array(x0, dtype=float)
        y[i] += step
        simplex.append(y)
    vals = [f(s) for s in simplex]
    for _ in range(iters):
        order = np.argsort(vals)
        simplex = [simplex[i] for i in order]
        vals = [vals[i] for i in order]
        centroid = np.mean(simplex[:-1], axis=0)
        xr = centroid + (centroid - simplex[-1])
        fr = f(xr)
        if fr < vals[0]:
            xe = centroid + 2 * (centroid - simplex[-1])
            fe = f(xe)
            if fe < fr:
                simplex[-1], vals[-1] = xe, fe
            else:
                simplex[-1], vals[-1] = xr, fr
        elif fr < vals[-2]:
            simplex[-1], vals[-1] = xr, fr
        else:
            xc = centroid + 0.5 * (simplex[-1] - centroid)
            fc = f(xc)
            if fc < vals[-1]:
                simplex[-1], vals[-1] = xc, fc
            else:
                for i in range(1, d + 1):
                    simplex[i] = simplex[0] + 0.5 * (simplex[i] - simplex[0])
                    vals[i] = f(simplex[i])
        if np.max(np.abs(np.array(vals) - vals[0])) < 1e-9:
            break
    return simplex[int(np.argmin(vals))]
# EVOLVE-BLOCK-END
