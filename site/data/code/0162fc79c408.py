"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
import numpy as np


def _expected_cut(n, edges, gammas, betas):
    # Exact statevector simulation of QAOA for unweighted MaxCut.
    dim = 1 << n
    idx = np.arange(dim)
    cut = np.zeros(dim)
    for (u, v) in edges:
        cut += ((idx >> u) & 1) ^ ((idx >> v) & 1)
    psi = np.full(dim, 1.0 / np.sqrt(dim), dtype=complex)
    for g, b in zip(gammas, betas):
        psi = psi * np.exp(-1j * g * cut)
        # mixer exp(-i b sum X): apply single-qubit rotation on each qubit
        c, s = np.cos(b), -1j * np.sin(b)
        for q in range(n):
            psi = psi.reshape(-1, 2, 1 << q)
            a0 = psi[:, 0, :].copy()
            a1 = psi[:, 1, :].copy()
            psi[:, 0, :] = c * a0 + s * a1
            psi[:, 1, :] = s * a0 + c * a1
            psi = psi.reshape(dim)
    return float(np.real(np.sum(np.abs(psi) ** 2 * cut)))


def angles(n, edges, p):
    m = len(edges)
    deg = 2.0 * m / max(n, 1)
    density = m / max(n * (n - 1) / 2.0, 1.0)
    # Graph-dependent analytic scale for p=1 MaxCut heuristics.
    g0 = 0.5 / np.sqrt(max(deg, 1.0))
    b0 = np.pi / 8.0 * (1.0 - 0.3 * density)
    # Linear-ramp warm start: gamma increasing, beta decreasing across layers.
    ts = (np.arange(p) + 0.5) / p
    gam = g0 * (0.5 + ts)
    bet = b0 * (1.5 - ts)
    best = np.stack([gam, bet], axis=1)
    if m == 0 or n > 12:
        return best
    best_val = _expected_cut(n, edges, gam, bet)
    # Coarse grid + local refinement over the layered schedule.
    scales = np.linspace(0.6, 1.6, 5)
    for sg in scales:
        for sb in scales:
            g = gam * sg
            b = bet * sb
            val = _expected_cut(n, edges, g, b)
            if val > best_val:
                best_val = val
                best = np.stack([g, b], axis=1)
    step = 0.15
    for _ in range(12):
        improved = False
        for i in range(p):
            for k in (0, 1):
                for d in (step, -step):
                    cand = best.copy()
                    cand[i, k] += d
                    val = _expected_cut(n, edges, cand[:, 0], cand[:, 1])
                    if val > best_val + 1e-12:
                        best_val = val
                        best = cand
                        improved = True
        if not improved:
            step *= 0.5
    return best
# EVOLVE-BLOCK-END
