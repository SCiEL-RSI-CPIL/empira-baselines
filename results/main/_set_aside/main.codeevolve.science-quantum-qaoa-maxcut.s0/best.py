"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
import numpy as np


def _cut_values(n, edges):
    # Cut value for every bitstring (vectorized).
    idx = np.arange(2 ** n)
    bits = ((idx[:, None] >> np.arange(n)[None, :]) & 1).astype(np.int8)
    cut = np.zeros(2 ** n, dtype=float)
    for (u, v) in edges:
        cut += (bits[:, u] != bits[:, v])
    return cut


def _expectation(n, cut, params):
    # Exact statevector simulation of the fixed QAOA circuit.
    dim = 2 ** n
    psi = np.full(dim, 1.0 / np.sqrt(dim), dtype=complex)
    for gamma, beta in params:
        psi = psi * np.exp(-1j * gamma * cut)
        # Mixer exp(-i beta sum X): apply single-qubit rotation on each qubit.
        c, s = np.cos(beta), -1j * np.sin(beta)
        for q in range(n):
            psi = psi.reshape(-1, 2, 2 ** q)
            a0 = psi[:, 0, :].copy()
            a1 = psi[:, 1, :].copy()
            psi[:, 0, :] = c * a0 + s * a1
            psi[:, 1, :] = s * a0 + c * a1
            psi = psi.reshape(dim)
    return float(np.real(np.vdot(psi, cut * psi)))


def angles(n, edges, p):
    edges = [(int(u), int(v)) for (u, v) in edges]
    if n > 12 or len(edges) == 0 or p < 1:
        return np.tile([0.35, 0.25], (p, 1))
    cut = _cut_values(n, edges)

    # Coarse grid over one layer's (gamma, beta) using the fundamental domain
    # gamma in [0, pi), beta in [0, pi/2) (periodicity/symmetry of the landscape).
    gammas = np.linspace(0, np.pi, 24, endpoint=False)
    betas = np.linspace(0, np.pi / 2, 16, endpoint=False)

    best = None
    best_val = -np.inf
    # Layer-wise grid: evaluate p=1 first to seed p>1 via interpolation.
    for g in gammas:
        for b in betas:
            val = _expectation(n, cut, [(g, b)])
            if val > best_val:
                best_val, best = val, (g, b)

    # Local refinement at p=1.
    g0, b0 = best
    step_g, step_b = gammas[1] - gammas[0], betas[1] - betas[0]
    for _ in range(30):
        improved = False
        for dg, db in [(step_g, 0), (-step_g, 0), (0, step_b), (0, -step_b),
                       (step_g, step_b), (-step_g, -step_b),
                       (step_g, -step_b), (-step_g, step_b)]:
            val = _expectation(n, cut, [(g0 + dg, b0 + db)])
            if val > best_val + 1e-12:
                best_val, g0, b0 = val, g0 + dg, b0 + db
                improved = True
        if not improved:
            step_g *= 0.5
            step_b *= 0.5
            if step_g < 1e-4:
                break

    if p == 1:
        return np.array([[g0, b0]])

    # INTERP-style initialization for layer 2 then local refinement of all layers.
    params = np.tile([g0, b0], (p, 1)).astype(float)
    x = np.linspace(0, 1, p)
    gs = np.array([g0]) if p == 1 else None
    # Simple linear ramp (INTERP-like): gamma increasing, beta decreasing.
    params[:, 0] = g0 * (x * 0.5 + 0.5)
    params[:, 1] = b0 * (1.0 - 0.5 * x)

    def _refine(start):
        # Gradient ascent with central finite-difference gradients and
        # backtracking line search on the full (p, 2) parameter array.
        cur = start.astype(float).copy()
        cur_val = _expectation(n, cut, cur)
        eps = 1e-4
        lr = 0.3
        for _ in range(120):
            grad = np.zeros_like(cur)
            for i in range(p):
                for j in range(2):
                    plus = cur.copy()
                    minus = cur.copy()
                    plus[i, j] += eps
                    minus[i, j] -= eps
                    grad[i, j] = (_expectation(n, cut, plus)
                                  - _expectation(n, cut, minus)) / (2 * eps)
            gnorm = np.linalg.norm(grad)
            if gnorm < 1e-8:
                break
            accepted = False
            t = lr
            for _ in range(20):
                trial = cur + t * grad / gnorm
                val = _expectation(n, cut, trial)
                if val > cur_val + 1e-12:
                    cur, cur_val, accepted = trial, val, True
                    break
                t *= 0.5
            if not accepted:
                break
        return cur, cur_val

    # Starts: linear ramp (INTERP-like), constant p=1 optimum, and a
    # reversed-ramp variant; keep whichever refines to the best expectation.
    starts = [params]
    starts.append(np.tile([g0, b0], (p, 1)).astype(float))
    for scale in (0.75, 1.25):
        ramp = np.zeros((p, 2))
        ramp[:, 0] = g0 * scale * np.linspace(0.5, 1.0, p)
        ramp[:, 1] = b0 * np.linspace(1.0, 0.5, p)
        starts.append(ramp)
    ramp2 = np.zeros((p, 2))
    ramp2[:, 0] = g0 * np.linspace(0.5, 1.0, p)
    ramp2[:, 1] = b0 * np.linspace(1.0, 0.5, p)
    starts.append(ramp2)

    best_params, best_val = None, -np.inf
    for s in starts:
        cand, val = _refine(s)
        if val > best_val:
            best_params, best_val = cand, val
    return best_params
# EVOLVE-BLOCK-END
