"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
N = 600

# EVOLVE-BLOCK-START
def construct():
    """Start from the semicircle profile (heights sqrt(1-t^2) at interval
    centers). Phase 1 (about 80 s): exponentiated-gradient / multiplicative
    weights descent on a sharpening log-sum-exp surrogate of
    max_k (f*f)_k / (sum f)^2, tracking the best iterate under the true
    normalized max. Phase 2 (remaining budget): incremental single-coordinate
    polish from the best iterate, accepting only strict improvements.
    Monotone overall, so never worse than the semicircle start."""
    import time
    import math
    start = time.time()
    budget_eg = 80.0
    budget_total = 120.0

    try:
        import numpy as np
    except ImportError:
        np = None

    f = []
    for i in range(N):
        t = (2.0 * (i + 0.5) / N) - 1.0
        f.append(math.sqrt(max(0.0, 1.0 - t * t)) + 1e-6)

    if np is None:
        def score_py(h):
            s = sum(h)
            if s <= 0:
                return float('inf')
            n = len(h)
            m = 0.0
            for k in range(2 * n - 1):
                acc = 0.0
                lo = max(0, k - n + 1)
                hi = min(k, n - 1)
                for i in range(lo, hi + 1):
                    acc += h[i] * h[k - i]
                if acc > m:
                    m = acc
            return m / (s * s)
        best = score_py(f)
        step = 0.2
        while step > 1e-4 and time.time() - start < budget_total:
            improved = False
            for i in range(N):
                if time.time() - start > budget_total:
                    break
                for delta in (step, -step):
                    cand = f[:]
                    cand[i] = max(0.0, cand[i] + delta)
                    c = score_py(cand)
                    if c < best:
                        best = c
                        f = cand
                        improved = True
                        break
            if not improved:
                step *= 0.5
        return f

    def true_score(v):
        s = v.sum()
        return float(np.convolve(v, v).max()) / (s * s)

    # Phase 1: exponentiated-gradient on log-sum-exp surrogate.
    h = np.asarray(f, dtype=float)
    h = h / h.sum()
    best_h = h.copy()
    best = true_score(h)
    eta, beta = 0.5, 50.0
    it = 0
    while time.time() - start < budget_eg:
        it += 1
        g = np.convolve(h, h)
        s = h.sum()
        ratio = g / (s * s)
        m = ratio.max()
        if m < best:
            best, best_h = m, h.copy()
        w = np.exp(beta * (ratio - m) / max(m, 1e-12))
        w /= w.sum()
        grad = 2.0 * np.correlate(w, h, mode="valid") / (s * s)
        grad -= 2.0 * (g * w).sum() / (s ** 3)
        gnorm = max(np.abs(grad).max(), 1e-12)
        logh = np.log(np.maximum(best_h if False else h, 1e-300)) - (eta / (1.0 + 0.01 * it)) * (grad / gnorm)
        cand = np.exp(logh - logh.max())
        h = cand / cand.sum()
        beta = min(beta * 1.005, 5000.0)

    # Phase 2: incremental coordinate polish from the best iterate.
    h = best_h.copy()
    conv = np.convolve(h, h)
    s = h.sum()
    best = conv.max() / (s * s)
    step = 1e-3
    while step > 1e-7 and time.time() - start < budget_total:
        improved = False
        for i in range(N):
            if time.time() - start > budget_total:
                break
            for delta in (step, -step):
                new_hi = max(0.0, h[i] + delta)
                d = new_hi - h[i]
                if d == 0.0:
                    continue
                cand_s = s + d
                if cand_s <= 0:
                    continue
                new_conv = conv.copy()
                new_conv[i:i + N] += 2.0 * d * h
                new_conv[2 * i] += d * d
                c = new_conv.max() / (cand_s * cand_s)
                if c < best:
                    best = c
                    h[i] = new_hi
                    conv = new_conv
                    s = cand_s
                    improved = True
                    break
        if not improved:
            step *= 0.5
    return h.tolist()
# EVOLVE-BLOCK-END
