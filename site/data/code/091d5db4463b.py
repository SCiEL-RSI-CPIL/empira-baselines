"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
N = 600

# EVOLVE-BLOCK-START
def construct():
    """Start from the semicircle profile (heights sqrt(1 - t^2) at interval
    centers), then run a time-bounded exponentiated-gradient (multiplicative
    weights) descent on a log-sum-exp surrogate of max_k (f*f)_k / (sum f)^2,
    with sharpening temperature. The best iterate under the true normalized
    max is tracked and returned, so the result is never worse than the start."""
    import time
    import math
    start = time.time()
    budget = 100.0  # seconds, under the 150s limit

    try:
        import numpy as np
    except ImportError:
        np = None

    f = []
    for i in range(N):
        t = (2.0 * (i + 0.5) / N) - 1.0
        f.append(math.sqrt(max(0.0, 1.0 - t * t)) + 1e-6)

    if np is None:
        return f

    def true_score(v):
        s = v.sum()
        return float(np.convolve(v, v).max()) / (s * s)

    h = np.asarray(f, dtype=float)
    h = h / h.sum()
    best_h = h.copy()
    best = true_score(h)
    eta, beta = 0.5, 50.0
    it = 0
    while time.time() - start < budget:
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
        logh = np.log(np.maximum(h, 1e-300)) - (eta / (1.0 + 0.01 * it)) * (grad / gnorm)
        cand = np.exp(logh - logh.max())
        h = cand / cand.sum()
        beta = min(beta * 1.005, 5000.0)
    return best_h.tolist()
# EVOLVE-BLOCK-END
