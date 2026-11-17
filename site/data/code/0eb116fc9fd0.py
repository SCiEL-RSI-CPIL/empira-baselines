"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
N = 600

# EVOLVE-BLOCK-START
def construct():
    """Start from the uniform step profile and run a time-bounded coordinate
    descent: perturb single step heights up/down by a shrinking step and keep
    only moves that strictly lower the normalized max of the discrete
    autoconvolution (max_k (f*f)_k / (sum f)^2 * scale). Monotone descent from
    uniform, so the result is never worse than the uniform baseline."""
    import time
    start = time.time()
    budget = 100.0  # seconds, under the 150s limit

    try:
        import numpy as np
    except ImportError:
        np = None

    def score_np(h):
        arr = np.asarray(h, dtype=float)
        s = arr.sum()
        if s <= 0:
            return float('inf')
        return float(np.convolve(arr, arr).max()) / (s * s)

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

    score = score_np if np is not None else score_py

    import math
    f = []
    for i in range(N):
        t = (2.0 * (i + 0.5) / N) - 1.0
        f.append(math.sqrt(max(0.0, 1.0 - t * t)))

    if np is None:
        best = score_py(f)
        step = 0.2
        while step > 1e-4 and time.time() - start < budget:
            improved = False
            for i in range(N):
                if time.time() - start > budget:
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

    # Multiplicative-weights / exponentiated-gradient minimax solver:
    # minimize a log-sum-exp surrogate of max_k (h*h)_k / (sum h)^2 with
    # decreasing temperature. The gradient w.r.t. h is 2*correlate(w, h)
    # where w are softmax weights over autoconvolution indices. An
    # exponentiated-gradient step on h keeps it nonnegative; mass is
    # renormalized each step and the best iterate is retained.
    h = np.asarray(f, dtype=float)
    h = h / h.sum()

    def true_score(v):
        s = v.sum()
        return float(np.convolve(v, v).max()) / (s * s)

    best_h = h.copy()
    best = true_score(h)
    eta = 0.5
    beta = 50.0
    it = 0
    while time.time() - start < budget:
        it += 1
        g = np.convolve(h, h)
        s = h.sum()
        ratio = g / (s * s)
        m = ratio.max()
        if m < best - 1e-15:
            best = m
            best_h = h.copy()
        # softmax weights over conv indices (focus on active peaks)
        z = beta * (ratio - m) / max(m, 1e-12)
        w = np.exp(z)
        w /= w.sum()
        # gradient of sum_k w_k ratio_k w.r.t. h_i: 2*sum_k w_k h_{k-i}/S^2
        # minus terms from normalization; use correlate on the valid window
        grad = 2.0 * np.correlate(w, h, mode="valid")
        grad = grad / (s * s) - 2.0 * (g * w).sum() / (s ** 3)
        step_size = eta / (1.0 + 0.01 * it)
        logh = np.log(np.maximum(h, 1e-300)) - step_size * (grad / max(np.abs(grad).max(), 1e-12))
        cand = np.exp(logh - logh.max())
        cand = cand / cand.sum()
        h = cand
        beta = min(beta * 1.002, 5000.0)
        if it % 200 == 0:
            eta *= 0.9
    best_h = best_h / best_h.sum()
    if true_score(best_h) < true_score(h):
        h = best_h
    return h.tolist()

    # Fallback: incremental coordinate descent if scipy is unavailable.
    conv = np.convolve(h, h)
    s = h.sum()
    best = conv.max() / (s * s)
    step = 0.1
    while step > 1e-6 and time.time() - start < budget:
        improved = False
        for i in range(N):
            if time.time() - start > budget:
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
