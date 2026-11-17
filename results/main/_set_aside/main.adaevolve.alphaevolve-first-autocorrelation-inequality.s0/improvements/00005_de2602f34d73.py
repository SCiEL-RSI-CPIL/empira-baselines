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

    f = [1.0] * N
    best = score(f)
    step = 0.2
    while step > 1e-4 and time.time() - start < budget:
        improved = False
        for i in range(N):
            if time.time() - start > budget:
                break
            for delta in (step, -step):
                cand = f[:]
                cand[i] = max(0.0, cand[i] + delta)
                c = score(cand)
                if c < best:
                    best = c
                    f = cand
                    improved = True
                    break
        if not improved:
            step *= 0.5
    return f
# EVOLVE-BLOCK-END
