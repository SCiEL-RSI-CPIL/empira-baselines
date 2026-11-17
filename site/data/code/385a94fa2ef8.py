"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
N = 600

# EVOLVE-BLOCK-START
def construct():
    """Start from the semicircle-profile step function (heights sqrt(1-t^2)
    at interval centers, a better start than uniform), then run a
    time-bounded coordinate descent using numpy's C-speed autoconvolution:
    perturb single heights up/down by a shrinking step and accept only moves
    that lower max_k (f*f)_k / (sum f)^2. Monotone, so never worse than the
    starting profile."""
    import time
    import math
    start = time.time()
    budget = 100.0  # seconds, under the 150s limit

    try:
        import numpy as np
    except ImportError:
        np = None

    def score(h):
        if np is not None:
            arr = np.asarray(h, dtype=float)
            s = arr.sum()
            if s <= 0:
                return float('inf')
            return float(np.convolve(arr, arr).max()) / (s * s)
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

    f = []
    for i in range(N):
        t = (2.0 * (i + 0.5) / N) - 1.0
        f.append(math.sqrt(max(0.0, 1.0 - t * t)))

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
