"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
N = 600

# EVOLVE-BLOCK-START
def construct():
    """Start from the uniform step profile and perform a time-bounded
    coordinate-descent refinement: repeatedly perturb single step heights
    and accept a change only if it lowers the normalized maximum of the
    discrete autoconvolution (max_k (f*f)_k / (sum f)^2 * scale). Since only
    improving moves are accepted, the result is never worse than uniform."""
    import time
    start = time.time()
    budget = 60.0  # seconds, well below the 150s limit

    f = [1.0] * N

    def score(h):
        s = sum(h)
        if s <= 0:
            return float('inf')
        m = 0.0
        n = len(h)
        for k in range(2 * n - 1):
            acc = 0.0
            lo = max(0, k - n + 1)
            hi = min(k, n - 1)
            for i in range(lo, hi + 1):
                acc += h[i] * h[k - i]
            if acc > m:
                m = acc
        return m / (s * s)

    best = score(f)
    step = 0.2
    while step > 1e-3 and time.time() - start < budget:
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
