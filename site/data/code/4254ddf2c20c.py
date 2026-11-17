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

    # Incremental path: a single-height change d at index i alters the
    # autoconvolution by 2*d*h[j] at index i+j (j != i) and by 2*d*h[i]+d^2
    # at index 2i, so each candidate costs O(N) vectorized work.
    # Restrict moves to coordinates whose perturbation can touch the current
    # argmax set of the autoconvolution (indices i with some peak k near i+j).
    h = np.asarray(f, dtype=float)
    conv = np.convolve(h, h)
    s = h.sum()
    best = conv.max() / (s * s)
    step = 0.1
    while step > 1e-6 and time.time() - start < budget:
        improved = False
        top = np.argsort(conv)[-40:]
        cand_idx = set()
        for k in top:
            lo = max(0, k - N + 1)
            hi = min(N - 1, k)
            for i in range(lo, hi + 1):
                cand_idx.add(i)
        order = sorted(cand_idx, key=lambda i: -h[i])
        for i in order:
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
