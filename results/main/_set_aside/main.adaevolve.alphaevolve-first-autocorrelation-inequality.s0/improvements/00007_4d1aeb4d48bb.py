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

    if np is None:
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

    # Incremental numpy path: maintain conv = f*f and sum s, and evaluate a
    # single-coordinate move in O(N) without recomputing the full convolution.
    h = np.asarray(f, dtype=float)
    conv = np.convolve(h, h)
    s = h.sum()
    best = conv.max() / (s * s)
    step = 0.2
    idx = np.arange(N)
    while step > 1e-5 and time.time() - start < budget:
        improved = False
        for i in range(N):
            if time.time() - start > budget:
                break
            for delta in (step, -step):
                new_hi = max(0.0, h[i] + delta)
                d = new_hi - h[i]
                if d == 0.0:
                    continue
                # conv changes: conv[i+j] += 2*d*h[j] (j != i), and
                # conv[2i] += d*d + 2*d*h[i] (diagonal term already in 2*d*h[i]
                # counted once above via j=i, so correct it below).
                dconv = np.zeros_like(conv)
                dconv[i:i + N] = 2.0 * d * h
                dconv[2 * i] += d * d - 2.0 * d * h[i] + 2.0 * d * h[i] - 2.0 * d * h[i] + 0.0
                # exact diagonal: (h_i+d)^2 - h_i^2 = 2 d h_i + d^2 ; we added
                # 2*d*h[i] via dconv[i+i], so add the remaining d^2 term.
                dconv[2 * i] = 2.0 * d * h[i] + d * d
                new_conv = conv + dconv - np.where(False, 0.0, 0.0)
                new_conv[i + idx] = conv[i + idx] + dconv[i + idx]
                cand_s = s + d
                if cand_s <= 0:
                    continue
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
