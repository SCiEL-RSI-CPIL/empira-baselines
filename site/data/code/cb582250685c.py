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

    # Sequential LP (SLP) with trust region: linearize the autoconvolution
    # max around the current iterate and solve an exact minimax LP with
    # scipy's HiGHS solver; accept only steps that truly reduce the score.
    h = np.asarray(f, dtype=float)
    h = h / h.sum()
    try:
        from scipy.optimize import linprog
        from scipy.sparse import lil_matrix
    except ImportError:
        linprog = None

    def true_score(v):
        s = v.sum()
        return float(np.convolve(v, v).max()) / (s * s)

    best = true_score(h)
    r = 0.05
    M = 2 * N - 1
    if linprog is not None:
        # Index map: conv entry k gets 2*h[k-i]*d[i] for valid i.
        idx_i = np.arange(N)
        while r > 1e-7 and time.time() - start < budget:
            conv = np.convolve(h, h)
            # Build A (M x N) with A[k, i] = 2*h[k-i]
            A = np.zeros((M, N))
            for i in range(N):
                A[i:i + N, i] = 2.0 * h
            # Variables x = [d (N), t]; minimize t
            # constraints: conv_k + A_k d <= t  ->  A_k d - t <= -conv_k
            A_ub = np.hstack([A, -np.ones((M, 1))])
            b_ub = -conv
            # sum(d) = 0 keeps mass fixed
            A_eq = np.hstack([np.ones((1, N)), np.zeros((1, 1))])
            b_eq = np.zeros(1)
            c_obj = np.zeros(N + 1)
            c_obj[-1] = 1.0
            bounds = [(max(-r, -h[i]), r) for i in range(N)] + [(None, None)]
            res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                          bounds=bounds, method="highs")
            if res.status != 0:
                r *= 0.5
                continue
            cand = np.maximum(h + res.x[:N], 0.0)
            cand = cand / cand.sum()
            c = true_score(cand)
            if c < best - 1e-15:
                h = cand
                best = c
                r = min(r * 1.5, 0.2)
            else:
                r *= 0.5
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
