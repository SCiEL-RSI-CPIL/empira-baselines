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
    import math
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

    f = []
    for i in range(N):
        t = (2.0 * (i + 0.5) / N) - 1.0
        f.append(math.sqrt(max(0.0, 1.0 - t * t)) + 1e-6)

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

    # Sequential linear programming (trust region) for the minimax problem:
    # min_h max_k (h*h)_k subject to sum(h)=1, h>=0. At each iterate h we
    # linearize g_k(h+d) ~ g_k(h) + 2*(h*d)_k, minimize the epigraph variable t
    # over d with |d_i|<=r, sum(d)=0, h+d>=0 via scipy's HiGHS LP solver, and
    # accept the step only if the true max-autoconvolution decreases (else
    # shrink the trust region). The first-phase multiplicative-weights
    # iterate serves as a warm start when scipy is available.
    def true_score(v):
        s = v.sum()
        return float(np.convolve(v, v).max()) / (s * s)

    h = np.asarray(f, dtype=float)
    h = h / h.sum()

    try:
        from scipy.optimize import linprog
        from scipy.sparse import lil_matrix
        have_scipy = True
    except ImportError:
        have_scipy = False

    # Coarse-to-fine stage: optimize an even-symmetric profile with M free
    # bins (mirrored to N), then cubic-interpolate to N bins and re-evaluate.
    try:
        from scipy.interpolate import interp1d
        have_interp = True
    except ImportError:
        have_interp = False

    if have_scipy and have_interp:
        M = 75
        half = N // 2
        xc = (np.arange(M) + 0.5) / M  # coarse centers on [0,1]
        xf = (np.arange(N) + 0.5) / N
        def expand(p):
            # symmetric profile on [0,1] mirrored about the center
            pe = np.abs(p)
            cf = interp1d(xc, pe, kind="linear", fill_value="extrapolate")
            v = cf(xf)
            v = np.maximum(v, 0.0)
            return v / max(v.sum(), 1e-300)
        p = np.sqrt(np.maximum(1e-9, 1.0 - (2 * xc - 1) ** 2))
        bestp = p.copy()
        bests = true_score(expand(p))
        pstep = 0.1
        while pstep > 1e-4 and time.time() - start < budget * 0.4:
            improved = False
            for j in range(M):
                for dlt in (pstep, -pstep):
                    q = bestp.copy()
                    q[j] = max(0.0, q[j] + dlt)
                    sc = true_score(expand(q))
                    if sc < bests:
                        bests, bestp = sc, q
                        improved = True
                        break
            if not improved:
                pstep *= 0.5
        cand0 = expand(bestp)
        if true_score(cand0) < true_score(h):
            h = cand0

    if not have_scipy:
        # Fallback: exponentiated-gradient minimax solver.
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
            z = beta * (ratio - m) / max(m, 1e-12)
            w = np.exp(z)
            w /= w.sum()
            grad = 2.0 * np.correlate(w, h, mode="valid")
            grad = grad / (s * s) - 2.0 * (g * w).sum() / (s ** 3)
            step_size = eta / (1.0 + 0.01 * it)
            logh = np.log(np.maximum(h, 1e-300)) - step_size * (grad / max(np.abs(grad).max(), 1e-12))
            cand = np.exp(logh - logh.max())
            h = cand / cand.sum()
            beta = min(beta * 1.002, 5000.0)
            if it % 200 == 0:
                eta *= 0.9
        if true_score(best_h) < true_score(h):
            h = best_h
        return h.tolist()

    # Warm start with a short multiplicative-weights phase, then SLP.
    best_h = h.copy()
    best = true_score(h)
    eta, beta = 0.5, 50.0
    for it in range(1, 400):
        if time.time() - start > budget * 0.3:
            break
        g = np.convolve(h, h)
        ratio = g / (h.sum() ** 2)
        m = ratio.max()
        if m < best:
            best, best_h = m, h.copy()
        w = np.exp(beta * (ratio - m) / max(m, 1e-12))
        w /= w.sum()
        grad = 2.0 * np.correlate(w, h, mode="valid")
        grad = grad / (h.sum() ** 2) - 2.0 * (g * w).sum() / (h.sum() ** 3)
        logh = np.log(np.maximum(h, 1e-300)) - (eta / (1.0 + 0.01 * it)) * (
            grad / max(np.abs(grad).max(), 1e-12))
        cand = np.exp(logh - logh.max())
        h = cand / cand.sum()
        beta = min(beta * 1.01, 5000.0)
    h = best_h.copy()

    # SLP: variables x = [d (N), t]; minimize t.
    # Constraint for each conv index k (0..2N-2):
    #   g_k + sum_i 2*h[k-i]*d_i - t <= 0
    # Build the coefficient matrix A_ub with A[k,i] = 2*h[k-i] (Toeplitz).
    r = 0.05
    nk = 2 * N - 1
    ii = np.arange(N)
    kk = np.arange(nk)
    while time.time() - start < budget and r > 1e-7:
        g = np.convolve(h, h)
        cur = true_score(h)
        # Dense Toeplitz block A[k,i] = 2*h[k-i] when 0<=k-i<N.
        idx = kk[:, None] - ii[None, :]
        valid = (idx >= 0) & (idx < N)
        A = np.zeros((nk, N))
        A[valid] = 2.0 * h[idx[valid]]
        A_ub = np.hstack([A, -np.ones((nk, 1))])
        b_ub = -g
        # Mass constraint sum(d)=0 keeps sum(h)=1 at the linearized level.
        A_eq = np.hstack([np.ones((1, N)), np.zeros((1, 1))])
        b_eq = np.zeros(1)
        # Bounds: d_i in [max(-r,-h_i), r], t free (>=0 since g>=0).
        lo = np.maximum(-r, -h)
        bounds = [(lo[i], r) for i in range(N)] + [(0.0, None)]
        c_obj = np.zeros(N + 1)
        c_obj[-1] = 1.0
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                      bounds=bounds, method="highs")
        if not res.success:
            r *= 0.5
            continue
        d = res.x[:N]
        cand = np.maximum(h + d, 0.0)
        cand = cand / cand.sum()
        new = true_score(cand)
        if new < cur - 1e-14:
            h = cand
            r = min(r * 1.5, 0.2)
        else:
            r *= 0.5
    return h.tolist()
# EVOLVE-BLOCK-END
