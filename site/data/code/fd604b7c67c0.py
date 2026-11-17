"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
import math
from itertools import combinations, product

# EVOLVE-BLOCK-START
def _find_block_cap():
    pts = list(product(range(3), repeat=3))
    # deterministic backtracking for a maximal cap in F_3^3 (size 9)
    best = []

    def is_cap_add(S, p):
        for i in range(len(S)):
            for j in range(i + 1, len(S)):
                a, b = S[i], S[j]
                c = tuple((-(a[k] + b[k])) % 3 for k in range(3))
                if c == p:
                    return False
        return True

    def bt(start, S):
        nonlocal best
        if len(S) > len(best):
            best = list(S)
        if len(best) >= 9:
            return True
        for idx in range(start, len(pts)):
            p = pts[idx]
            if is_cap_add(S, p):
                S.append(p)
                if bt(idx + 1, S):
                    return True
                S.pop()
        return False

    bt(0, [])
    return frozenset(best)


K = _find_block_cap()
B = 3


def priority(vector, n):
    try:
        g = 0
        for b in range(0, n - B + 1, B):
            if tuple(vector[b:b + B]) in K:
                g += 1
        L = sum(x * (3 ** (n - 1 - i)) for i, x in enumerate(vector)) / (3.0 ** n)
        p = float(g) + 1e-3 * L
        return p if math.isfinite(p) else 0.0
    except Exception:
        return 0.0
# EVOLVE-BLOCK-END