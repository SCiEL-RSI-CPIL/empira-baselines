"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
import math
import itertools
from itertools import product

# EVOLVE-BLOCK-START
def _is_cap_add(points):
    # Verify no three distinct points sum to 0 mod 3 (cap set in F_3^k).
    pts = list(points)
    s = set(pts)
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            a, b = pts[i], pts[j]
            c = tuple((-(x + y)) % 3 for x, y in zip(a, b))
            if c in s and c != a and c != b:
                return False
    return True


def _find_block_cap(k, target, order=None):
    # Deterministic backtracking for a cap of size target in F_3^k.
    universe = list(product(range(3), repeat=k)) if order is None else list(order)
    chosen = []

    def ok(p):
        s = set(chosen)
        for i in range(len(chosen)):
            for j in range(i + 1, len(chosen)):
                c = tuple((-(x + y)) % 3 for x, y in zip(chosen[i], chosen[j]))
                if c == p:
                    return False
        for a in chosen:
            c = tuple((-(x + y)) % 3 for x, y in zip(a, p))
            if c in s and c != a:
                return False
        return True

    def rec(start):
        if len(chosen) == target:
            return True
        for idx in range(start, len(universe)):
            p = universe[idx]
            if ok(p):
                chosen.append(p)
                if rec(idx + 1):
                    return True
                chosen.pop()
        return False

    rec(0)
    return frozenset(chosen)


_FALLBACK_K3 = frozenset({(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1),
                          (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)})


def _select_k3():
    base = list(product(range(3), repeat=3))
    orders = [base, list(reversed(base))]
    for perm in itertools.permutations(range(3)):
        if perm == (0, 1, 2):
            continue
        orders.append([tuple(p[i] for i in perm) for p in base])
    cands = []
    seen = set()
    for od in orders:
        try:
            K = _find_block_cap(3, 9, order=od)
            if len(K) == 9 and _is_cap_add(K):
                key = tuple(sorted(K))
                if key not in seen:
                    seen.add(key)
                    cands.append(K)
        except Exception:
            pass
    if not cands:
        return _FALLBACK_K3
    cands.sort(key=lambda K: tuple(sorted(K)))
    return cands[0]


def _select_k4():
    base = list(product(range(3), repeat=4))
    orders = [base, list(reversed(base))]
    for perm in itertools.permutations(range(4)):
        if perm == (0, 1, 2, 3):
            continue
        orders.append([tuple(p[i] for i in perm) for p in base])
    for od in orders:
        try:
            K = _find_block_cap(4, 20, order=od)
            if len(K) == 20 and _is_cap_add(K):
                return K
        except Exception:
            pass
    return None


try:
    K4 = _select_k4()
    if K4 is None or len(K4) != 20 or not _is_cap_add(K4):
        K4 = None
except Exception:
    K4 = None

try:
    K3 = _select_k3()
    if len(K3) != 9 or not _is_cap_add(K3):
        K3 = _FALLBACK_K3
except Exception:
    K3 = _FALLBACK_K3


def priority(vector, n):
    try:
        L = sum(x * (3 ** (n - 1 - i)) for i, x in enumerate(vector)) / (3.0 ** n)
        if K4 is not None:
            g = 0
            for b in range(0, n - 3, 4):
                if tuple(vector[b:b + 4]) in K4:
                    g += 1
            p = float(g) + 1e-3 * L
        else:
            g = 0
            for b in range(0, n - 2, 3):
                if (vector[b], vector[b + 1], vector[b + 2]) in K3:
                    g += 1
            p = float(g) + 1e-3 * L
        return float(p) if math.isfinite(p) else 0.0
    except Exception:
        return 0.0
# EVOLVE-BLOCK-END