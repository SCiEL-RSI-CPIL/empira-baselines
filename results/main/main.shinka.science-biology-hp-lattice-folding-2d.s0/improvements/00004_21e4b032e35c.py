"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
import math
import random
import time


def _neighbours(point):
    for axis in range(len(point)):
        for step in (-1, 1):
            q = list(point)
            q[axis] += step
            yield tuple(q)


def _energy(sequence, chain):
    where = {p: i for i, p in enumerate(chain)}
    contacts = 0
    for i, p in enumerate(chain):
        if sequence[i] == "H":
            for q in _neighbours(p):
                j = where.get(q)
                if j is not None and j > i + 1 and sequence[j] == "H":
                    contacts += 1
    return -contacts


def _pull_move(chain, occ, i, direction, dimension):
    """Pull move (Lesh et al. 2003), 2D-generalised. Returns new chain list or None.
    Mutates nothing; works on copies."""
    n = len(chain)
    new = list(chain)
    # choose the free corner site L adjacent to chain[i+1] and diagonal to chain[i]
    if direction == 1:
        # pull towards the start: anchor is i+1, moving i and predecessors
        if i + 1 >= n:
            return None
        anchor = chain[i + 1]
        cur = chain[i]
    else:
        if i - 1 < 0:
            return None
        anchor = chain[i - 1]
        cur = chain[i]
    # the vector from anchor to cur
    d = tuple(cur[k] - anchor[k] for k in range(dimension))
    # choose perpendicular unit vector e
    perps = []
    for axis in range(dimension):
        if d[axis] == 0:
            for s in (-1, 1):
                e = [0] * dimension
                e[axis] = s
                perps.append(tuple(e))
    if not perps:
        return None
    e = random.choice(perps)
    L = tuple(anchor[k] + e[k] for k in range(dimension))
    if L in occ:
        return None
    # C = L + d (diagonal position for chain[i] move)
    C = tuple(L[k] + d[k] for k in range(dimension))
    if direction == 1:
        # chain[i] -> L, chain[i-1] -> C, and pull the rest
        if i == 0:
            new[i] = L
            return _validate(new, occ, chain, i, direction, dimension)
        if C == chain[i - 1]:
            new[i] = L
            return _validate(new, occ, chain, i, direction, dimension)
        new[i] = L
        new[i - 1] = C
        j = i - 2
        while j >= 0:
            if _adjacent(new[j], new[j + 1]):
                break
            new[j] = chain[j + 2]
            j -= 1
        return _validate(new, occ, chain, i, direction, dimension)
    else:
        if i == n - 1:
            new[i] = L
            return _validate(new, occ, chain, i, direction, dimension)
        if C == chain[i + 1]:
            new[i] = L
            return _validate(new, occ, chain, i, direction, dimension)
        new[i] = L
        new[i + 1] = C
        j = i + 2
        while j < n:
            if _adjacent(new[j], new[j - 1]):
                break
            new[j] = chain[j - 2]
            j += 1
        return _validate(new, occ, chain, i, direction, dimension)


def _adjacent(a, b):
    return sum(abs(x - y) for x, y in zip(a, b)) == 1


def _validate(new, occ, chain, i, direction, dimension):
    # self-avoidance check: all points distinct and connected
    if len(set(new)) != len(new):
        return None
    for k in range(len(new) - 1):
        if not _adjacent(new[k], new[k + 1]):
            return None
    return new


def _anneal(sequence, dimension, deadline, rng):
    n = len(sequence)
    chain = [tuple([i] + [0] * (dimension - 1)) for i in range(n)]
    best = list(chain)
    best_e = _energy(sequence, chain)
    cur = list(chain)
    cur_e = best_e
    steps = 0
    T0, T1 = 2.0, 0.15
    total = 20000 + 2000 * n
    while True:
        steps += 1
        if steps % 200 == 0 and time.time() > deadline:
            break
        frac = min(1.0, steps / total)
        T = T0 * (T1 / T0) ** frac
        i = rng.randrange(n)
        direction = rng.choice((-1, 1))
        occ = set(cur)
        cand = _pull_move(cur, occ, i, direction, dimension)
        if cand is None:
            continue
        ce = _energy(sequence, cand)
        dE = ce - cur_e
        if dE <= 0 or rng.random() < math.exp(-dE / T):
            cur, cur_e = cand, ce
            if cur_e < best_e:
                best, best_e = list(cur), cur_e
    return best, best_e


def fold(sequence, dimension):
    """Simulated annealing with pull moves; returns best conformation found."""
    rng = random.Random(12345 + len(sequence))
    random.seed(12345 + len(sequence))
    budget = 9.0 if len(sequence) < 60 else 10.5
    deadline = time.time() + budget
    best, _ = _anneal(sequence, dimension, deadline, rng)
    return [list(p) for p in best]
# EVOLVE-BLOCK-END
