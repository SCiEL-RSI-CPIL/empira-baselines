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


def _grow(sequence, dimension, rng):
    """One randomized greedy chain growth: prefer sites with new H-H contacts, then free space."""
    start = (0,) * dimension
    chain, occupied = [start], {start: 0}
    for i in range(1, len(sequence)):
        options = []
        for site in _neighbours(chain[-1]):
            if site in occupied:
                continue
            gain = 0
            if sequence[i] == "H":
                gain = sum(1 for q in _neighbours(site)
                           if q in occupied and occupied[q] < i - 1 and sequence[occupied[q]] == "H")
            free = sum(1 for q in _neighbours(site) if q not in occupied)
            options.append((gain + 0.1 * free + rng.random(), site))
        if not options:
            return None
        site = max(options)[1]
        occupied[site] = i
        chain.append(site)
    return chain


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


def _valid(chain):
    return len(set(chain)) == len(chain)


def _pull_move(chain, i, direction, dimension):
    """Pull move (Lesh et al. style) at residue i towards neighbour direction.
    Returns a new chain (list of tuples) or None if the move is illegal."""
    n = len(chain)
    # choose the anchor position L adjacent to chain[i+1] and diagonal to chain[i]
    if direction == 1:
        if i + 1 >= n:
            return None
        anchor = chain[i + 1]
        prev = chain[i]
    else:
        if i - 1 < 0:
            return None
        anchor = chain[i - 1]
        prev = chain[i]
    # candidate L: neighbour of anchor not adjacent-equal to prev, perpendicular to bond
    occupied = set(chain)
    diffs = [d for d in range(dimension)]
    rng_axis = random.choice(diffs)
    step = random.choice((-1, 1))
    L = list(anchor)
    L[rng_axis] += step
    L = tuple(L)
    if L in occupied or sum(abs(a - b) for a, b in zip(L, prev)) != 2:
        return None
    C = tuple(a + (b - a) for a, b in zip(prev, [0] * dimension))
    # C = anchor + (L - prev) style corner: the site adjacent to L and anchor
    C = tuple(L[k] + anchor[k] - prev[k] for k in range(dimension))
    new = list(chain)
    new[i] = L
    if direction == 1:
        # residues before i follow the pulled chain
        j = i - 1
        cur = prev
        new[i] = L
        pos_prev = chain[i]
        # re-place residue i-1 at the old position of i, and so on (pull toward start)
        # simple robust variant: shift everything below i along the old trail
        pulled = chain[:]
        pulled[i] = L
        k = i - 1
        last = L
        while k >= 0:
            if all(abs(pulled[k][d] - last[d]) == 0 for d in range(dimension)) or \
               sum(abs(pulled[k][d] - last[d]) for d in range(dimension)) == 1:
                break
            pulled[k] = chain[k + 2] if k + 2 < n and False else chain[i if False else k + 1]
            last = pulled[k]
            k -= 1
        return pulled if _valid(pulled) else None
    return None


def _random_move(chain, dimension):
    """Simple end/corner/crankshaft-free local move: relocate one interior residue to a free corner site."""
    n = len(chain)
    i = random.randrange(n)
    occupied = set(chain)
    if i == 0 or i == n - 1:
        end = chain[1] if i == 0 else chain[n - 2]
        cands = [q for q in _neighbours(end) if q not in occupied]
        if not cands:
            return None
        new = list(chain)
        new[i] = random.choice(cands)
        return new
    a, b = chain[i - 1], chain[i + 1]
    if sum(abs(x - y) for x, y in zip(a, b)) != 2 or a[0] == b[0] and a[1] == b[1]:
        return None
    corner_opts = []
    for q in _neighbours(a):
        if q != chain[i] and sum(abs(x - y) for x, y in zip(q, b)) == 1 and q not in occupied:
            corner_opts.append(q)
    if not corner_opts:
        return None
    new = list(chain)
    new[i] = random.choice(corner_opts)
    return new


def _anneal(sequence, dimension, chain, deadline, rng):
    best = list(chain)
    best_e = _energy(sequence, chain)
    cur, cur_e = list(chain), best_e
    T0, T1 = 2.0, 0.15
    total = 1
    steps = 0
    t_start = time.time()
    span = max(deadline - t_start, 1e-6)
    while time.time() < deadline:
        steps += 1
        frac = (time.time() - t_start) / span
        T = T0 * (T1 / T0) ** frac
        cand = _random_move(cur, dimension)
        if cand is None or not _valid(cand):
            continue
        e = _energy(sequence, cand)
        if e <= cur_e or rng.random() < math.exp(-(e - cur_e) / T):
            cur, cur_e = cand, e
            if e < best_e:
                best, best_e = list(cand), e
    return best, best_e


def fold(sequence, dimension):
    """Best conformation via greedy growth followed by simulated annealing over local moves."""
    rng = random.Random(12345 + len(sequence))
    random.seed(12345 + len(sequence))
    best, best_energy = None, 1
    for _ in range(40):
        chain = _grow(sequence, dimension, rng)
        if chain is None:
            continue
        value = _energy(sequence, chain)
        if value < best_energy:
            best, best_energy = chain, value
    if best is None:  # a straight line is always self-avoiding
        best = [tuple([i] + [0] * (dimension - 1)) for i in range(len(sequence))]
    deadline = time.time() + 6.0
    best, _ = _anneal(sequence, dimension, best, deadline, rng)
    return [list(p) for p in best]
# EVOLVE-BLOCK-END
