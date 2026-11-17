"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
import random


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


def _propose(chain, rng, dimension):
    """Random corner-flip or end move; returns a new self-avoiding chain or None."""
    n = len(chain)
    i = rng.randrange(n)
    occupied = set(chain)
    if i == 0 or i == n - 1:
        partner = chain[1] if i == 0 else chain[n - 2]
        cands = [q for q in _neighbours(partner) if q not in occupied]
        if not cands:
            return None
        new = list(chain)
        new[i] = rng.choice(cands)
        return new
    a, b = chain[i - 1], chain[i + 1]
    # corner: a and b are diagonal (distance sqrt2), i.e. not collinear
    if sum(abs(x - y) for x, y in zip(a, b)) != 2 or a[0] == b[0] or a[1] == b[1] if dimension == 2 else True:
        if dimension == 2:
            return None
    corner = tuple(a[k] + b[k] - chain[i][k] for k in range(dimension))
    if corner in occupied:
        return None
    new = list(chain)
    new[i] = corner
    return new


def _anneal(sequence, chain, dimension, rng, steps=20000):
    cur, cur_e = chain, _energy(sequence, chain)
    best, best_e = cur, cur_e
    for t in range(steps):
        temp = max(0.05, 1.5 * (1 - t / steps))
        cand = _propose(cur, rng, dimension)
        if cand is None:
            continue
        e = _energy(sequence, cand)
        if e <= cur_e or rng.random() < pow(2.718281828, -(e - cur_e) / temp):
            cur, cur_e = cand, e
            if cur_e < best_e:
                best, best_e = cur, cur_e
    return best, best_e


def fold(sequence, dimension):
    """Best conformation of a fixed number of randomized greedy growths."""
    rng = random.Random(12345 + len(sequence))
    best, best_energy = None, 1
    seeds = []
    for _ in range(40):
        chain = _grow(sequence, dimension, rng)
        if chain is None:
            continue
        seeds.append((_energy(sequence, chain), chain))
    seeds.sort(key=lambda x: x[0])
    for _, chain in seeds[:3]:
        refined, value = _anneal(sequence, chain, dimension, rng)
        if value < best_energy:
            best, best_energy = refined, value
    if best is None:  # a straight line is always self-avoiding
        best = [tuple([i] + [0] * (dimension - 1)) for i in range(len(sequence))]
    return [list(p) for p in best]
# EVOLVE-BLOCK-END