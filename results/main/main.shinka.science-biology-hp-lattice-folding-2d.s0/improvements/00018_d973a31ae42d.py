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


def _adjacent(a, b):
    return sum(abs(x - y) for x, y in zip(a, b)) == 1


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


def _pull_move(chain, i, direction, dimension, rng):
    """Pull move (Lesh et al. 2003), generalised to any dimension. Returns new chain or None."""
    n = len(chain)
    new = list(chain)
    if direction == 1:
        if i + 1 >= n:
            return None
        anchor = chain[i + 1]
    else:
        if i - 1 < 0:
            return None
        anchor = chain[i - 1]
    cur = chain[i]
    d = tuple(cur[k] - anchor[k] for k in range(dimension))
    perps = []
    for axis in range(dimension):
        if d[axis] == 0:
            for s in (-1, 1):
                e = [0] * dimension
                e[axis] = s
                perps.append(tuple(e))
    if not perps:
        return None
    e = rng.choice(perps)
    L = tuple(anchor[k] + e[k] for k in range(dimension))
    C = tuple(L[k] + d[k] for k in range(dimension))
    if direction == 1:
        if i == 0 or C == chain[i - 1]:
            new[i] = L
        else:
            new[i] = L
            new[i - 1] = C
            j = i - 2
            while j >= 0:
                if _adjacent(new[j], new[j + 1]):
                    break
                new[j] = chain[j + 2]
                j -= 1
    else:
        if i == n - 1 or C == chain[i + 1]:
            new[i] = L
        else:
            new[i] = L
            new[i + 1] = C
            j = i + 2
            while j < n:
                if _adjacent(new[j], new[j - 1]):
                    break
                new[j] = chain[j - 2]
                j += 1
    if len(set(new)) != len(new):
        return None
    for k in range(n - 1):
        if not _adjacent(new[k], new[k + 1]):
            return None
    return new


def _anneal(sequence, dimension, start, deadline, rng):
    n = len(sequence)
    cur = list(start)
    cur_e = _energy(sequence, cur)
    best, best_e = list(cur), cur_e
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
        cand = _pull_move(cur, i, direction, dimension, rng)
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
    """Greedy seeding followed by simulated annealing with pull moves."""
    rng = random.Random(12345 + len(sequence))
    budget = 9.0 if len(sequence) < 60 else 10.5
    deadline = time.time() + budget
    seed, seed_e = None, 1
    for _ in range(20):
        chain = _grow(sequence, dimension, rng)
        if chain is None:
            continue
        value = _energy(sequence, chain)
        if value < seed_e:
            seed, seed_e = chain, value
    if seed is None:
        seed = [tuple([i] + [0] * (dimension - 1)) for i in range(len(sequence))]
    best, _ = _anneal(sequence, dimension, seed, deadline, rng)
    return [list(p) for p in best]
# EVOLVE-BLOCK-END