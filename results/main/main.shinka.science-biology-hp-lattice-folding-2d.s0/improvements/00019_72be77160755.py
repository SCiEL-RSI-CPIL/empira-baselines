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


def _grow(sequence, dimension, rng):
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


def _pull_move(chain, dimension, rng):
    """Lesh-style pull move (both directions), returns new chain or None."""
    n = len(chain)
    occ = set(chain)
    i = rng.randrange(n)
    direction = rng.choice((-1, 1))
    # anchor is the neighbour already fixed; residues are pulled from the other side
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
    if L in occ:
        return None
    new = list(chain)
    new[i] = L
    if direction == 1:
        # pull the lower-indexed residues toward the new position
        C = tuple(L[k] + d[k] for k in range(dimension))
        if i - 1 >= 0:
            if C == chain[i - 1]:
                pass
            elif C in occ:
                return None
            else:
                new[i - 1] = C
                j = i - 2
                while j >= 0 and not _adjacent(new[j], new[j + 1]):
                    new[j] = chain[j + 2]
                    j -= 1
    else:
        C = tuple(L[k] + d[k] for k in range(dimension))
        if i + 1 < n:
            if C == chain[i + 1]:
                pass
            elif C in occ:
                return None
            else:
                new[i + 1] = C
                j = i + 2
                while j < n and not _adjacent(new[j], new[j - 1]):
                    new[j] = chain[j - 2]
                    j += 1
    if len(set(new)) != n:
        return None
    for k in range(n - 1):
        if not _adjacent(new[k], new[k + 1]):
            return None
    return new


def _anneal(sequence, dimension, rng, steps, t0, t1, start_chain):
    cur = list(start_chain)
    cur_e = _energy(sequence, cur)
    best, best_e = list(cur), cur_e
    for t in range(steps):
        frac = t / max(1, steps - 1)
        temp = t0 * (t1 / t0) ** frac
        cand = _pull_move(cur, dimension, rng)
        if cand is None:
            continue
        e = _energy(sequence, cand)
        if e <= cur_e or rng.random() < math.exp(-(e - cur_e) / temp):
            cur, cur_e = cand, e
            if cur_e < best_e:
                best, best_e = list(cur), cur_e
    return best, best_e


def fold(sequence, dimension):
    """Multi-restart pull-move simulated annealing seeded from greedy growth."""
    n = len(sequence)
    rng = random.Random(12345 + n)
    budget = 9.0 if n < 60 else 10.5
    deadline = time.time() + budget

    best = [tuple([i] + [0] * (dimension - 1)) for i in range(n)]
    best_e = _energy(sequence, best)

    restarts = 0
    while time.time() < deadline - 0.05:
        restarts += 1
        seed = _grow(sequence, dimension, rng)
        if seed is None:
            seed = [tuple([i] + [0] * (dimension - 1)) for i in range(n)]
        remaining = deadline - time.time()
        # each restart gets a slice of the remaining time, estimated from a timed sweep rate
        slice_steps = max(2000, 1500 * n // max(1, restarts))
        t_start = time.time()
        cand, cand_e = _anneal(sequence, dimension, rng, slice_steps,
                               t0=1.6, t1=0.1, start_chain=seed)
        if cand_e < best_e:
            best, best_e = cand, cand_e
        if time.time() - t_start > remaining:
            break
    return [list(p) for p in best]
# EVOLVE-BLOCK-END