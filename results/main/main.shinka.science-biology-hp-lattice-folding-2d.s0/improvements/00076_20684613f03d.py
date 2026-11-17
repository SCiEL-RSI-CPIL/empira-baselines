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


def _valid(chain):
    n = len(chain)
    if len(set(chain)) != n:
        return False
    for i in range(n - 1):
        if not _adjacent(chain[i], chain[i + 1]):
            return False
    return True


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
                           if q in occupied and occupied[q] < i - 1
                           and sequence[occupied[q]] == "H")
            free = sum(1 for q in _neighbours(site) if q not in occupied)
            options.append((gain + 0.1 * free + rng.random(), site))
        if not options:
            return None
        site = max(options)[1]
        occupied[site] = i
        chain.append(site)
    return chain


def _pull_move(chain, dimension, rng):
    n = len(chain)
    occ = set(chain)
    i = rng.randrange(n)
    direction = rng.choice((-1, 1))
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
    lo, hi = i, i
    C = tuple(L[k] + d[k] for k in range(dimension))
    if direction == 1:
        if i - 1 >= 0:
            if C == chain[i - 1]:
                pass
            elif C in occ:
                return None
            else:
                new[i - 1] = C
                lo = i - 1
                j = i - 2
                while j >= 0 and not _adjacent(new[j], new[j + 1]):
                    new[j] = chain[j + 2]
                    lo = j
                    j -= 1
    else:
        if i + 1 < n:
            if C == chain[i + 1]:
                pass
            elif C in occ:
                return None
            else:
                new[i + 1] = C
                hi = i + 1
                j = i + 2
                while j < n and not _adjacent(new[j], new[j - 1]):
                    new[j] = chain[j - 2]
                    hi = j
                    j += 1
    if len(set(new)) != n:
        return None
    return new, lo, hi


def _end_pull(chain, dimension, rng):
    n = len(chain)
    if n < 3:
        return None
    occ = set(chain)
    if rng.random() < 0.5:
        a, step = 0, 1
    else:
        a, step = n - 1, -1
    b = a + step
    cand_sites = []
    for p in _neighbours(chain[b]):
        if p in occ:
            continue
        for q in _neighbours(p):
            if q in occ:
                continue
            cand_sites.append((p, q))
    if not cand_sites:
        return None
    p, q = rng.choice(cand_sites)
    new = list(chain)
    if step == 1:
        new[0] = q
        new[1] = p
        j = 2
        while j < n:
            if _adjacent(new[j], new[j - 1]):
                break
            new[j] = chain[j - 2]
            j += 1
        hi = j - 1
        lo = 0
    else:
        new[n - 1] = q
        new[n - 2] = p
        j = n - 3
        while j >= 0:
            if _adjacent(new[j], new[j + 1]):
                break
            new[j] = chain[j + 2]
            j -= 1
        lo = j + 1
        hi = n - 1
    if len(set(new)) != n:
        return None
    for k in range(n - 1):
        if not _adjacent(new[k], new[k + 1]):
            return None
    return new, lo, hi


def _pivot_move(chain, dimension, rng):
    n = len(chain)
    if n < 4:
        return None
    k = rng.randrange(1, n - 1)
    if rng.random() < 0.5:
        seg = range(k + 1, n)
    else:
        seg = range(0, k)
    pv = chain[k]
    perm = list(range(dimension))
    rng.shuffle(perm)
    signs = [rng.choice((-1, 1)) for _ in range(dimension)]
    new = list(chain)
    for i in seg:
        rel = [chain[i][a] - pv[a] for a in range(dimension)]
        new[i] = tuple(pv[a] + signs[a] * rel[perm[a]] for a in range(dimension))
    if len(set(new)) != n:
        return None
    for i in range(n - 1):
        if not _adjacent(new[i], new[i + 1]):
            return None
    return new, min(seg), max(seg)


def _local_contacts(sequence, chain, occ_idx, idxs):
    total = 0
    for i in idxs:
        if sequence[i] != "H":
            continue
        for q in _neighbours(chain[i]):
            j = occ_idx.get(q)
            if j is None or sequence[j] != "H" or abs(j - i) == 1:
                continue
            if j in idxs and j < i:
                continue
            total += 1
    return total


def _propose(chain, dimension, rng):
    r = rng.random()
    if r < 0.07:
        return _pivot_move(chain, dimension, rng)
    if r < 0.22:
        return _end_pull(chain, dimension, rng)
    return _pull_move(chain, dimension, rng)


class _Replica:
    __slots__ = ("chain", "occ", "energy", "temp")

    def __init__(self, sequence, chain, temp):
        self.chain = list(chain)
        self.occ = {p: i for i, p in enumerate(self.chain)}
        self.energy = _energy(sequence, self.chain)
        self.temp = temp


def _sweep(sequence, dimension, rng, rep, steps, best_box):
    n = len(sequence)
    temp = rep.temp
    for _ in range(steps):
        res = _propose(rep.chain, dimension, rng)
        if res is None:
            continue
        cand, lo, hi = res
        moved = set(range(lo, hi + 1))
        if len(moved) > n // 2:
            cand_e = _energy(sequence, cand)
            delta = cand_e - rep.energy
            if delta <= 0 or rng.random() < math.exp(-delta / temp):
                rep.chain = cand
                rep.energy = cand_e
                rep.occ = {p: i for i, p in enumerate(cand)}
        else:
            old_c = _local_contacts(sequence, rep.chain, rep.occ, moved)
            new_occ = {p: i for i, p in enumerate(cand)}
            new_c = _local_contacts(sequence, cand, new_occ, moved)
            delta = -(new_c - old_c)
            if delta <= 0 or rng.random() < math.exp(-delta / temp):
                rep.chain = cand
                rep.energy = rep.energy + delta
                rep.occ = new_occ
        if rep.energy < best_box[1]:
            best_box[0] = list(rep.chain)
            best_box[1] = rep.energy


def _exchange(reps, rng):
    for k in range(len(reps) - 1):
        a, b = reps[k], reps[k + 1]
        x = (a.energy - b.energy) * (1.0 / a.temp - 1.0 / b.temp)
        if x >= 0 or rng.random() < math.exp(x):
            a.chain, b.chain = b.chain, a.chain
            a.occ, b.occ = b.occ, a.occ
            a.energy, b.energy = b.energy, a.energy


def fold(sequence, dimension):
    """Replica-exchange pull-move sampling; hot rung is periodically reseeded from greedy growth
    and the cold rung is refreshed from the incumbent (annealing-style intensification)."""
    n = len(sequence)
    rng = random.Random(12345 + n)
    budget = 9.5 if n < 60 else 10.5
    deadline = time.time() + budget

    best = [tuple([i] + [0] * (dimension - 1)) for i in range(n)]
    best_box = [best, _energy(sequence, best)]

    rungs = 6
    t_hot, t_cold = 1.6, 0.1
    temps = [t_hot * (t_cold / t_hot) ** (k / (rungs - 1)) for k in range(rungs)]
    reps = []
    for t in temps:
        seed = _grow(sequence, dimension, rng)
        if seed is None:
            seed = [tuple([i] + [0] * (dimension - 1)) for i in range(n)]
        reps.append(_Replica(sequence, seed, t))
    reps.sort(key=lambda r: r.temp)

    sweep_len = 200
    reheat_every = 40
    reseed_every = 60
    cycle = 0
    while time.time() < deadline - 0.02:
        cycle += 1
        for rep in reps:
            if time.time() >= deadline:
                break
            _sweep(sequence, dimension, rng, rep, sweep_len, best_box)
        _exchange(reps, rng)
        if cycle % reseed_every == 0:
            # diversify the hottest rung with a fresh greedy growth
            seed = _grow(sequence, dimension, rng)
            if seed is not None:
                hot = reps[-1]
                hot.chain = list(seed)
                hot.occ = {p: i for i, p in enumerate(hot.chain)}
                hot.energy = _energy(sequence, hot.chain)
        if cycle % reheat_every == 0:
            # intensify: refine the coldest replica from the incumbent
            cold = reps[0]
            cold.chain = list(best_box[0])
            cold.occ = {p: i for i, p in enumerate(cold.chain)}
            cold.energy = best_box[1]
    best = best_box[0]
    return [list(p) for p in best]
# EVOLVE-BLOCK-END