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
    """Lesh-style pull move in either direction; returns (new_chain, lo, hi) or None."""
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


def _local_contacts(sequence, chain, occ_idx, idxs):
    """Count H-H non-bonded contacts involving residues in idxs (each pair counted once)."""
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


def _anneal(sequence, dimension, rng, deadline, t_hot, t_end, start_chain):
    """Time-scheduled pull-move annealing with incremental contact energy."""
    cur = list(start_chain)
    occ_idx = {p: i for i, p in enumerate(cur)}
    cur_e = _energy(sequence, cur)
    best, best_e = list(cur), cur_e
    t_start = time.time()
    span = max(1e-6, deadline - t_start)
    frac = 0.0
    t = 0
    while True:
        if t % 128 == 0:
            now = time.time()
            if now >= deadline:
                break
            frac = min(1.0, (now - t_start) / span)
        t += 1
        temp = t_hot * (t_end / t_hot) ** frac
        res = _pull_move(cur, dimension, rng)
        if res is None:
            continue
        cand, lo, hi = res
        moved = set(range(lo, hi + 1))
        old_c = _local_contacts(sequence, cur, occ_idx, moved)
        new_occ = {p: i for i, p in enumerate(cand)}
        new_c = _local_contacts(sequence, cand, new_occ, moved)
        delta = -(new_c - old_c)
        if delta <= 0 or rng.random() < math.exp(-delta / temp):
            cur, cur_e = cand, cur_e + delta
            occ_idx = new_occ
            if cur_e < best_e:
                best, best_e = list(cur), cur_e
    return best, best_e


def fold(sequence, dimension):
    """Two-phase search: fresh-seed annealing restarts, then reheat-from-incumbent refinement."""
    n = len(sequence)
    rng = random.Random(12345 + n)
    budget = 9.5 if n < 60 else 10.5
    deadline = time.time() + budget

    best = [tuple([i] + [0] * (dimension - 1)) for i in range(n)]
    best_e = _energy(sequence, best)

    restarts = 0
    while time.time() < deadline - 0.05:
        restarts += 1
        remaining = deadline - time.time()
        if remaining <= 0.05:
            break
        seed = _grow(sequence, dimension, rng)
        if seed is None:
            seed = [tuple([i] + [0] * (dimension - 1)) for i in range(n)]
        # restart phase: fresh cooling from hot to cold
        slice_time = remaining if restarts >= 3 else remaining * 0.5
        run_deadline = time.time() + max(0.05, slice_time * 0.75)
        cand, cand_e = _anneal(sequence, dimension, rng, run_deadline,
                               t_hot=1.6, t_end=0.1, start_chain=seed)
        if cand_e < best_e:
            best, best_e = cand, cand_e
        # refinement phase: reheat the incumbent at moderate temperature
        remaining = deadline - time.time()
        if remaining > 0.05:
            ref_deadline = time.time() + min(remaining, max(0.05, slice_time * 0.25))
            cand, cand_e = _anneal(sequence, dimension, rng, ref_deadline,
                                   t_hot=0.8, t_end=0.1, start_chain=best)
            if cand_e < best_e:
                best, best_e = cand, cand_e
    return [list(p) for p in best]
# EVOLVE-BLOCK-END