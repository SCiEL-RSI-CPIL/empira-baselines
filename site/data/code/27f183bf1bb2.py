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
    """Randomized greedy growth with a random restart, used as the initial conformation."""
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


def _valid(chain):
    if len(set(chain)) != len(chain):
        return False
    for a, b in zip(chain, chain[1:]):
        if sum(abs(x - y) for x, y in zip(a, b)) != 1:
            return False
    return True


def _pull_move(chain, rng, dimension):
    """Lattice pull move (Lesh et al.): returns a new valid chain or None."""
    n = len(chain)
    i = rng.randrange(n)
    direction = rng.random() < 0.5  # pull toward the chain start or end
    occ = set(chain)
    new = list(chain)
    if direction:
        # pull residues i-1, i-2, ... toward i+1 side; need i+1 to exist
        if i + 1 >= n:
            return None
        # target site L adjacent to chain[i+1], diagonal to chain[i]
        pi = chain[i]
        pn = chain[i + 1]
        cands = []
        for a in _neighbours(pn):
            if a in occ or sum(abs(x - y) for x, y in zip(a, pi)) != 1:
                if a not in occ and sum(abs(x - y) for x, y in zip(a, pi)) == 2:
                    cands.append(a)
        if not cands:
            return None
        L = rng.choice(cands)
        # C is the corner completing the square: adjacent to L and pi
        C = tuple(L[k] + pi[k] - pn[k] for k in range(dimension))
        if i - 1 < 0:
            new[i] = L
            return new if _valid(new) else None
        if C != chain[i - 1] and C in occ:
            return None
        new[i] = L
        j = i - 1
        if j >= 0:
            if C == chain[j]:
                return new if _valid(new) else None
            new[j] = C
            k = j - 1
            while k >= 0:
                # follow: new[k] must be adjacent to new[k+1]; set to old[k+2]
                if sum(abs(x - y) for x, y in zip(chain[k], new[k + 1])) == 1:
                    break
                new[k] = chain[k + 2]
                k -= 1
        return new if _valid(new) else None
    else:
        if i - 1 < 0:
            return None
        pi = chain[i]
        pp = chain[i - 1]
        cands = []
        for a in _neighbours(pp):
            if a not in occ and sum(abs(x - y) for x, y in zip(a, pi)) == 2:
                cands.append(a)
        if not cands:
            return None
        L = rng.choice(cands)
        C = tuple(L[k] + pi[k] - pp[k] for k in range(dimension))
        if i + 1 >= n:
            new[i] = L
            return new if _valid(new) else None
        new[i] = L
        j = i + 1
        if C == chain[j]:
            return new if _valid(new) else None
        if C in occ and C != chain[j]:
            return None
        new[j] = C
        k = j + 1
        while k < n:
            if sum(abs(x - y) for x, y in zip(chain[k], new[k - 1])) == 1:
                break
            new[k] = chain[k - 2]
            k += 1
        return new if _valid(new) else None


def _anneal(sequence, dimension, chain, rng, deadline):
    cur = list(chain)
    cur_e = _energy(sequence, cur)
    best, best_e = list(cur), cur_e
    T0, T1 = 2.0, 0.15
    steps = 0
    t_start = time.time()
    span = max(deadline - t_start, 1e-3)
    while time.time() < deadline:
        steps += 1
        frac = (time.time() - t_start) / span
        T = T0 * (T1 / T0) ** min(frac, 1.0)
        cand = _pull_move(cur, rng, dimension)
        if cand is None:
            continue
        e = _energy(sequence, cand)
        if e <= cur_e or rng.random() < math.exp(-(e - cur_e) / T):
            cur, cur_e = cand, e
            if cur_e < best_e:
                best, best_e = list(cur), cur_e
    return best, best_e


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


_SEQ_BUDGET = 11.0  # seconds per sequence, leaves headroom under the 120 s shared budget


def fold(sequence, dimension):
    """Simulated annealing over pull moves, started from the best of several greedy growths."""
    rng = random.Random(12345 + len(sequence))
    deadline = time.time() + _SEQ_BUDGET * max(len(sequence), 20) / 50.0
    deadline = min(deadline, time.time() + _SEQ_BUDGET * 1.5)
    best, best_energy = None, 1
    for _ in range(30):
        chain = _grow(sequence, dimension, rng)
        if chain is None:
            continue
        value = _energy(sequence, chain)
        if value < best_energy:
            best, best_energy = chain, value
    if best is None:  # a straight line is always self-avoiding
        best = [tuple([i] + [0] * (dimension - 1)) for i in range(len(sequence))]
    chain, energy = _anneal(sequence, dimension, best, rng, deadline)
    if not _valid(chain):
        chain = best
    return [list(p) for p in chain]
# EVOLVE-BLOCK-END
