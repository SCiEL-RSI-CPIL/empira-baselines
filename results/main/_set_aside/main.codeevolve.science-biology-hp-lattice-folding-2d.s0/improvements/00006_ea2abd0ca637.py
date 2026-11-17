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


def _valid(chain):
    if len(set(chain)) != len(chain):
        return False
    return all(_adjacent(chain[i], chain[i + 1]) for i in range(len(chain) - 1))


def _pull_move(chain, dimension, rng):
    """Pull move (Lesh et al.) on the lattice; returns a new chain or None."""
    n = len(chain)
    occupied = set(chain)
    i = rng.randrange(n)
    # choose pulling direction: towards the start (i-1) or the end (i+1)
    if rng.random() < 0.5 or i == n - 1:
        if i == 0:
            return None
        direction = -1
    else:
        direction = 1
    # anchor residue j = i - direction; we pull residue i to a site L adjacent to chain[i+direction]
    anchor = i + direction
    if anchor < 0 or anchor >= n:
        return None
    pos_i = chain[i]
    pos_a = chain[anchor]
    # pick a lattice site L adjacent to pos_a and diagonal to pos_i
    diag_candidates = []
    for ax in range(dimension):
        for s in (-1, 1):
            cand = list(pos_a)
            cand[ax] += s
            cand = tuple(cand)
            if cand != pos_i and not _adjacent(cand, pos_i) and cand not in occupied:
                diag_candidates.append(cand)
    # diagonal move: L adjacent to pos_a, C adjacent to pos_i and L
    if not diag_candidates:
        return None
    L = rng.choice(diag_candidates)
    # C = pos_i + (L - pos_a)
    C = tuple(pos_i[k] + (L[k] - pos_a[k]) for k in range(dimension))
    new = list(chain)
    if i + direction * 1 < 0 or i + direction * 1 >= n:
        return None
    if C in occupied and C != pos_i:
        return None
    new[i] = L
    j = i - direction
    if 0 <= j < n:
        if j == anchor:
            pass
        else:
            # pull the rest of the chain behind
            new[j] = C
            k = j - direction
            while 0 <= k < n:
                if _adjacent(new[k], new[k + direction]) and new[k] != new[k + direction]:
                    break
                new[k] = chain[k + 2 * direction] if 0 <= k + 2 * direction < n else chain[k]
                k -= direction
            # fallback validation below
    if not _valid(new):
        return None
    if len(set(new)) != n:
        return None
    return new


def _end_move(chain, dimension, rng):
    """End move: move terminal residue to any free neighbouring site of its neighbour."""
    n = len(chain)
    occupied = set(chain)
    end = rng.choice((0, n - 1))
    base = chain[1] if end == 0 else chain[n - 2]
    options = [q for q in _neighbours(base) if q not in occupied]
    if not options:
        return None
    new = list(chain)
    new[end] = rng.choice(options)
    return new


def _initial(sequence, dimension):
    return [tuple([i] + [0] * (dimension - 1)) for i in range(len(sequence))]


def _anneal(sequence, dimension, rng, deadline):
    chain = _initial(sequence, dimension)
    energy = _energy(sequence, chain)
    best, best_energy = list(chain), energy
    steps = 0
    temp0, temp1 = 2.0, 0.15
    horizon = 20000 + 400 * len(sequence)
    while time.time() < deadline and steps < horizon:
        frac = steps / horizon
        temp = temp0 * (temp1 / temp0) ** frac
        if rng.random() < 0.2:
            cand = _end_move(chain, dimension, rng)
        else:
            cand = _pull_move(chain, dimension, rng)
        steps += 1
        if cand is None or not _valid(cand):
            continue
        e = _energy(sequence, cand)
        if e <= energy or rng.random() < math.exp(-(e - energy) / temp):
            chain, energy = cand, e
            if energy < best_energy:
                best, best_energy = list(chain), energy
    return best, best_energy


def fold(sequence, dimension):
    """Simulated annealing over pull and end moves, with a time guard and validity checks."""
    rng = random.Random(12345 + len(sequence))
    budget = 10.0 + 0.6 * len(sequence)
    deadline = time.time() + budget
    best, best_energy = _initial(sequence, dimension), 0
    for _ in range(3):
        if time.time() >= deadline:
            break
        chain, value = _anneal(sequence, dimension, rng, deadline)
        if value < best_energy and _valid(chain):
            best, best_energy = chain, value
    if not _valid(best):
        best = _initial(sequence, dimension)
    return [list(p) for p in best]
# EVOLVE-BLOCK-END
