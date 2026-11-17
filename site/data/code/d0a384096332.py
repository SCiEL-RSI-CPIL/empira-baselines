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


def _pull_move(chain, occ, i, rng, dimension):
    """Pull move on residue i (toward the start side). Returns new chain or None."""
    n = len(chain)
    # choose the anchor neighbour: pulling toward start uses i+1 as anchor
    if i == n - 1:
        # end move: move last residue to a free site adjacent to chain[n-2] twice away
        cands = [q for q in _neighbours(chain[n - 2]) if q not in occ]
        if not cands:
            return None
        new = list(chain)
        new[n - 1] = rng.choice(cands)
        return new
    anchor = chain[i + 1]
    # free site L adjacent to anchor and diagonal to chain[i]
    diag = []
    for L in _neighbours(anchor):
        if L == chain[i] or L in occ:
            continue
        if _adjacent(L, chain[i]):
            continue
        diag.append(L)
    if not diag:
        return None
    L = rng.choice(diag)
    C = tuple(chain[i][k] + (L[k] - anchor[k]) for k in range(dimension))
    new = list(chain)
    if i == 0:
        new[0] = L
        return new
    prev = chain[i - 1]
    if C == prev:
        new[i] = L
        return new
    if C in occ:
        return None
    new[i] = L
    new[i - 1] = C
    j = i - 2
    # pull the rest of the chain along until connectivity is restored
    while j >= 0:
        if _adjacent(new[j], new[j + 1]):
            break
        new[j] = chain[j + 2]
        j -= 1
    # verify self-avoidance of the final chain
    if len(set(new)) != n:
        return None
    return new


def _anneal(sequence, dimension, rng, deadline):
    n = len(sequence)
    chain = [tuple([i] + [0] * (dimension - 1)) for i in range(n)]
    occ = set(chain)
    energy = _energy(sequence, chain)
    best, best_energy = list(chain), energy
    t_start, t_end = 2.0, 0.15
    steps = 0
    total = 60000 * max(1, n // 20)
    while True:
        steps += 1
        if steps % 256 == 0 and time.time() > deadline:
            break
        frac = min(1.0, steps / total)
        temp = t_start * (t_end / t_start) ** frac
        i = rng.randrange(n)
        new = _pull_move(chain, occ, i, rng, dimension)
        if new is None:
            continue
        new_energy = _energy(sequence, new)
        delta = new_energy - energy
        if delta <= 0 or rng.random() < math.exp(-delta / temp):
            chain = new
            occ = set(chain)
            energy = new_energy
            if energy < best_energy:
                best, best_energy = list(chain), energy
        if steps >= total and frac >= 1.0:
            # restart from the best conformation for further refinement
            steps = 0
            chain = list(best)
            occ = set(chain)
            energy = best_energy
    return best, best_energy


def fold(sequence, dimension):
    """Simulated annealing with pull moves, under a per-sequence time budget."""
    rng = random.Random(12345 + len(sequence))
    budget = 10.0  # seconds per sequence; ~100 s total across the benchmark set
    deadline = time.time() + budget
    best, _ = _anneal(sequence, dimension, rng, deadline)
    return [list(p) for p in best]
# EVOLVE-BLOCK-END
