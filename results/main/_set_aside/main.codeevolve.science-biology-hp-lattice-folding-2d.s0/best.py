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


def _contacts_at(sequence, chain, where, i):
    """H-H non-bonded contacts involving residue i (only if i is H)."""
    if sequence[i] != "H":
        return 0
    n = 0
    for q in _neighbours(chain[i]):
        j = where.get(q)
        if j is not None and abs(j - i) > 1 and sequence[j] == "H":
            n += 1
    return n


def _total_energy(sequence, chain):
    where = {p: i for i, p in enumerate(chain)}
    c = 0
    for i in range(len(chain)):
        c += _contacts_at(sequence, chain, where, i)
    return -(c // 2)


def _pull_move(chain, occupied_set, i, direction):
    """Lesh-style pull move. direction=+1 pulls the tail side (residues > i) of residue i
    toward the chain end; direction=-1 pulls the head side. Returns a new valid chain or None."""
    n = len(chain)
    dim = len(chain[0])
    if direction == 1:
        if i + 1 >= n:
            return None
        anchor = chain[i + 1]
    else:
        if i - 1 < 0:
            return None
        anchor = chain[i - 1]
    cur = chain[i]
    # candidate sites L adjacent to the anchor, not occupied, and diagonal to cur
    cands = []
    for axis in range(dim):
        for s in (-1, 1):
            L = list(anchor)
            L[axis] += s
            L = tuple(L)
            if L in occupied_set:
                continue
            if sum(abs(a - b) for a, b in zip(L, cur)) == 2 and any(a != b for a, b in zip(L, cur)) \
                    and all(abs(a - b) <= 1 for a, b in zip(L, cur)) and L[0] != cur[0] and L[1] != cur[1]:
                cands.append(L)
    if not cands:
        return None
    L = random.choice(cands)
    # C is the corner adjacent to L and to the old position of residue i's neighbour on the
    # pulled side; C = cur + (L - anchor) keeps the square geometry.
    C = tuple(cur[k] + (L[k] - anchor[k]) for k in range(dim))
    if C in occupied_set and C != cur:
        return None
    new = list(chain)
    new[i] = L
    if direction == 1:
        # residues below i follow along the old trail until the chain is connected again
        j = i - 1
        if j >= 0:
            new[j] = C
        j -= 1
        while j >= 0 and not _adjacent(new[j], new[j + 1]):
            new[j] = chain[j + 2]
            j -= 1
    else:
        j = i + 1
        if j < n:
            new[j] = C
        j += 1
        while j < n and not _adjacent(new[j], new[j - 1]):
            new[j] = chain[j - 2]
            j += 1
    return new if _valid(new) else None


def _valid(chain):
    s = set()
    for k, p in enumerate(chain):
        if p in s:
            return False
        s.add(p)
        if k and not _adjacent(p, chain[k - 1]):
            return False
    return True


def _end_move(chain, occupied_set, dim):
    """Move the first or last residue to a free neighbour of its chain neighbour."""
    new = list(chain)
    if random.random() < 0.5:
        anchor = chain[1]
        idx = 0
    else:
        anchor = chain[-2]
        idx = len(chain) - 1
    opts = [q for q in _neighbours(anchor) if q not in occupied_set]
    if not opts:
        return None
    new[idx] = random.choice(opts)
    return new


def _pivot_move(chain, dim):
    """Pivot move: rotate the tail about a pivot residue using a random lattice symmetry."""
    n = len(chain)
    k = random.randrange(1, n - 1)
    pivot = chain[k]
    # Axis-permutation/reflection symmetries for the square lattice (8 elements)
    if dim == 2:
        syms = [(1, 0, 0, 1), (0, -1, 1, 0), (-1, 0, 0, -1), (0, 1, -1, 0),
                (-1, 0, 0, 1), (1, 0, 0, -1), (0, 1, 1, 0), (0, -1, -1, 0)]
        a, b, c, d = random.choice(syms)
        new = list(chain[:k + 1])
        for p in chain[k + 1:]:
            x, y = p[0] - pivot[0], p[1] - pivot[1]
            new.append((pivot[0] + a * x + b * y, pivot[1] + c * x + d * y))
        return new
    return None


def _mc_fold(sequence, dimension, start_chain, deadline):
    """Simulated annealing over conformations with pull/end/pivot moves, restarted from the
    best-so-far chain with a horizon-scaled cooling schedule."""
    n = len(sequence)
    chain = [tuple(p) for p in start_chain]
    occ = set(chain)
    energy = _total_energy(sequence, chain)
    best, best_e = list(chain), energy
    T0, T1 = 2.0, 0.15
    t_start = time.time()
    total = max(deadline - t_start, 1e-3)
    frac = 0.0
    steps = 0
    while True:
        if steps % 128 == 0:
            now = time.time()
            if now >= deadline:
                break
            frac = min(1.0, (now - t_start) / total)
        T = T0 * (T1 / T0) ** frac
        steps += 1
        r = random.random()
        if r < 0.45:
            i = random.randrange(n)
            direction = 1 if random.random() < 0.5 else -1
            new = _pull_move(chain, occ, i, direction)
        elif r < 0.6:
            new = _end_move(chain, occ, dimension)
        else:
            new = _pivot_move(chain, dimension)
        if new is None or not _valid(new):
            continue
        new_e = _total_energy(sequence, new)
        d = new_e - energy
        if d <= 0 or random.random() < math.exp(-d / max(T, 1e-6)):
            chain = [tuple(p) for p in new]
            occ = set(chain)
            energy = new_e
            if energy < best_e:
                best_e, best = energy, list(chain)
    return best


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


def _beam_construct(sequence, dimension, rng, beam_width, deadline):
    """Beam search over chain growth. Partial folds are scored by an optimistic bound:
    current H-H contacts plus the number of still-free H residues that could still contact.
    Parity: H-H contacts on the square lattice need even index gaps (checked implicitly by
    adjacency + non-bonded requirement)."""
    n = len(sequence)
    start = (0,) * dimension
    beam = [([start], {start: 0}, 0)]  # (chain, occupancy dict, contacts)
    for i in range(1, n):
        if time.time() >= deadline:
            break
        candidates = []
        remaining_h = sum(1 for c in sequence[i + 1:] if c == "H")
        for chain, occ, c in beam:
            tip = chain[-1]
            for site in _neighbours(tip):
                if site in occ:
                    continue
                gain = 0
                if sequence[i] == "H":
                    for q in _neighbours(site):
                        j = occ.get(q)
                        if j is not None and j < i - 1 and sequence[j] == "H":
                            gain += 1
                free = sum(1 for q in _neighbours(site) if q not in occ)
                new_c = c + gain
                bound = new_c + 0.5 * remaining_h
                candidates.append((bound + 0.05 * free + rng.random() * 0.01,
                                   new_c, chain, occ, site, i))
        if not candidates:
            return None
        candidates.sort(key=lambda t: -t[0])
        new_beam = []
        seen = set()
        for _, new_c, chain, occ, site, idx in candidates:
            key = (site, tuple(sorted(occ.items()))[-3:] if False else site)
            occ2 = dict(occ)
            occ2[site] = idx
            chain2 = chain + [site]
            sig = frozenset(chain2[-min(len(chain2), 6):])
            if sig in seen:
                continue
            seen.add(sig)
            new_beam.append((chain2, occ2, new_c))
            if len(new_beam) >= beam_width:
                break
        beam = new_beam
    if not beam:
        return None
    return max(beam, key=lambda t: t[2])[0] if len(beam[0][0]) == n else None


def fold(sequence, dimension):
    """Beam-search PERM-style construction seeded population, then pull-move annealing
    refinement of the best few folds; budget scales with sequence length."""
    rng = random.Random(12345 + len(sequence))
    random.seed(12345 + len(sequence))
    t0 = time.time()
    budget = min(11.0, 0.12 * len(sequence) + 3.0)
    n = len(sequence)
    width = max(200, min(2000, 60000 // max(n, 1)))
    best, best_energy = None, 1
    deadline = t0 + 0.35 * budget
    constructed = []
    for _ in range(3):
        if time.time() >= deadline:
            break
        chain = _beam_construct(sequence, dimension, rng, width, deadline)
        if chain is None:
            continue
        constructed.append(chain)
        value = _energy(sequence, chain)
        if value < best_energy:
            best, best_energy = chain, value
    for _ in range(10):
        chain = _grow(sequence, dimension, rng)
        if chain is None:
            continue
        value = _energy(sequence, chain)
        if value < best_energy:
            best, best_energy = chain, value
    if best is None:  # a straight line is always self-avoiding
        best = [tuple([i] + [0] * (dimension - 1)) for i in range(n)]
    try:
        improved = _mc_fold(sequence, dimension, best, t0 + budget)
        if _valid(improved) and _total_energy(sequence, improved) < _total_energy(sequence, best):
            best = improved
    except Exception:
        pass
    return [list(p) for p in best]
# EVOLVE-BLOCK-END
