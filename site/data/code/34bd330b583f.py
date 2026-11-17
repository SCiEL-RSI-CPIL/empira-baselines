"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
N = 38

# EVOLVE-BLOCK-START
import numpy as np


def _lj_energy(x):
    d = x[:, None, :] - x[None, :, :]
    r2 = np.sum(d * d, axis=-1)
    iu = np.triu_indices(len(x), 1)
    r2 = r2[iu]
    inv6 = 1.0 / r2 ** 3
    return float(np.sum(4.0 * (inv6 * inv6 - inv6)))


def _fcc_seed(offset):
    # fcc lattice (nearest-neighbour distance ~1.09) points, keep the 38 closest to a shifted centre.
    a = 2.0 * 1.09 / np.sqrt(2.0)
    rng = range(-4, 5)
    base = np.array([(i, j, k) for i in rng for j in rng for k in rng], dtype=float)
    fcc = []
    for b in base:
        for dx, dy, dz in [(0, 0, 0), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)]:
            fcc.append(((b[0] + dx), (b[1] + dy), (b[2] + dz)))
    fcc = np.unique(np.array(fcc) * a, axis=0)
    c = fcc.mean(axis=0) + offset
    order = np.argsort(np.sum((fcc - c) ** 2, axis=1))
    return fcc[order[:N]]


def _relax_safe(seed):
    try:
        x = np.asarray(science_chemistry.relax(seed), dtype=float)
    except Exception:
        return None
    if x.shape != (N, 3) or not np.all(np.isfinite(x)):
        return None
    return x


def construct():
    """Fcc-seeded multistart L-BFGS, then basin-hopping (random perturbation + relax, Metropolis acceptance)
    around the best minimum to escape the icosahedral funnel and reach the fcc truncated-octahedron."""
    rng = np.random.default_rng(0)
    best, best_e = None, np.inf
    offsets = [np.zeros(3)] + [rng.normal(scale=0.3, size=3) for _ in range(5)]
    for off in offsets:
        seed = _fcc_seed(off) + rng.normal(scale=0.02, size=(N, 3))
        x = _relax_safe(seed)
        if x is None:
            continue
        e = _lj_energy(x)
        if e < best_e:
            best, best_e = x, e
    if best is None:
        best = _fcc_seed(np.zeros(3))
        best_e = _lj_energy(best)

    # Basin-hopping: perturb current minimum, relax, accept with Metropolis criterion.
    cur, cur_e = best, best_e
    temp = 0.8
    for _ in range(60):
        trial = cur + rng.normal(scale=0.4, size=cur.shape)
        # Move the highest-energy (surface) atom to a random surface site.
        trial = trial - trial.mean(axis=0)
        trial_x = _relax_safe(trial)
        if trial_x is None:
            continue
        trial_e = _lj_energy(trial_x)
        if trial_e < cur_e or rng.random() < np.exp(-(trial_e - cur_e) / temp):
            cur, cur_e = trial_x, trial_e
        if cur_e < best_e:
            best, best_e = cur, cur_e
    return best
# EVOLVE-BLOCK-END
