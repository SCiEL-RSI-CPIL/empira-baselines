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


def _truncated_octahedron_seed(nn=1.09):
    """Explicit LJ38 truncated-octahedron (fcc) seed: fcc sites ranked by the octahedral
    shell metric |x|+|y|+|z| (tie-broken by squared radius); the 38 most compact sites form
    the truncated octahedron (44-site octahedron minus its 6 vertex sites)."""
    r = range(-3, 4)
    pts = []
    for i in r:
        for j in r:
            for k in r:
                for dx, dy, dz in [(0, 0, 0), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)]:
                    pts.append((i + dx, j + dy, k + dz))
    pts = np.unique(np.array(pts, dtype=float), axis=0)
    a = np.abs(pts)
    key = a.sum(axis=1) + 0.5 * a.max(axis=1)
    order = np.lexsort((np.sum(pts ** 2, axis=1), key))
    return pts[order[:N]] * nn * np.sqrt(2.0)


def _truncated_octahedron_candidates(rng):
    """Jittered copies of the explicit truncated-octahedron seed, relaxed directly."""
    base = _truncated_octahedron_seed()
    out = []
    for s in [0.0, 0.01, 0.02, 0.03]:
        seed = base + (rng.normal(scale=s, size=base.shape) if s > 0 else 0.0)
        x = _relax_safe(seed)
        if x is not None and _min_sep_ok(x):
            out.append(x)
    return out


def _lj_grad(flat):
    """Analytic LJ energy and gradient for flattened coordinates (basin-hopping local solver)."""
    x = flat.reshape(N, 3)
    d = x[:, None, :] - x[None, :, :]
    r2 = np.sum(d * d, axis=-1)
    np.fill_diagonal(r2, 1.0)
    inv2 = 1.0 / r2
    inv6 = inv2 ** 3
    e = 0.5 * np.sum(4.0 * (inv6 * inv6 - inv6))
    # dE/dr_ij * (1/r) factor: -24*(2 r^-12 - r^-6)/r^2
    f = -24.0 * (2.0 * inv6 * inv6 - inv6) * inv2
    np.fill_diagonal(f, 0.0)
    g = np.sum(f[:, :, None] * d, axis=1)
    return float(e), g.ravel()


def _min_sep_ok(x, dmin=0.5):
    d = x[:, None, :] - x[None, :, :]
    r = np.sqrt(np.sum(d * d, axis=-1))
    np.fill_diagonal(r, np.inf)
    return bool(np.min(r) >= dmin)


def _soft_grad(flat, lam):
    """Continuation surrogate: (1-lam) * Gaussian-softened pair well centred at the LJ minimum
    distance 2^(1/6), plus lam * true LJ. At lam=1 this is exactly the LJ energy and gradient.
    Returns (energy, gradient) with an analytic gradient for both terms."""
    x = flat.reshape(N, 3)
    d = x[:, None, :] - x[None, :, :]
    r2 = np.sum(d * d, axis=-1)
    np.fill_diagonal(r2, 1.0)
    r = np.sqrt(r2)
    inv2 = 1.0 / r2
    inv6 = inv2 ** 3
    # true LJ pair energy and dE/dr
    e_lj = 4.0 * (inv6 * inv6 - inv6)
    de_lj = -24.0 * (2.0 * inv6 * inv6 - inv6) / r
    # Gaussian-softened well: -exp(-(r-r0)^2/(2 s^2)), r0=2^(1/6), s=0.4
    r0, s = 2.0 ** (1.0 / 6.0), 0.4
    g = np.exp(-(r - r0) ** 2 / (2.0 * s * s))
    e_g = -g
    de_g = g * (r - r0) / (s * s)
    e_pair = lam * e_lj + (1.0 - lam) * e_g
    de_pair = lam * de_lj + (1.0 - lam) * de_g
    np.fill_diagonal(e_pair, 0.0)
    np.fill_diagonal(de_pair, 0.0)
    energy = 0.5 * np.sum(e_pair)
    # dE/dx_i = sum_j de_pair_ij * (x_i - x_j)/r_ij
    coef = de_pair / r
    grad = np.sum(coef[:, :, None] * d, axis=1)
    return float(energy), grad.ravel()


def _continuation_minimise(x0, stages=(0.0, 0.3, 0.7, 1.0)):
    """Funnel the cluster with a monotone continuation of the softened LJ surrogate, then
    finish with the true LJ (lam=1) analytic-gradient L-BFGS-B minimisation."""
    from scipy.optimize import minimize
    x = x0.ravel().copy()
    for lam in stages:
        res = minimize(_soft_grad, x, args=(lam,), jac=True, method="L-BFGS-B",
                       options={"maxiter": 400, "gtol": 1e-7})
        if np.all(np.isfinite(res.x)):
            x = res.x
    out = x.reshape(N, 3)
    out = out - out.mean(axis=0)
    return out


def _multistart_continuation(rng, n_starts=40):
    """Random starts from fcc / truncated-octahedron perturbations (noise 0.05-0.15), each
    funnelled through the continuation; the best true-LJ energy is kept."""
    bases = [_truncated_octahedron_seed(), _fcc_seed(np.zeros(3)), _decahedral_seed()]
    best, best_e = None, np.inf
    for k in range(n_starts):
        base = bases[k % len(bases)]
        noise = rng.uniform(0.05, 0.15)
        start = base + rng.normal(scale=noise, size=base.shape)
        start = start - start.mean(axis=0)
        try:
            x = _continuation_minimise(start)
        except Exception:
            continue
        if not np.all(np.isfinite(x)) or not _min_sep_ok(x):
            continue
        e = _lj_energy(x)
        if e < best_e:
            best, best_e = x, e
    return best, best_e


class _Step:
    """Basin-hopping step: global jitter or relocation of the least-coordinated atom."""

    def __init__(self, rng):
        self.rng = rng

    def __call__(self, flat):
        x = flat.reshape(N, 3).copy()
        if self.rng.random() < 0.5:
            x += self.rng.normal(scale=0.3, size=x.shape)
        else:
            d2 = np.sum((x[:, None, :] - x[None, :, :]) ** 2, axis=-1)
            i = int(np.argmin(np.sum(d2 < 1.6, axis=1) - 1))
            c = np.delete(x, i, axis=0).mean(axis=0)
            rad = np.max(np.linalg.norm(np.delete(x, i, axis=0) - c, axis=1))
            v = self.rng.normal(size=3)
            x[i] = c + v / np.linalg.norm(v) * (rad + 0.9)
        x -= x.mean(axis=0)
        return x.ravel()


def _decahedral_seed(nn=1.09):
    """Decahedral 38-atom-style template: a pentagonal bipyramid core stacked with
    shell atoms, built from fcc-like rows along five 72-degree sectors, then the 38
    points closest to the centroid are kept (distinct motif family from fcc)."""
    pts = []
    for layer in range(-2, 3):
        for ring in range(0, 3):
            for m in range(5):
                ang = 2.0 * np.pi * m / 5.0
                r = ring * nn
                pts.append([r * np.cos(ang), r * np.sin(ang), layer * nn * 0.82])
                if ring > 0:
                    ang2 = ang + np.pi / 5.0
                    pts.append([0.5 * r * np.cos(ang) + 0.5 * r * np.cos(ang2),
                                0.5 * r * np.sin(ang) + 0.5 * r * np.sin(ang2),
                                layer * nn * 0.82])
    pts.append([0.0, 0.0, 0.0])
    pts = np.unique(np.array(pts, dtype=float), axis=0)
    c = pts.mean(axis=0)
    order = np.argsort(np.sum((pts - c) ** 2, axis=1))
    return pts[order[:N]]


def _swap_surface_interior(x, rng):
    """Motif-crossing move: swap the most-surface atom with the most-interior atom and
    re-centre, rather than a global jitter."""
    x = x.copy()
    d2 = np.sum((x[:, None, :] - x[None, :, :]) ** 2, axis=-1)
    coord = np.sum(d2 < 1.6, axis=1) - 1
    cen = x.mean(axis=0)
    dist = np.linalg.norm(x - cen, axis=1)
    surf = np.where(coord <= np.percentile(coord, 25))[0]
    inner = np.where(coord >= np.percentile(coord, 75))[0]
    if len(surf) and len(inner):
        i = rng.choice(surf)
        j = rng.choice(inner)
        x[i], x[j] = x[j].copy(), x[i].copy()
    x += rng.normal(scale=0.05, size=x.shape)
    return x - x.mean(axis=0)


def _trust_polish(x0, maxiter=150):
    """Local polish with scipy trust-constr on the analytic LJ gradient."""
    from scipy.optimize import minimize

    def fun(flat):
        return _lj_grad(flat)[0]

    def jac(flat):
        return _lj_grad(flat)[1]

    try:
        res = minimize(fun, x0.ravel(), jac=jac, method="trust-constr",
                       options={"maxiter": maxiter, "gtol": 1e-8, "xtol": 1e-10})
        x = res.x.reshape(N, 3)
        if np.all(np.isfinite(x)) and _min_sep_ok(x):
            return x
    except Exception:
        pass
    return x0


def _fcc_surface_moves(x, rng, max_moves=60):
    """Single-atom surface moves on the fcc lattice: pick low-coordination atoms, remove each,
    and place it on a vacant fcc-adjacent site (nearest-neighbour offset from another atom).
    Each candidate is relaxed with analytic-gradient BFGS; improving, separation-safe moves
    are accepted greedily and the move set is then regenerated from the new best."""
    from scipy.optimize import minimize
    nn = 1.09
    best = x.copy()
    best_e = _lj_energy(best)
    # fcc nearest-neighbour vectors (12 directions) scaled to nearest-neighbour distance
    vecs = []
    for a in (-1, 1):
        for b in (-1, 1):
            vecs += [(a, b, 0), (a, 0, b), (0, a, b)]
    vecs = np.array(vecs, dtype=float) / np.sqrt(2.0) * nn
    for _ in range(2):
        d2 = np.sum((best[:, None, :] - best[None, :, :]) ** 2, axis=-1)
        coord = np.sum(d2 < (1.2 * nn) ** 2, axis=1) - 1
        order = np.argsort(coord + 1e-3 * rng.random(N))
        surface = order[: max(4, N // 3)]
        cands = []
        for i in surface:
            anchors = np.delete(best, i, axis=0)
            sites = (anchors[:, None, :] + vecs[None, :, :]).reshape(-1, 3)
            # vacancy: far from every remaining atom; surface: reasonably exposed
            dmin = np.min(np.sqrt(np.sum((sites[:, None, :] - anchors[None, :, :]) ** 2, axis=-1)), axis=1)
            ok = dmin >= 0.9 * nn
            for s in sites[ok][:6]:
                cands.append((i, s))
        rng.shuffle(cands)
        improved = False
        for i, s in cands[:max_moves]:
            trial = best.copy()
            trial[i] = s
            trial -= trial.mean(axis=0)
            try:
                res = minimize(_lj_grad, trial.ravel(), jac=True, method="BFGS",
                               options={"maxiter": 200, "gtol": 1e-6})
                xt = res.x.reshape(N, 3)
            except Exception:
                continue
            if not np.all(np.isfinite(xt)) or not _min_sep_ok(xt):
                continue
            et = _lj_energy(xt)
            if et < best_e - 1e-9:
                best, best_e = xt, et
                improved = True
        if not improved:
            break
    return best, best_e


def _basin_hop(x0, rng, niter):
    from scipy.optimize import basinhopping

    def accept(f_new, x_new, f_old, x_old, **kw):
        return _min_sep_ok(x_new.reshape(N, 3))

    res = basinhopping(
        _lj_grad,
        x0.ravel(),
        niter=niter,
        T=0.8,
        stepsize=0.4,
        take_step=_Step(rng),
        accept_test=accept,
        minimizer_kwargs={"method": "L-BFGS-B", "jac": True},
        seed=int(rng.integers(1 << 31)),
    )
    return res.x.reshape(N, 3), float(res.fun)


def construct():
    """Explicit truncated-octahedron (fcc) seeds relaxed directly with science_chemistry.relax
    compete with fcc-cube multistart seeds; the lowest-energy relaxed structure is then refined
    by scipy basinhopping (analytic LJ gradient, L-BFGS-B, surface-atom relocation steps,
    min-separation acceptance) and polished with science_chemistry.relax."""
    rng = np.random.default_rng(0)
    best, best_e = None, np.inf
    for x in _truncated_octahedron_candidates(rng):
        e = _lj_energy(x)
        if e < best_e:
            best, best_e = x, e
    for s in [0.0, 0.02]:
        seed = _decahedral_seed() + rng.normal(scale=s, size=(N, 3))
        x = _relax_safe(seed)
        if x is not None and _min_sep_ok(x):
            e = _lj_energy(x)
            if e < best_e:
                best, best_e = x, e
    try:
        xc, ec = _multistart_continuation(rng, n_starts=40)
        if xc is not None:
            xr = _relax_safe(xc)
            cand = xr if (xr is not None and _min_sep_ok(xr)) else xc
            ec2 = _lj_energy(cand)
            if ec2 < best_e:
                best, best_e = cand, ec2
    except Exception:
        pass
    for off in [np.zeros(3)] + [rng.normal(scale=0.3, size=3) for _ in range(3)]:
        x = _relax_safe(_fcc_seed(off) + rng.normal(scale=0.02, size=(N, 3)))
        if x is None:
            continue
        e = _lj_energy(x)
        if e < best_e:
            best, best_e = x, e
    if best is None:
        best = _fcc_seed(np.zeros(3))
        best_e = _lj_energy(best)

    try:
        cur = best.copy()
        cur_e = best_e
        for _ in range(60):
            trial = _swap_surface_interior(cur, rng)
            trial = _relax_safe(trial)
            if trial is None or not _min_sep_ok(trial):
                continue
            e = _lj_energy(trial)
            if e < cur_e:
                cur, cur_e = trial, e
        if cur_e < best_e:
            best, best_e = cur, cur_e
    except Exception:
        pass

    try:
        mv, mv_e = _fcc_surface_moves(best, rng, max_moves=60)
        if mv_e < best_e and _min_sep_ok(mv):
            best, best_e = mv, mv_e
    except Exception:
        pass

    try:
        pol = _trust_polish(best, maxiter=150)
        pol = _relax_safe(pol) if pol is not None else None
        if pol is not None and _min_sep_ok(pol):
            e = _lj_energy(pol)
            if e < best_e:
                best, best_e = pol, e
    except Exception:
        pass

    try:
        bh_x, _ = _basin_hop(best, rng, niter=150)
        polished = _relax_safe(bh_x)
        cand = polished if polished is not None else bh_x
        e = _lj_energy(cand)
        if e < best_e and _min_sep_ok(cand):
            best, best_e = cand, e
    except Exception:
        pass
    return best
# EVOLVE-BLOCK-END
