"""Stage 5 on FeO, the a1g state at 4x4x4: the checks that run at the default bounds, and the
closure in meV.

1. The recipe with every default bound: it must pass. The d + p basis frozen to E_F + 0.5 eV
   with the defaults: it must raise ExchangeBasisError naming eta_2.
2. The overlap of one channel solved at two thresholds (the augmented S, through
   PlaneWaveStates.overlaps).
3. The closure parts in meV beside sum_b J'_ab(0), the part between atoms split by the kind of
   pair (Fe with its own images, Fe-Fe across, Fe-O, O-O and O with its images), and the
   single-site curvature: turning one Fe block alone in the supercell of the real hoppings,
   d2E/dtheta2 against -M_a - X_aa(R = 0) of the model and against sum_j J_ij s_i s_j of
   the bonds.

Writes checks_b_af_k4.json beside itself.
"""
import time

import numpy as np

from feo5 import HERE, RECIPE_OPTIONS, dump, projections, seeded
from defuqumat.units import RY_TO_EV
from defuqumat.wannier.exchange import _pair_kernel
from defuqumat.workflows.exchange import ExchangeBasisError, spin_overlap

mev = RY_TO_EV * 1e3
out = {}


def save():
    dump(f"{HERE}/checks_b_af_k4.json", out)


calc, seed = seeded((4, 4, 4), state="b", order="af")
scf = calc.get_scf(starting_ns=seed, max_iterations=300)
ef = float(scf.fermi_energy) * RY_TO_EV
base = dict(num_bands=24, dis_win=(ef - 15.0, None), engine_options=dict(RECIPE_OPTIONS))

t0 = time.time()
r = calc.get_exchange(18, projections(True), dis_froz=(ef - 15.0, ef + 2.0), **base)
out["defaults"] = {"passed": True, "bounds": r.bounds, "band_distance_eV": r.band_distance,
                   "J2_meV": r.shells()[1][1] * mev, "wall": time.time() - t0}
print("defaults", out["defaults"], flush=True)
try:
    calc.get_exchange(16, projections(False), dis_froz=(ef - 15.0, ef + 0.5), **base)
    out["dp05_defaults"] = "not refused"
except ExchangeBasisError as error:
    out["dp05_defaults"] = str(error)
print("dp05", out["dp05_defaults"], flush=True)
save()

options = dict(dis_froz=(ef - 15.0, ef + 2.0), **base)
up, down = (calc.get_wannier(18, projections(True), spin=s, keep_states=True, **options)
            for s in (0, 1))
again = calc.get_wannier(18, projections(True), spin=0, keep_states=True, conv_thr=1e-7, **options)
s = spin_overlap(up, again)
eye = np.zeros_like(s)
eye[0] = np.eye(18)
out["identity_overlap"] = float(np.abs(s - eye).max())
print("identity", out["identity_overlap"], flush=True)

# The closure in meV, and the part between atoms by the kind of pair.
model = r.model
m = -model.site_energy * mev                       # -M_a, meV
sites = r.sites
out["closure_meV"] = {"minus_M": m, "parts": model.closure * mev,
                      "self": r.self_term * mev,
                      "sum_b_signed_Jprime_0": (np.einsum("ab,b->a", r.jq_mesh[0].real, r.signs)
                                                * r.signs) * mev}
cu, cd = model.eigenvectors
eu, ed = model.eigenvalues
fu, fd = model.occupations
h = [np.einsum("kin,kn,kjn->kij", c, e, c.conj()) for c, e in ((cu, eu), (cd, ed))]
split = h[0] - h[1]
atoms = np.asarray(up.function_atoms)
onsite_mean = split.mean(axis=0)
f = _pair_kernel(eu, ed, fu, fd, model.fermi_energy, model.degauss, model.ngauss)
nk = len(eu)
kinds = {"Fe-own-images": lambda a, b: a == b and a in (2, 3),
         "Fe-Fe-across": lambda a, b: a != b and a in (2, 3) and b in (2, 3),
         "Fe-O": lambda a, b: (a in (2, 3)) != (b in (2, 3)),
         "O-O-across": lambda a, b: a != b and a in (0, 1) and b in (0, 1),
         "O-own-images": lambda a, b: a == b and a in (0, 1)}
parts = {}
for name, rule in kinds.items():
    mask = np.array([[rule(int(a), int(b)) for b in atoms] for a in atoms])
    op = np.where(mask[None], split, 0.0)
    same = (atoms[:, None] == atoms[None, :]) & mask
    op = op - np.where(same, onsite_mean, 0.0)[None]          # the R = 0 onsite block out
    top = np.einsum("kin,kij,kjm->knm", cu.conj(), op, cd)
    values = []
    for b, d in zip(model.blocks, model.deltas):
        t = np.einsum("kin,ij,kjm->knm", cu[:, b, :].conj(), d, cd[:, b, :])
        values.append(float((-0.5 / nk * np.einsum("knm,knm,knm->", f, t, top.conj())).real) * mev)
    parts[name] = values
out["closure_meV"]["between_by_pair"] = parts
out["closure_meV"]["between_sum_of_pairs"] = np.sum(list(parts.values()), axis=0)
print("closure", out["closure_meV"], flush=True)
save()

# The single-site curvature on the supercell of the real hoppings.
from defuqumat.scf.occupations import w1gauss, wgauss  # noqa: E402

div = np.asarray(up.divisions)
grid = np.rint(up.kpoints * div).astype(int) % div
index = {tuple(g): i for i, g in enumerate(grid)}
nw = 18
n = nk * nw
hsc = np.zeros((2, n, n), dtype=complex)
for s_, w in enumerate((up, down)):
    for rv, deg, mm in zip(w.rvectors, w.degeneracy, w.hoppings):
        for i1, g1 in enumerate(grid):
            i2 = index[tuple((g1 + rv) % div)]
            hsc[s_, i1 * nw:(i1 + 1) * nw, i2 * nw:(i2 + 1) * nw] += mm / deg
sigma, count = r.degauss, r.nelec * nk


def energy(levels):
    e = np.sort(levels)
    lo, hi = e[0] - 30 * sigma, e[-1] + 30 * sigma
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if np.asarray(wgauss((mid - e) / sigma, 0)).sum() > count else (mid, hi)
    mu = 0.5 * (lo + hi)
    x = (mu - e) / sigma
    return float(np.sum(np.asarray(wgauss(x, 0)) * e) + sigma * np.sum(np.asarray(w1gauss(x, 0))))


idx = np.flatnonzero(atoms == 2)                     # Fe1 in the home cell


def turned(t):
    full = np.zeros((2 * n, 2 * n), dtype=complex)
    full[:n, :n], full[n:, n:] = hsc[0], hsc[1]
    b = 0.5 * (hsc[0][np.ix_(idx, idx)] - hsc[1][np.ix_(idx, idx)])
    full[np.ix_(idx, idx)] += (np.cos(t) - 1.0) * b
    full[np.ix_(n + idx, n + idx)] -= (np.cos(t) - 1.0) * b
    full[np.ix_(idx, n + idx)] += np.sin(t) * b
    full[np.ix_(n + idx, idx)] += np.sin(t) * b
    return full


e0 = energy(np.linalg.eigvalsh(turned(0.0)))
curv = []
for theta in (0.08, 0.04, 0.02):
    e1 = energy(np.linalg.eigvalsh(turned(theta)))
    curv.append(2 * (e1 - e0) / theta ** 2 * mev)    # E(t) = E(-t) by the symmetry of the turn
    print("single site", theta, curv[-1], flush=True)
ia = sites.index(2)
out["single_site_meV"] = {
    "supercell": curv, "richardson": (4 * curv[2] - curv[1]) / 3,
    "model_minus_M_minus_Xaa0": float(m[ia] - r.self_term[ia] * mev),
    "bonds_sum_J_s_s": float(out["closure_meV"]["sum_b_signed_Jprime_0"][ia])}
print("single site", out["single_site_meV"], flush=True)
save()
print("done", flush=True)
