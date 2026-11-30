"""Stage 5, the bond vertex on FeO at 4x4x4 (DECISION.md, "The numbers that decide").

    run_bond.py <state b|c> <order af|fm> [--variant recipe|min] [--supercell]

The exchange with vertex='bond' and with vertex='onsite' on the same Wannier sets: J'_12(0),
X_12 at the four q of the chi0 run, the shells, the torque balance (one block, bonds,
remainder) and M_a. --supercell: the mixed second difference of the supercell of the real
hoppings with the bond turn (each Fe turns its onsite block, its Fe-O elements whole and its
Fe-Fe elements half) on a second-shell and a first-shell bond, and the one-block curvature.
Writes bond_<state>_<order>_<variant>.json beside itself.
"""
import sys
import time

import numpy as np

from feo5 import HERE, RECIPE_OPTIONS, dump, projections, seeded
from defuqumat.units import RY_TO_EV
from defuqumat.workflows.exchange import exchange_from_wannier

args = sys.argv[1:]
state, order = args[0], args[1]
variant = args[args.index("--variant") + 1] if "--variant" in args else "recipe"
tag = f"{state}_{order}_{variant}"
mev = RY_TO_EV * 1e3
out = {"state": state, "order": order, "variant": variant}


def save():
    dump(f"{HERE}/bond_{tag}.json", out)


calc, seed = seeded((4, 4, 4), state=state, order=order)
scf = calc.get_scf(starting_ns=seed, max_iterations=300)
ef = float(scf.fermi_energy) * RY_TO_EV
engine = dict(RECIPE_OPTIONS)
symmetry = None
if variant == "min":
    engine.update(num_iter=200, dis_num_iter=400)
    symmetry = False
options = dict(num_bands=24, dis_win=(ef - 15.0, None), dis_froz=(ef - 15.0, ef + 2.0),
               engine_options=engine, symmetry=symmetry)
t0 = time.time()
r = calc.get_exchange(18, projections(True), accept_minimisation=True,
                      max_band_distance=None if variant == "min" else 0.03, **options)
out["wall"] = time.time() - t0
up, down = (calc.get_wannier(18, projections(True), spin=s, keep_states=True, **options)
            for s in (0, 1))
common = dict(fermi_energy=r.fermi_energy, degauss=r.degauss, smearing=r.smearing,
              max_band_distance=None)
import warnings
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    results = {"bond": exchange_from_wannier(up, down, vertex="bond", **common),
               "onsite": exchange_from_wannier(up, down, vertex="onsite", **common)}
out["warnings"] = [str(w.message) for w in caught]
for w in caught:
    print("warning:", str(w.message)[:200], flush=True)
out["band_distance_eV"] = r.band_distance
out["facade_matches"] = float(np.abs(r.couplings - results["bond"].couplings).max() * mev)
qkeys = [tuple(np.round(p, 6)) for p in results["bond"].qpoints]
for name, res in results.items():
    s = res.signs
    x = np.einsum("a,b,qab->qab", s, s, res.jq_mesh) + np.diag(res.self_term)[None]
    balance = res.torque_balance()
    picks = {}
    for q in ((0, 0, 0), (0, 0, 0.25), (0.25, 0.5, 0.75), (0.5, 0.5, 0.5)):
        iq = qkeys.index(tuple(np.round(q, 6)))
        picks[str(q)] = {"X12": complex(x[iq, 0, 1]) * mev,
                         "X11_minus_X11_0": float((x[iq, 0, 0] - x[0, 0, 0]).real * mev)}
    shells = []
    for length, mean, spread, rows in res.shells()[:4]:
        shells.append({"length_A": length * 0.529177210903, "mean_meV": mean * mev,
                       "bonds": [(a, b, list(rr), j * mev) for a, b, rr, _, _, j, _ in rows]})
    out[name] = {"Jprime_12_0_meV": float(res.jq_mesh[0, 0, 1].real * mev),
                 "Jprime_11_0_meV": float(res.jq_mesh[0, 0, 0].real * mev),
                 "X": picks, "shells": shells, "moments": res.moments,
                 "site_energy_meV": res.site_energy * mev, "self_term_meV": res.self_term * mev,
                 "closure": res.closure,
                 "one_block_meV": balance["one_block"] * mev, "bonds_meV": balance["bonds"] * mev,
                 "remainder_meV": balance["remainder"] * mev,
                 "ligand_share_meV": res.model.ligand_share * mev}
    print(name, "ligand share (meV)", res.model.ligand_share * mev, flush=True)
    print(name, {k: out[name][k] for k in ("Jprime_12_0_meV", "Jprime_11_0_meV", "one_block_meV",
                                             "bonds_meV", "remainder_meV")}, flush=True)
    print(name, "X", picks, flush=True)
    for sh in shells[:2]:
        print(name, round(sh["length_A"], 3), [(b[0], b[1], round(b[3], 3)) for b in sh["bonds"]],
              flush=True)
save()

if "--supercell" in args:
    from defuqumat.scf.occupations import w1gauss, wgauss

    res = results["bond"]
    nk, nw = len(up.kpoints), 18
    div = np.asarray(up.divisions)
    grid = np.rint(up.kpoints * div).astype(int) % div
    index = {tuple(g): i for i, g in enumerate(grid)}
    n = nk * nw
    hsc = np.zeros((2, n, n), dtype=complex)
    for s_, w in enumerate((up, down)):
        for rv, deg, mm in zip(w.rvectors, w.degeneracy, w.hoppings):
            for i1, g1 in enumerate(grid):
                i2 = index[tuple((g1 + rv) % div)]
                hsc[s_, i1 * nw:(i1 + 1) * nw, i2 * nw:(i2 + 1) * nw] += mm / deg
    atoms = np.asarray(up.function_atoms)
    sitemask = np.tile(np.isin(atoms, (2, 3)), nk)
    weight = np.where(sitemask, 0.5, 1.0)
    bmat = 0.5 * (hsc[0] - hsc[1])
    sigma, count = res.degauss, res.nelec * nk

    def energy(levels):
        e = np.sort(levels)
        lo, hi = e[0] - 30 * sigma, e[-1] + 30 * sigma
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if np.asarray(wgauss((mid - e) / sigma, 0)).sum() > count else (mid, hi)
        mu = 0.5 * (lo + hi)
        xx = (mu - e) / sigma
        return float(np.sum(np.asarray(wgauss(xx, 0)) * e) + sigma * np.sum(np.asarray(w1gauss(xx, 0))))

    def site(atom, cell):
        return np.array([index[tuple(np.asarray(cell) % div)] * nw + m
                         for m in np.flatnonzero(atoms == atom)])

    def part(idx):
        v = np.zeros_like(bmat)
        v[idx, :] += bmat[idx, :] * weight[None, :]
        v[:, idx] += weight[:, None] * bmat[:, idx]
        return v

    def turned(sites, angles):
        full = np.zeros((2 * n, 2 * n), dtype=complex)
        full[:n, :n], full[n:, n:] = hsc[0], hsc[1]
        for idx, t in zip(sites, angles):
            v = part(idx)
            full[:n, :n] += (np.cos(t) - 1.0) * v
            full[n:, n:] -= (np.cos(t) - 1.0) * v
            full[:n, n:] += np.sin(t) * v
            full[n:, :n] += np.sin(t) * v
        return full

    eu0, cu0 = np.linalg.eigh(hsc[0])
    ed0, cd0 = np.linalg.eigh(hsc[1])
    allv = np.sort(np.concatenate([eu0, ed0]))
    lo, hi = allv[0] - 30 * sigma, allv[-1] + 30 * sigma
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if np.asarray(wgauss((mid - allv) / sigma, 0)).sum() > count else (mid, hi)
    mu0 = 0.5 * (lo + hi)
    fu0 = np.asarray(wgauss((mu0 - eu0) / sigma, 0))
    fd0 = np.asarray(wgauss((mu0 - ed0) / sigma, 0))

    def sign(idx):
        return float(np.sign((np.einsum("in,n,in->", cu0[idx].conj(), fu0, cu0[idx])
                              - np.einsum("in,n,in->", cd0[idx].conj(), fd0, cd0[idx])).real))

    checks = []
    for a, b, cell in ((2, 3, (2, 0, 0)), (2, 2, (3, 0, 1))):    # J_2 across, J_1 on one sublattice
        s1, s2 = sign(site(a, (0, 0, 0))), sign(site(b, cell))
        values = []
        for theta in (0.04, 0.02):
            e = {(p, q): energy(np.linalg.eigvalsh(turned([site(a, (0, 0, 0)), site(b, cell)],
                                                           [p * theta, q * theta])))
                 for p in (1, -1) for q in (1, -1)}
            values.append(-s1 * s2 * (e[1, 1] - e[1, -1] - e[-1, 1] + e[-1, -1]) / (4 * theta ** 2))
        richardson = (4 * values[1] - values[0]) / 3
        ir = [tuple(g) for g in res.grid].index(cell)
        module = res.couplings[ir, res.sites.index(a), res.sites.index(b)]
        checks.append({"pair": (a, b, list(cell)), "differences_meV": [v * mev for v in values],
                       "richardson_meV": richardson * mev, "module_meV": module * mev,
                       "difference_meV": (richardson - module) * mev, "signs": (s1, s2)})
        print("supercell", checks[-1], flush=True)
    e0 = energy(np.linalg.eigvalsh(turned([], [])))
    curv = []
    for theta in (0.04, 0.02):
        curv.append(2 * (energy(np.linalg.eigvalsh(turned([site(2, (0, 0, 0))], [theta]))) - e0)
                    / theta ** 2 * mev)
    out["supercell"] = {"bonds": checks, "one_block": curv,
                        "one_block_richardson": (4 * curv[1] - curv[0]) / 3,
                        "one_block_module": float(res.torque_balance()["one_block"][0] * mev)}
    print("one block", out["supercell"], flush=True)
    save()
print("done", flush=True)
