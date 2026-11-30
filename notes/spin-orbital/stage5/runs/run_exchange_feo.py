"""Stage 5 on FeO: the exchange of one state by the force theorem, with every acceptance
number measured (the bounds are lifted, so that a basis that would be refused still reports).

    run_exchange_feo.py <state b|c> <order af|fm> [--kmesh N] [--variant recipe|min|dp05]
                        [--supercell] [--identity] [--kfine N]

recipe: Fe s+d and O p, sites as given, guiding centres, projection only, frozen to E_F + 2
eV (the Stage 4 recipe after its review). min: the same minimised (num_iter 200,
dis_num_iter 400) without the site symmetry. dp05: Fe d and O p frozen to E_F + 0.5 eV.
--supercell: the mixed second difference of the Born-von Karman supercell built from the
real hoppings, on the first two Fe-Fe shells. --identity: the overlap of one channel with
itself solved at two thresholds (the augmented S). --kfine N: also the sum on an
interpolated N^3 mesh.
Writes exchange_<state>_<order>_k<N>_<variant>.json beside itself.
"""
import sys
import time
import traceback

import numpy as np

from feo5 import HERE, RECIPE_OPTIONS, dump, projections, seeded
from defuqumat.units import RY_TO_EV

args = sys.argv[1:]
state, order = args[0], args[1]


def opt(name, default, kind):
    return kind(args[args.index(name) + 1]) if name in args else default


k = opt("--kmesh", 4, int)
variant = opt("--variant", "recipe", str)
kfine = opt("--kfine", 0, int)
tag = f"{state}_{order}_k{k}_{variant}"
out = {"state": state, "order": order, "kmesh": k, "variant": variant}


def save():
    dump(f"{HERE}/exchange_{tag}.json", out)


calc, seed = seeded((k,) * 3, state=state, order=order)
t0 = time.time()
scf = calc.get_scf(starting_ns=seed, max_iterations=300)
ef = float(scf.fermi_energy) * RY_TO_EV
out["scf"] = {"energy": float(scf.total_energy), "converged": bool(scf.converged),
              "iterations": int(scf.iterations), "fermi_eV": ef, "wall": time.time() - t0,
              "nsym": int(calc.system.symmetry_group(nosym=calc.system.nosym).nsym)}
print(out["scf"], flush=True)
save()

fe_s = variant != "dp05"
nw = 18 if fe_s else 16
froz = 0.5 if variant == "dp05" else 2.0
engine = dict(RECIPE_OPTIONS)
symmetry = None
if variant == "min":
    engine.update(num_iter=200, dis_num_iter=400)
    symmetry = False
lines = projections(fe_s)
options = dict(num_bands=24, dis_win=(ef - 15.0, None), dis_froz=(ef - 15.0, ef + froz),
               engine_options=engine, symmetry=symmetry)
out["wannier"] = {"projections": lines, "num_wann": nw, **{k_: v for k_, v in options.items()
                                                          if k_ != "dis_win"}}
loose = dict(max_band_distance=np.inf, max_overlap_distance=np.inf,
             max_offsite_splitting=np.inf, max_occupied_mismatch=np.inf)
t0 = time.time()
r = calc.get_exchange(nw, lines, band_check_points=12, **options, **loose)
out["exchange_wall"] = time.time() - t0
mev = RY_TO_EV * 1e3
lt = r.luttinger_tisza()
out["result"] = {
    "sites": r.sites, "signs": r.signs, "moments": r.moments, "site_energy_mRy": r.site_energy * 1e3,
    "self_term_meV": r.self_term * mev, "imaginary_meV": r.imaginary * mev,
    "band_distance_eV": r.band_distance, "occupied_mismatch_Ry": r.occupied_mismatch,
    "overlap_distance": r.overlap_distance,
    "overlap_diagonal": r.overlap_functions["diagonal"], "overlap_leak": r.overlap_functions["leak"],
    "offsite_splitting": r.offsite_splitting, "closure": r.closure, "ligands": r.ligands,
    "nelec": r.nelec, "fermi_Ry": r.fermi_energy,
    "shells": [{"length_A": length * 0.529177210903, "mean_meV": mean * mev, "spread_meV": spread * mev,
                "bonds": [(a, b, list(rr), j * mev, folded) for a, b, rr, _, _, j, folded in rows]}
               for length, mean, spread, rows in r.shells()[:6]],
    "luttinger_tisza": {"q": lt.q, "value_meV": lt.value * mev, "is_exact": lt.is_exact, "spread": lt.spread, "vector": lt.vector,
                        "reference_meV": lt.reference * mev},
    "jq_mesh_meV": r.jq_mesh.real * mev,
}
print({key: out["result"][key] for key in ("moments", "band_distance_eV", "occupied_mismatch_Ry",
                                            "overlap_distance", "offsite_splitting", "closure")},
      flush=True)
for shell in out["result"]["shells"][:4]:
    print(shell, flush=True)
save()

if "--supercell" in args or "--identity" in args or kfine:
    from defuqumat.workflows.exchange import exchange_from_wannier, spin_overlap

    sets = [calc.get_wannier(nw, lines, spin=s, keep_states=True, **options) for s in (0, 1)]
    if "--identity" in args:
        again = calc.get_wannier(nw, lines, spin=0, keep_states=True, conv_thr=1e-7, **options)
        s = spin_overlap(sets[0], again)
        eye = np.zeros_like(s)
        eye[0] = np.eye(nw)
        out["identity_overlap"] = float(np.abs(s - eye).max())
        print("identity", out["identity_overlap"], flush=True)
        save()
    if kfine:
        t0 = time.time()
        fine = exchange_from_wannier(*sets, fermi_energy=r.fermi_energy, degauss=r.degauss,
                                     smearing=r.smearing, kmesh=(kfine,) * 3,
                                     max_band_distance=None, **{
                                         key: v for key, v in loose.items()
                                         if key != "max_band_distance"})
        out[f"kfine_{kfine}"] = {
            "wall": time.time() - t0,
            "shells": [{"length_A": length * 0.529177210903, "mean_meV": mean * mev,
                        "spread_meV": spread * mev}
                       for length, mean, spread, rows in fine.shells()[:6]]}
        print("kfine", out[f"kfine_{kfine}"], flush=True)
        save()
    if "--supercell" in args:
        from defuqumat.scf.occupations import w1gauss, wgauss

        up, down = sets
        nk = len(up.kpoints)
        div = np.asarray(up.divisions)
        grid = np.rint(up.kpoints * div).astype(int) % div
        index = {tuple(g): i for i, g in enumerate(grid)}
        n = nk * nw
        hsc = np.zeros((2, n, n), dtype=complex)
        for s_, w in enumerate((up, down)):
            for rv, deg, m in zip(w.rvectors, w.degeneracy, w.hoppings):
                for i1, g1 in enumerate(grid):
                    i2 = index[tuple((g1 + rv) % div)]
                    hsc[s_, i1 * nw:(i1 + 1) * nw, i2 * nw:(i2 + 1) * nw] += m / deg
        atoms = np.asarray(up.function_atoms)
        cells = np.asarray(up.function_cells)
        sigma = r.degauss
        count = r.nelec * nk

        def site(atom, cell):
            fs = np.flatnonzero(atoms == atom)
            return np.array([index[tuple((np.asarray(cell) - cells[m]) % div)] * nw + m for m in fs])

        def energy(levels):
            e = np.sort(levels)
            lo, hi = e[0] - 30 * sigma, e[-1] + 30 * sigma
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                if np.asarray(wgauss((mid - e) / sigma, 0)).sum() > count:
                    hi = mid
                else:
                    lo = mid
            mu = 0.5 * (lo + hi)
            x = (mu - e) / sigma
            return float(np.sum(np.asarray(wgauss(x, 0)) * e) + sigma * np.sum(np.asarray(w1gauss(x, 0))))

        def turned(sites_, angles):
            full = np.zeros((2 * n, 2 * n), dtype=complex)
            full[:n, :n], full[n:, n:] = hsc[0], hsc[1]
            for idx, t in zip(sites_, angles):
                b = 0.5 * (hsc[0][np.ix_(idx, idx)] - hsc[1][np.ix_(idx, idx)])
                full[np.ix_(idx, idx)] += (np.cos(t) - 1.0) * b
                full[np.ix_(n + idx, n + idx)] -= (np.cos(t) - 1.0) * b
                full[np.ix_(idx, n + idx)] += np.sin(t) * b
                full[np.ix_(n + idx, idx)] += np.sin(t) * b
            return full

        # the sign of each moment from the unturned supercell
        e0u, c0u = np.linalg.eigh(hsc[0])
        e0d, c0d = np.linalg.eigh(hsc[1])
        e_all = np.sort(np.concatenate([e0u, e0d]))
        lo, hi = e_all[0] - 30 * sigma, e_all[-1] + 30 * sigma
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if np.asarray(wgauss((mid - e_all) / sigma, 0)).sum() > count:
                hi = mid
            else:
                lo = mid
        mu0 = 0.5 * (lo + hi)
        fu0 = np.asarray(wgauss((mu0 - e0u) / sigma, 0))
        fd0 = np.asarray(wgauss((mu0 - e0d) / sigma, 0))

        def sign(idx):
            m = (np.einsum("in,n,in->", c0u[idx].conj(), fu0, c0u[idx])
                 - np.einsum("in,n,in->", c0d[idx].conj(), fd0, c0d[idx])).real
            return float(np.sign(m)), float(m)

        checks = []
        picked = [rows[0] for _, _, _, rows in r.shells()[:2]]
        for a, b, rr, _, _, j_bond, folded in picked:
            ia, ib = r.sites.index(a), r.sites.index(b)
            cell = np.asarray(rr) % div
            ir = [tuple(g) for g in r.grid].index(tuple(cell))
            j_cell = float(r.couplings[ir, ia, ib])
            s1, m1 = sign(site(a, (0, 0, 0)))
            s2, m2 = sign(site(b, cell))
            values = []
            for theta in (0.08, 0.04, 0.02):
                t1 = time.time()
                e = {(p, q): energy(np.linalg.eigvalsh(turned([site(a, (0, 0, 0)), site(b, cell)],
                                                               [p * theta, q * theta])))
                     for p in (1, -1) for q in (1, -1)}
                d = (e[1, 1] - e[1, -1] - e[-1, 1] + e[-1, -1]) / (4 * theta ** 2)
                values.append(-s1 * s2 * d)
                print("supercell", a, b, rr, theta, values[-1] * mev, "meV", time.time() - t1, flush=True)
            richardson = (4 * values[2] - values[1]) / 3
            checks.append({"pair": (a, b, list(rr)), "bvk_cell": cell, "module_meV": j_cell * mev,
                           "bond_meV": j_bond * mev, "folded": folded,
                           "differences_meV": [v * mev for v in values],
                           "richardson_meV": richardson * mev, "moments_supercell": (m1, m2),
                           "signs_supercell": (s1, s2)})
            out["supercell"] = checks
            save()
print("done", flush=True)
save()
