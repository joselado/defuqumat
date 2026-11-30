"""Stage 5, the metal: fcc nickel of benchmarks/ni-noldau-1k.in (ultrasoft, LDA, cold
smearing 0.02 Ry) on an N^3 mesh, the exchange by the force theorem in Ni s, p, d Wannier
functions, then the sum on interpolated meshes and at other widths.

    run_metal.py [--kmesh N] [--fine 12,16,20] [--widths 0.005,0.01,0.04] [--wfine M]

Writes metal_k<N>.json beside itself.
"""
import os
import sys
import time

import numpy as np

import defuqumat
from defuqumat import Calculator
from defuqumat.units import BOHR_TO_ANGSTROM, RY_TO_EV
from defuqumat.workflows.exchange import exchange_from_wannier

from feo5 import HERE, PSEUDO, dump

print("defuqumat from", defuqumat.__file__, flush=True)
args = sys.argv[1:]


def opt(name, default, kind):
    return kind(args[args.index(name) + 1]) if name in args else default


k = opt("--kmesh", 8, int)
fine = [int(x) for x in opt("--fine", "12,16,20", str).split(",") if x]
widths = [float(x) for x in opt("--widths", "0.005,0.01,0.04", str).split(",") if x]
wfine = opt("--wfine", 16, int)
tag = opt("--tag", "", str)
mev = RY_TO_EV * 1e3
out = {"kmesh": k}


def save():
    dump(os.path.join(HERE, f"metal_k{k}{tag}.json"), out)


calc = Calculator.from_keywords(
    lattice="fcc", a=6.48 * BOHR_TO_ANGSTROM, atoms=[("Ni", (0, 0, 0))],
    pseudos={"Ni": "Ni.pz-nd-rrkjus.UPF"}, pseudo_dir=PSEUDO,
    ecut=24.0 * RY_TO_EV, ecutrho=288.0 * RY_TO_EV, kmesh=(k, k, k), spin="collinear",
    smearing=0.02 * RY_TO_EV, smearing_type="marzari-vanderbilt", nbands=16, announce=False,
    qe={"system": {"starting_magnetization(1)": 0.7},
        "electrons": {"conv_thr": 1e-10}})
t0 = time.time()
scf = calc.get_scf()
ef = float(scf.fermi_energy) * RY_TO_EV
out["scf"] = {"energy": float(scf.total_energy), "fermi_eV": ef, "wall": time.time() - t0,
              "magnetization": float(np.asarray(getattr(scf, "total_magnetization", np.nan))),
              "degauss": float(calc.system.degauss), "smearing": calc.system.smearing}
print(out["scf"], flush=True)
save()
lines = ["Ni:s;p;d"]
options = dict(num_bands=16, dis_froz=(ef - 20.0, ef + 2.0), symmetry=False,
               engine_options=dict(num_iter=0, dis_num_iter=0))
t0 = time.time()
sets = [calc.get_wannier(9, lines, spin=s, keep_states=True, **options) for s in (0, 1)]
out["wannier_wall"] = time.time() - t0
loose = dict(max_overlap_distance=None, max_offsite_splitting=None,
             max_occupied_mismatch=np.inf, max_band_distance=None)
common = dict(fermi_energy=float(scf.fermi_energy), degauss=float(calc.system.degauss),
              smearing=calc.system.smearing, **loose)


def shells(r):
    return [(length * BOHR_TO_ANGSTROM, mean * mev, spread * mev, len(rows))
            for length, mean, spread, rows in r.shells()[:4]]


direct = exchange_from_wannier(*sets, **common)
out["direct"] = {"moments": direct.moments, "site_energy_meV": direct.site_energy * mev,
                 "self_term_meV": direct.self_term * mev,
                 "jq0_meV": direct.jq_mesh[0].real * mev, "overlap_distance": direct.overlap_distance,
                 "offsite_splitting": direct.offsite_splitting, "closure": direct.closure,
                 "occupied_mismatch": direct.occupied_mismatch, "shells": shells(direct)}
print("direct", out["direct"], flush=True)
same = exchange_from_wannier(*sets, kmesh=(k, k, k), **common)
out["interpolated_on_the_mesh_minus_direct"] = float(np.abs(same.couplings - direct.couplings).max()
                                                    / np.abs(direct.couplings).max())
print("identity", out["interpolated_on_the_mesh_minus_direct"], flush=True)
save()
out["fine"] = {}
for n in fine:
    t0 = time.time()
    r = exchange_from_wannier(*sets, kmesh=(n, n, n), **common)
    out["fine"][n] = {"shells": shells(r), "fermi_Ry": r.fermi_energy, "moment": r.moments,
                      "wall": time.time() - t0}
    print("fine", n, out["fine"][n], flush=True)
    save()
out["widths"] = {}
for width in widths:
    t0 = time.time()
    r = exchange_from_wannier(*sets, kmesh=(wfine,) * 3, sum_degauss=width, **common)
    out["widths"][width] = {"kmesh": wfine, "shells": shells(r), "moment": r.moments,
                            "wall": time.time() - t0}
    print("width", width, out["widths"][width], flush=True)
    save()
print("done", flush=True)
