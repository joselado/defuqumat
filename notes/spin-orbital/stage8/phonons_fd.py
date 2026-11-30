"""Stage 8b: phonons at Gamma by finite displacements, against the linear response.

``si`` and ``alas``: the two-atom cells (norm-conserving LDA, 16 Ry, 4x4x4,
conv_thr 1e-12). On the ``nosym`` cell the linear response and the finite
route share the k-set and the FFT grid; on the symmetric cell the finite
route displaces one atom per orbit on its own ``nosym`` twin and the linear
response runs on the wedge. AlAs is polar: the finite route gives the analytic
part, which is what ``dynamical_matrix`` returns at Gamma (no LO-TO term).

``feo-b`` and ``feo-c``: FeO at 2x2x2, U = 4.3 eV, the a1g state b under its
12 operations and the ordered state c under the 4 of its seed group.
Usage: phonons_fd.py si|alas|feo-b|feo-c
"""
import sys
import time

import numpy as np

from stage8_common import HERE, STAGE1, feo, load_orbitals, seed_per_iron, save_json
from defuqumat import Calculator

which = sys.argv[1]
PSEUDO = HERE + "/../../../tests/data/pseudo"
out = {"cell": which}


def cell(species, nosym):
    pseudos = {"Si": "Si.pz-vbc.UPF", "Al": "Al.pz-vbc.UPF", "As": "As.pz-bhs.UPF"}
    a = 5.43 if species[0] == "Si" else 5.596
    electrons = {"conv_thr": 1e-12}
    return Calculator.from_keywords(
        lattice="fcc", a=a, atoms=[(species[0], (0, 0, 0)), (species[1], (0.25, 0.25, 0.25))],
        pseudos={s: pseudos[s] for s in set(species)}, pseudo_dir=PSEUDO,
        ecut=16.0 * 13.605693122994, kmesh=(4, 4, 4),
        qe={"system": {"nosym": True}, "electrons": electrons} if nosym
        else {"electrons": electrons})


def show(name, phonons, extra=""):
    print(f"{name}: {np.round(phonons.frequencies, 4).tolist()} cm^-1, asymmetry "
          f"{phonons.asymmetry:.2e}{extra}", flush=True)
    out[name] = {"frequencies": np.asarray(phonons.frequencies).tolist(),
                 "matrix": np.asarray(phonons.matrix).tolist(),
                 "asymmetry": float(phonons.asymmetry)}


def finite(calc, name, **options):
    t = time.time()
    phonons = calc.get_phonons(method="finite", **options)
    wall = time.time() - t
    runs = phonons.runs
    show(name, phonons, f", {len(runs)} runs, {sum(r.iterations for r in runs)} SCF "
         f"iterations, centre |F| {np.abs(phonons.centre_forces).max():.2e}, "
         f"nks {phonons.nks}, {wall:.0f} s")
    out[name].update(wall=wall, runs=len(runs), displaced=list(phonons.displaced_atoms),
                     ns_distance=[r.ns_distance for r in runs],
                     iterations=[r.iterations for r in runs],
                     centre_forces=np.asarray(phonons.centre_forces).tolist())
    return phonons


if which in ("si", "alas"):
    species = ("Si", "Si") if which == "si" else ("Al", "As")
    for nosym in (True, False):
        calc = cell(species, nosym)
        t = time.time()
        calc.get_scf()
        tag = "nosym" if nosym else "sym"
        print(f"--- {which} {tag}: SCF {time.time() - t:.0f} s, nks "
              f"{len(np.asarray(calc.system.kpoints.weights))}", flush=True)
        t = time.time()
        lr = calc.get_phonons()
        show(f"{tag}-linear", lr, f", {time.time() - t:.0f} s")
        out[f"{tag}-linear"]["wall"] = time.time() - t
        steps = (0.02, 0.01) if nosym else (0.02,)
        for h in steps:
            fd = finite(calc, f"{tag}-finite-{h}", displacement=h)
            d = np.abs(np.asarray(fd.matrix) - np.asarray(lr.matrix)).max()
            print(f"   max|Phi_finite - Phi_linear| = {d:.2e} Ry/bohr^2, frequencies "
                  f"{np.round(np.asarray(fd.frequencies) - np.asarray(lr.frequencies), 4).tolist()}",
                  flush=True)
            out[f"{tag}-finite-{h}"]["vs_linear"] = float(d)
        save_json(f"{HERE}/phonons_{which}.json", out)
else:
    from defuqumat.hubbard.orbitals import seed_operations
    orb = load_orbitals()
    state = which.split("-")[1]
    base = feo(nosym=False)
    start = np.load(f"{STAGE1}/four_k2_{state}.npz")["ns"]
    vector = orb["a1g"] if state == "b" else orb["egp"]
    seed = seed_per_iron(base, [vector, vector])
    calc = base.with_seed_group(seed)
    print(f"--- FeO {state}: {calc.calculation.symmetries.nsym} operations, nks "
          f"{len(np.asarray(calc.system.kpoints.weights))}", flush=True)
    t = time.time()
    scf = calc.get_scf(starting_ns=start, conv_thr=1e-11, max_iterations=300)
    print(f"SCF: E = {scf.total_energy:.10f} Ry, {scf.iterations} it, "
          f"{time.time() - t:.0f} s", flush=True)
    fd = finite(calc, f"feo-{state}", displacement=0.02, max_ns_distance=0.5,
                max_iterations=300)
    print(f"   ns distances: {np.round([r.ns_distance for r in fd.runs], 5).tolist()}",
          flush=True)
    print(f"   iterations: {[r.iterations for r in fd.runs]}", flush=True)
    vec = np.asarray(fd.eigenvectors)
    print(f"   eigenvectors (columns, mass-weighted):\n{np.round(vec, 3)}", flush=True)
    out[f"feo-{state}"]["energy"] = float(scf.total_energy)
    out[f"feo-{state}"]["eigenvectors"] = vec.tolist()
    save_json(f"{HERE}/phonons_{which}.json", out)
