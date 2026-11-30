"""Stage 8a, the A/B: a relaxation of the ordered FeO state m, master against P214.

FeO at 2x2x2 under nosym. State m (eg'+ on Fe1, a1g on Fe2) has an O force of
4.6e-3 Ry/bohr, so a relaxation moves. Two flows, each run on master
(``cd10de4c``, whose ``defuqumat/`` is master's) and on this branch:

* ``cached``: ``get_scf(starting_ns=seed)`` and then ``get_relax(nstep=3)``.
* ``seeded``: ``get_relax(nstep=3, starting_ns=seed)``.

Each step's converged ns is read through ``on_step`` (both codes have it), in
the trigonal basis of Stage 1.0, with the distance from the previous step's
ns. Usage: relax_ab.py cached|seeded tag
"""
import sys
import time

import numpy as np

import defuqumat
from stage8_common import HERE, feo, load_orbitals, seed_per_iron, save_json, trigonal_report

flow, tag = sys.argv[1], sys.argv[2]
orb = load_orbitals()
calc = feo()
seed = seed_per_iron(calc, [orb["egp"], orb["a1g"]])
records = []
previous = [None]


def on_step(step, result, forces):
    ns = np.asarray(result.ns)
    tri = trigonal_report(ns, orb)
    moved = (None if previous[0] is None else
             [float(np.linalg.norm(ns[:, s] - previous[0][:, s])) for s in range(ns.shape[1])])
    previous[0] = ns
    rec = {"index": step.index, "energy": float(result.total_energy),
           "iterations": int(result.iterations), "max_force": float(step.max_force),
           "a1g_occ": [t["a1g_occ"] for t in tri],
           "a1g_E": [t["norm_block_a1g_E"] for t in tri],
           "ns_moved_from_previous_step": moved,
           "ns_distance_from_start": getattr(step, "ns_distance_from_start", "absent"),
           "wall": time.time() - t0}
    records.append(rec)
    print(f"step {step.index}: E = {rec['energy']:.9f} Ry, {rec['iterations']} it, "
          f"max|F| {rec['max_force']:.2e}, a1g occ {np.round(rec['a1g_occ'], 4).tolist()}, "
          f"|a1g-E| {np.round(rec['a1g_E'], 4).tolist()}, moved {moved}, "
          f"wall {rec['wall']:.0f} s", flush=True)


t0 = time.time()
if flow == "cached":
    scf = calc.get_scf(starting_ns=seed, max_iterations=300)
    print(f"seeded SCF: E = {scf.total_energy:.9f} Ry, {scf.iterations} it", flush=True)
    relax = calc.get_relax(nstep=3, on_step=on_step, max_iterations=300)
else:
    relax = calc.get_relax(nstep=3, on_step=on_step, max_iterations=300,
                           starting_ns=seed)
save_json(f"{HERE}/relax_ab_{flow}_{tag}.json",
          {"flow": flow, "tag": tag, "code": defuqumat.__file__, "steps": records})
