"""Stage 8a, probe: which force does each orbital state of FeO allow, and is it there.

Part 1 (no SCF): the site groups of the seeds b (a1g on both irons), c (eg'+ on
both) and m (eg'+ on Fe1, a1g on Fe2), from ``seed_operations`` on the cell
with symmetry, and the rank of the allowed force space per atom.
Part 2: the converged states at 2x2x2 under nosym, conv_thr 1e-10, and the
autodiff forces in the trigonal frame. b and c start from the Stage 1.0 ns, m
from its raw seed. Usage: probe_forces.py [labels...]
"""
import sys
import time

import numpy as np

from stage8_common import (HERE, STAGE1, feo, load_orbitals, seed_per_iron,
                           allowed_force_space, frame_report, save_json,
                           trigonal_report)
from defuqumat.hubbard.orbitals import seed_operations

labels = sys.argv[1:] or ["b", "c", "m"]
orb = load_orbitals()
vectors = {"b": [orb["a1g"], orb["a1g"]], "c": [orb["egp"], orb["egp"]],
           "m": [orb["egp"], orb["a1g"]]}

calc_sym = feo(nosym=False)
full, nfull = allowed_force_space(calc_sym)
print("full group:", nfull, "operations; allowed force rank per atom",
      [int(round(np.trace(p))) for p in full], flush=True)
for label in ("b", "c", "m"):
    seed = seed_per_iron(calc_sym, vectors[label])
    keys = seed_operations(calc_sym.calculation, seed)
    kept, nkept = allowed_force_space(calc_sym, keys)
    ranks = [int(round(np.trace(p))) for p in kept]
    print(f"seed {label}: {nkept} operations kept; allowed force rank per atom {ranks}",
          flush=True)
    for a, (pk, pf) in enumerate(zip(kept, full)):
        new = pk - pf
        w, v = np.linalg.eigh(0.5 * (new + new.T))
        for wi, vi in zip(w, v.T):
            if wi > 0.5:
                vi = vi * np.sign(vi[np.argmax(np.abs(vi))])
                print(f"   atom {a}: allowed by the seed, not by the full group: "
                      f"{np.round(vi * np.sqrt(6), 4)}/sqrt6", flush=True)

out = {}
for label in labels:
    calc = feo()
    if label in ("b", "c"):
        start = np.load(f"{STAGE1}/four_k2_{label}.npz")["ns"]
    else:
        start = seed_per_iron(calc, vectors[label])
    t0 = time.time()
    result = calc.get_scf(starting_ns=start, conv_thr=1e-10, max_iterations=300)
    forces = np.asarray(calc.get_forces().forces)
    wall = time.time() - t0
    rec = {"energy_Ry": float(result.total_energy), "iterations": int(result.iterations),
           "converged": bool(result.converged), "wall_s": wall,
           "forces": forces.tolist(), "frame": frame_report(forces),
           "distance": {int(k): float(v) for k, v in
                        (result.ns_distance_from_start or {}).items()},
           "trigonal": trigonal_report(np.asarray(result.ns), orb)}
    out[label] = rec
    np.save(f"{HERE}/probe_ns_{label}.npy", np.asarray(result.ns))
    print(f"=== {label}: E = {rec['energy_Ry']:.9f} Ry, {rec['iterations']} it, "
          f"converged {rec['converged']}, wall {wall:.0f} s, distance {rec['distance']}",
          flush=True)
    for a in range(4):
        print(f"   atom {a}: F = {np.array2string(forces[a], precision=8)}   "
              + "  ".join(f"{n} {rec['frame'][n][a]:+.3e}" for n in rec["frame"]),
              flush=True)
    for t in rec["trigonal"]:
        print(f"   slot {t['slot']}: a1g {t['a1g_occ']:.4f} |a1g-E| "
              f"{t['norm_block_a1g_E']:.4f} top {t['top_minority_eig']:.4f}", flush=True)
    save_json(f"{HERE}/probe_forces.json", out)
