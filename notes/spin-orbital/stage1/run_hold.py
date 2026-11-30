"""Stage 1.0, item 3: does a seeded solution hold?

For each seeded run (b, c, d of run_four.py): the mixing loop with
mixing_fixed_ns = 5 and 10, and the Newton-Krylov solver from the same seed.
Compared with the converged ns and energy of the plain seeded run (four_k2_*.npz).
Usage: run_hold.py [labels...] [--modes fixed5,fixed10,newton]."""
import sys
import time

import numpy as np

from feo_common import (feo, full_group_symmetrizer, seed_ns, summary, save_json,
                        save_npz, load_orbitals, HERE)

args = sys.argv[1:]
modes = ["fixed5", "fixed10", "newton"]
if "--modes" in args:
    i = args.index("--modes")
    modes = args[i + 1].split(",")
    args = args[:i] + args[i + 2:]
labels = args or ["b", "c", "d"]
orb = load_orbitals()
vectors = {"b": orb["a1g"], "c": orb["egp"], "d": orb["eg"]}

for label in labels:
    ref = np.load(f"{HERE}/four_k2_{label}.npz")
    for mode in modes:
        calc = feo()
        sym = full_group_symmetrizer(calc)
        seed = seed_ns(calc, vectors[label])
        options = dict(max_iterations=300, verbose=True, starting_ns=seed)
        if mode.startswith("fixed"):
            options["mixing_fixed_ns"] = int(mode[5:])
        elif mode == "newton":
            options["scf_solver"] = "newton-krylov"
            options["scf_solver_options"] = {"max_iterations": 40}
        print(f"=== {label} {mode}", flush=True)
        t0 = time.time()
        try:
            result = calc.get_scf(**options)
        except Exception as error:
            msg = f"{type(error).__name__}: {error}"
            print(f"{label} {mode} REFUSED/FAILED: {msg}", flush=True)
            save_json(f"{HERE}/hold_{label}_{mode}.json", {"label": label, "mode": mode,
                                                          "error": msg})
            continue
        wall = time.time() - t0
        rec = summary(calc, result, sym, seed=seed, label=f"{label} {mode}",
                      orbitals=orb, seed_vector=vectors[label])
        ns = np.asarray(result.ns)
        rec["mode"] = mode
        rec["wall_s"] = wall
        rec["dist_to_plain_run"] = [float(np.linalg.norm(ns[:, s] - ref["ns"][:, s]))
                                    for s in range(ns.shape[1])]
        rec["dE_vs_plain_run_Ry"] = float(result.total_energy - float(ref["energy"]))
        solver = getattr(result, "solver", None)
        if solver is not None:
            rec["newton"] = {"converged": bool(solver.converged),
                             "outer_iterations": int(solver.iterations),
                             "F_evaluations": int(solver.steps),
                             "jvps": int(solver.jvps),
                             "accuracy": float(solver.accuracy)}
        print(f"{label} {mode}: E = {rec['energy_Ry']:.9f} Ry, {rec['iterations']} it, "
              f"conv {rec['converged']}, dE vs plain {rec['dE_vs_plain_run_Ry']:.3e}, "
              f"|ns - plain| {rec['dist_to_plain_run']}, |ns - seed| {rec['dist_from_seed']}, "
              f"newton {rec.get('newton')}, wall {wall:.0f} s", flush=True)
        save_json(f"{HERE}/hold_{label}_{mode}.json", rec)
        save_npz(f"{HERE}/hold_{label}_{mode}.npz", calc, result, seed=seed)
        del calc, result
print("done", flush=True)
