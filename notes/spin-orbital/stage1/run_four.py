"""Stage 1.0, item 1: four collinear nosym runs of FeO, 2x2x2, U = 4.3 eV.

(a) no seed; (b) minority electron in a1g = (xy+yz+zx)/sqrt3;
(c) in eg' = (2xy-yz-zx)/sqrt6, the first Eg copy (inside t2g);
(d) in eg = 3z2-r2, the second Eg copy. Same orbital on both Fe atoms, each
along its own spin axis. Usage: run_four.py [labels...] [--kmesh N]."""
import sys
import time

import numpy as np

from feo_common import (feo, full_group_symmetrizer, seed_ns, summary, save_json,
                        save_npz, load_orbitals, HERE)

args = sys.argv[1:]
kmesh = 2
if "--kmesh" in args:
    i = args.index("--kmesh")
    kmesh = int(args[i + 1])
    args = args[:i] + args[i + 2:]
labels = args or ["a", "b", "c", "d"]
orb = load_orbitals()
vectors = {"a": None, "b": orb["a1g"], "c": orb["egp"], "d": orb["eg"]}
names = {"a": "no seed", "b": "a1g", "c": "eg' (2xy-yz-zx)/sqrt6", "d": "eg 3z2-r2"}

for label in labels:
    calc = feo(kmesh=(kmesh,) * 3)
    c = calc.calculation
    assert not c.use_symmetry
    assert abs(float(c.nelec) - 28.0) < 1e-9, c.nelec
    sym = full_group_symmetrizer(calc)
    vec = vectors[label]
    seed = np.asarray(c.starting_ns()) if vec is None else seed_ns(calc, vec)
    options = dict(max_iterations=300, verbose=True)
    if vec is not None:
        options["starting_ns"] = seed
    print(f"=== run {label}: {names[label]}  kmesh {kmesh}  seed residual "
          f"{np.linalg.norm(seed - np.asarray(sym.apply(seed))):.3e}", flush=True)
    t0 = time.time()
    try:
        result = calc.get_scf(**options)
    except Exception as error:  # record, do not fix
        print(f"run {label} FAILED: {type(error).__name__}: {error}", flush=True)
        save_json(f"{HERE}/four_k{kmesh}_{label}.json",
                  {"label": label, "error": f"{type(error).__name__}: {error}"})
        continue
    wall = time.time() - t0
    rec = summary(calc, result, sym, seed=seed, label=names[label], orbitals=orb,
                  seed_vector=vec)
    rec["wall_s"] = wall
    rec["kmesh"] = kmesh
    print(f"run {label}: E = {rec['energy_Ry']:.9f} Ry, {rec['iterations']} it, "
          f"converged {rec['converged']}, nk {rec['nk']}, gap {rec['gap']}, "
          f"residual {rec['group_residual']}, wall {wall:.0f} s", flush=True)
    for a, ev in rec["ns_eigenvalues"].items():
        print(f"   atom {a} ns eigenvalues: {np.round(ev, 4).tolist()}", flush=True)
    for t in rec["trigonal"]:
        print(f"   slot {t['slot']}: a1g {t['a1g_occ']:.4f} eg' {t['egp_pair_trace']:.4f} "
              f"eg {t['eg_pair_trace']:.4f} |eg'-eg| {t['norm_block_egp_eg']:.4f} "
              f"|a1g-E| {t['norm_block_a1g_E']:.4f} top {t['top_minority_eig']:.4f} "
              f"overlap {t.get('overlap_top_with_seed')}", flush=True)
    save_json(f"{HERE}/four_k{kmesh}_{label}.json", rec)
    save_npz(f"{HERE}/four_k{kmesh}_{label}.npz", calc, result, seed=seed)
    del calc, result
print("done", flush=True)
