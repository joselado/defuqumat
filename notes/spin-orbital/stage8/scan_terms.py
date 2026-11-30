"""Stage 8a: E(h) of state m term by term, with the pattern force at every point.

O1 by +h n and O2 by -h n, h from -0.04 to 0.04 bohr; each run starts from the
centre's converged state. Between two neighbouring points the trapezoid of the
pattern force predicts the energy change, so a step in E(h) that the force does
not see shows at the interval where it happens, and the terms say which part of
the energy carries it.
"""
import time

import numpy as np

from stage8_common import HERE, AXES, feo, load_orbitals, seed_per_iron, save_json

orb = load_orbitals()
n = AXES["[11-2]"]
calc = feo()
seed = seed_per_iron(calc, [orb["egp"], orb["a1g"]])
centre = calc.get_scf(starting_ns=seed, conv_thr=1e-12, max_iterations=300)
positions = np.asarray(calc.system.structure.positions)
points = []
for h in (-0.04, -0.03, -0.02, -0.01, -0.005, 0.0, 0.005, 0.01, 0.02, 0.03, 0.04):
    t = time.time()
    if h == 0.0:
        child, result = calc, centre
    else:
        moved = positions.copy()
        moved[0] += h * n
        moved[1] -= h * n
        child = calc.with_positions(moved)
        result = child.get_scf(conv_thr=1e-12, max_iterations=300)
    f = np.asarray(child.get_forces().forces)
    slope = -float((f[0] - f[1]) @ n)
    ns = np.asarray(result.ns)
    points.append({"h": h, "energy": float(result.total_energy), "slope": slope,
                   "terms": {k: float(v) for k, v in result.energy_terms.items()},
                   "ns_from_centre": [float(np.linalg.norm(ns[:, s] - np.asarray(centre.ns)[:, s]))
                                      for s in range(ns.shape[1])],
                   "iterations": int(result.iterations)})
    print(f"h {h:+.3f}: E {result.total_energy:.10f}, dE/dh {slope:+.6e}, "
          f"{result.iterations} it, {time.time() - t:.0f} s", flush=True)
    save_json(f"{HERE}/scan_terms.json", points)
for a, b in zip(points[:-1], points[1:]):
    de = b["energy"] - a["energy"]
    trap = 0.5 * (a["slope"] + b["slope"]) * (b["h"] - a["h"])
    terms = {k: b["terms"][k] - a["terms"][k] for k in a["terms"]}
    print(f"[{a['h']:+.3f}, {b['h']:+.3f}]: dE {de:+.4e}, trapezoid {trap:+.4e}, "
          f"difference {de - trap:+.2e}  terms " + " ".join(f"{k} {v:+.3e}" for k, v in terms.items()),
          flush=True)
