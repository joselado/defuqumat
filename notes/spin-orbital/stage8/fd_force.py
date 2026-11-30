"""Stage 8a: the force the order allows, against a central difference of the energy.

FeO at 2x2x2 under nosym, U = 4.3 eV. State m (eg'+ on Fe1, a1g on Fe2) has an
O force along [11-2], which the C3 of the symmetric structure forbids; state b
(a1g on both) is the control, where the same component must vanish.

The displacement keeps the inversion at Fe1 that both states have: O1 by
+h n and O2 by -h n, n = [11-2]/sqrt6, so dE/dh = -(F_O1 - F_O2).n. Each
displaced run starts from the centre's converged state (``with_positions``
crosses density, becsum, ns and the states), and its ns distance says whether
it stayed. Usage: fd_force.py m|b [h ...]
"""
import os
import sys
import time

import numpy as np

from stage8_common import (HERE, STAGE1, AXES, feo, load_orbitals, seed_per_iron,
                           frame_report, save_json, trigonal_report)

label = sys.argv[1]
steps = [float(x) for x in sys.argv[2:]] or [0.01, 0.02]
orb = load_orbitals()
CONV = float(os.environ.get("FD_CONV", "1e-11"))
TAG = os.environ.get("FD_TAG", "")

calc = feo()
if label == "b":
    start = np.load(f"{STAGE1}/four_k2_b.npz")["ns"]
else:
    start = seed_per_iron(calc, [orb["egp"], orb["a1g"]])
t0 = time.time()
centre = calc.get_scf(starting_ns=start, conv_thr=CONV, max_iterations=300)
forces = np.asarray(calc.get_forces().forces)
n = AXES["[11-2]"]
predicted = -float((forces[0] - forces[1]) @ n)
print(f"centre {label}: E = {centre.total_energy:.10f} Ry, {centre.iterations} it, "
      f"{time.time() - t0:.0f} s", flush=True)
for a in range(4):
    print(f"   atom {a}: " + "  ".join(f"{k} {v[a]:+.4e}" for k, v in
                                     frame_report(forces).items()), flush=True)
print(f"   -(F_O1 - F_O2).n = dE/dh predicted: {predicted:+.6e} Ry/bohr", flush=True)
from feo_common import gap_report
gap = gap_report(centre, nelec_per_spin=14)
print(f"   gap {gap['gap_eV']:.3f} eV, {gap['n_fractional_occupations']} fractional "
      f"occupations, conv_thr {CONV:g}", flush=True)

positions = np.asarray(calc.system.structure.positions)
out = {"label": label, "centre_energy": float(centre.total_energy),
       "centre_iterations": int(centre.iterations), "forces": forces.tolist(),
       "predicted_dE_dh": predicted, "conv_thr": CONV, "steps": {}}
for h in steps:
    energies, dist = {}, {}
    for sign in (+1, -1):
        moved = positions.copy()
        moved[0] += sign * h * n
        moved[1] -= sign * h * n
        t1 = time.time()
        child = calc.with_positions(moved)
        result = child.get_scf(conv_thr=CONV, max_iterations=300)
        energies[sign] = float(result.total_energy)
        d = result.ns_distance_from_start or {}
        dist[sign] = {int(k): float(v) for k, v in d.items()}
        print(f"   h {sign * h:+.3f}: E = {result.total_energy:.10f} Ry, "
              f"{result.iterations} it, {time.time() - t1:.0f} s, |dns| {dist[sign]}",
              flush=True)
    fd = (energies[+1] - energies[-1]) / (2 * h)
    out["steps"][str(h)] = {"E_plus": energies[+1], "E_minus": energies[-1],
                            "fd_dE_dh": fd, "ns_distance": dist,
                            "difference": fd - predicted}
    print(f"   h = {h}: central difference {fd:+.6e}, force {predicted:+.6e}, "
          f"difference {fd - predicted:+.2e} Ry/bohr", flush=True)
    save_json(f"{HERE}/fd_force_{label}{TAG}.json", out)
