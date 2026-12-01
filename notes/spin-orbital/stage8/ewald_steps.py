"""Stage 8a: is the scatter of the central difference the Ewald sum's hard cutoff?

No SCF: the Ewald energy of FeO at every geometry of the scan (O1 by +h n, O2 by
-h n), its central difference, and its derivative from a step of 1e-5 bohr, where
no pair crosses the cutoff. The scatter of the total's central difference is then
compared with the Ewald part of it (fd_force_m.json, fd_force_m_more.json).
"""
import json

import numpy as np

from stage8_common import HERE, AXES, feo

calc = feo()
n = AXES["[11-2]"]
base = calc.calculation
positions = np.asarray(base.system.structure.positions)
print("alpha", base.ewald_sum.alpha, "rmax", base.ewald_sum.rmax, flush=True)


def ewald(h):
    moved = positions.copy()
    moved[0] += h * n
    moved[1] -= h * n
    return float(base.at_positions(moved).ewald)


slope = (ewald(1e-5) - ewald(-1e-5)) / 2e-5
total = {}
for name in ("fd_force_m.json", "fd_force_m_more.json"):
    record = json.load(open(f"{HERE}/{name}"))
    force = record["predicted_dE_dh"]
    for h, step in record["steps"].items():
        total[float(h)] = step["fd_dE_dh"] - force
print(f"Ewald slope from 1e-5 bohr: {slope:+.9e} Ry/bohr", flush=True)
out = {}
for h in sorted(total):
    fd = (ewald(h) - ewald(-h)) / (2 * h)
    rest = total[h] - (fd - slope)
    out[h] = {"total_minus_force": total[h], "ewald_fd_minus_slope": fd - slope,
              "remainder": rest}
    print(f"h {h:.3f}: total FD - force {total[h]:+.2e}, Ewald FD - Ewald slope "
          f"{fd - slope:+.2e}, remainder {rest:+.2e}", flush=True)
json.dump(out, open(f"{HERE}/ewald_steps.json", "w"), indent=1)
