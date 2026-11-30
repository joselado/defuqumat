"""Stage 5: one SCF of FeO from the a1g seed, in the antiferromagnetic or the ferromagnetic
order, under the seed's group, with its energy, moments and minority orbital.

    run_state.py <order af|fm> [--kmesh N] [--state b|c]

Writes state_<state>_<order>_k<N>.json and .npz (density, ns) beside itself.
"""
import sys
import time

import numpy as np

from feo5 import HERE, dump, load_orbitals, seeded
from defuqumat.units import RY_TO_EV

args = sys.argv[1:]
order = args[0]
k = int(args[args.index("--kmesh") + 1]) if "--kmesh" in args else 4
state = args[args.index("--state") + 1] if "--state" in args else "b"
tag = f"{state}_{order}_k{k}"
calc, seed = seeded((k,) * 3, state=state, order=order)
t0 = time.time()
scf = calc.get_scf(starting_ns=seed, max_iterations=300)
ns = np.asarray(scf.ns)
orb = load_orbitals()
a1g = orb["a1g"]
report = {}
for slot in range(ns.shape[1]):
    tr = [float(np.trace(ns[s, slot])) for s in range(2)]
    minority = int(np.argmin(tr))
    w, v = np.linalg.eigh(ns[minority, slot, :5, :5])
    report[slot] = {"traces": tr, "minority": minority, "minority_eigenvalues": w.tolist(),
                    "top_overlap_a1g": float(abs(v[:, -1] @ a1g))}
e = np.asarray(scf.eigenvalues_by_spin) * RY_TO_EV
ef = float(scf.fermi_energy) * RY_TO_EV
out = {"order": order, "kmesh": k, "state": state, "energy": float(scf.total_energy),
       "converged": bool(scf.converged), "iterations": int(scf.iterations),
       "fermi_eV": ef, "wall": time.time() - t0, "nsym": int(calc.system.symmetry_group(
           nosym=calc.system.nosym).nsym),
       "vbm_eV": float(e[e <= ef].max()), "cbm_eV": float(e[e > ef].min()),
       "site_moments": np.asarray(getattr(scf, "site_moments", np.zeros(0))).tolist(),
       "total_magnetization": float(np.asarray(getattr(scf, "total_magnetization", 0.0))),
       "ns": report}
print(out, flush=True)
dump(f"{HERE}/state_{tag}.json", out)
np.savez(f"{HERE}/state_{tag}.npz", density=np.asarray(scf.density), ns=ns)
