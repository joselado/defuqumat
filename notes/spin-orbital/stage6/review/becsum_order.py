"""Second read of Stage 6b: is the one-iteration total second order in ``becsum`` alone?

``runs/harris_order.py`` moved the density and ``ns`` together on the hydrogen
chain with a U. Here the two-oxygen PAW chain (``stage6.o2_paw``): C is the
converged state at q' = 0.31, T the state of q = 0.25 carried there. One channel
moves at a time, X = C + eps (T - C) with eps = 1, 1/2, 1/4 (a convex mix, so the
density keeps |m| <= n). When eps halves, a second-order total falls by 4 and the
total without ``harris_correction`` by 2.
"""
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runs"))
import stage6  # noqa: E402

from defuqumat.scf.continuation import continued_state  # noqa: E402
from defuqumat.scf.driver import Calculation  # noqa: E402

Q, QP = 0.25, 0.31
OPTIONS = dict(conv_thr=1e-11, mixing_beta=0.3, max_iterations=400)
_, _, a, s = stage6.scf(stage6.o2_paw(Q), **OPTIONS)
print(f"o2_paw: SCF at q = {Q}: it={a.iterations} E={a.total_energy:.10f} {s:.0f}s", flush=True)
system, pseudos, c, s = stage6.scf(stage6.o2_paw(QP), starting_from=a, **OPTIONS)
print(f"        SCF at q' = {QP}: it={c.iterations} E={c.total_energy:.10f} {s:.0f}s", flush=True)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    calc = Calculation(system, pseudos)
state = continued_state(a, calc, magnetization="carry", wavefunctions=False)
c_density, t_density = np.asarray(c.density), np.asarray(state.density)
c_becsum = tuple(np.asarray(b) for b in c.becsum)
t_becsum = tuple(np.asarray(b) for b in state.becsum)
print("        |T - C|: density {:.2e} of |n|, becsum {:.2e} of |becsum|".format(
    float(np.linalg.norm(t_density - c_density) / np.linalg.norm(c_density[0])),
    float(np.linalg.norm(t_becsum[0] - c_becsum[0]) / np.linalg.norm(c_becsum[0]))), flush=True)

for label, move_density, move_becsum in (("becsum alone ", False, True),
                                         ("density alone", True, False),
                                         ("both         ", True, True)):
    rows = []
    for eps in (1.0, 0.5, 0.25):
        density = c_density + (eps * (t_density - c_density) if move_density else 0.0)
        becsum = tuple(cb + (eps * (tb - cb) if move_becsum else 0.0)
                       for cb, tb in zip(c_becsum, t_becsum))
        r = stage6.one_iteration(stage6.o2_paw(QP), density=density, becsum=becsum)
        harris = r.energy_terms["harris_correction"]
        rows.append((eps, r.total_energy - c.total_energy,
                     r.total_energy - harris - c.total_energy,
                     r.history[-1].get("davidson_unconverged")))
    for eps, second, first, unsettled in rows:
        print(f"  {label} eps = {eps:4.2f}: E_HF - E = {second:+.4e}   without the Harris term "
              f"{first:+.4e}   (Davidson rows not settled: {unsettled})", flush=True)
    print(f"  {label} ratios when eps halves: E_HF {rows[0][1] / rows[1][1]:.2f} "
          f"{rows[1][1] / rows[2][1]:.2f}; without the Harris term "
          f"{rows[0][2] / rows[1][2]:.2f} {rows[1][2] / rows[2][2]:.2f}", flush=True)
