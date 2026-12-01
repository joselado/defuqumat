"""Which energy does ``run_scf(max_iterations=1)`` return? (Stage 6b, the open point of TRANSPORT.md)

The docstring of ``SCFResult.total_energy`` says: for a run that stopped without
converging, the Harris-Weinert-Foulkes functional of the input density, with
``energy_terms['harris_correction']`` the first-order term. Measured here: the
converged state of the hydrogen chain with a U at q = 0.25 is handed back with
an input moved toward another state, ``(1 - eps) X(q) + eps X(q')`` for the
density and ``ns`` alike, with ``X(q')`` the converged state at q' = 0.31, for one
iteration at q and an unreachable ``conv_thr``. A convex combination keeps
``|m| <= n`` at every point. If the total is stationary, ``E - E_scf`` scales by 4
when ``eps`` doubles; the total without the correction scales by 2.

The first version scaled the transverse density by ``1 + eps``. That pushes
``|m|`` past ``n`` in the tail of a nearly polarized atom, where the
exchange-correlation clamps the polarization, and the energy stopped being
analytic in ``eps`` above 0.004 (ratios 4.07, 4.16, 4.38, 5.54, then 39.8 for
0.004 -> 0.01): the clamp, not the functional, so the perturbation was changed.
"""
import sys
import warnings
from pathlib import Path

import numpy as np

import defuqumat

print("defuqumat:", defuqumat.__file__, flush=True)
sys.path.insert(0, str(Path(defuqumat.__file__).resolve().parents[1] / "tests" / "unit"))
import test_spiral_transport as T  # noqa: E402

from defuqumat.scf import run_scf  # noqa: E402

a = T._converged(T.Q)
print(f"SCF at q = {T.Q}: it={a.iterations} E={a.total_energy:.12f}")
system, pseudos = T._build(T._text(T.Q))
density = np.asarray(a.density)
b = T._converged(T.QP)
other, other_ns = np.asarray(b.density), np.asarray(b.ns)
rows = []
for eps in (0.0, 0.0625, 0.125, 0.25, 0.5, 1.0):
    d = (1.0 - eps) * density + eps * other
    ns = (1.0 - eps) * np.asarray(a.ns) + eps * other_ns
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = run_scf(system, pseudos, conv_thr=1e-30, mixing_beta=0.3, max_iterations=1,
                    starting_density=d, starting_ns=ns, diago_thr_init=1e-11)
    h = r.energy_terms.get("harris_correction")
    e = r.total_energy - a.total_energy
    rows.append((eps, e, e - h))
    print(f"eps = {eps:5.3f}  converged={r.converged}  E - E_scf = {e:+.4e}  "
          f"(E - harris) - E_scf = {e - h:+.4e}  harris = {h:+.4e}  dr2 = {r.accuracy:.2e}", flush=True)
for (e1, a1, b1), (e2, a2, b2) in zip(rows[1:], rows[2:]):
    print(f"eps {e1} -> {e2}: ratio of E - E_scf {a2 / a1:.3f} (2nd order: 4), "
          f"without the correction {b2 / b1:.3f} (1st order: 2)")
