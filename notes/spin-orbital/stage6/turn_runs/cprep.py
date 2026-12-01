"""The start of cell C: ``python cprep.py sym`` then ``python cprep.py ordered``.

``sym``: the free spiral of the PAW + U chain at q = b3/4 under Anderson, which
converges on the symmetric branch (Stage 0: 122 iterations). ``ordered``: from it,
300 iterations of Elk's mixer at 0.2, which leaves the symmetric branch for the
orbitally ordered one and is still turning there (Stage 0, ``m1_freerow.log``:
205 degrees after 800). The arms of cell C start from that state.
"""
import sys

import numpy as np

from common import load_state, o2c_system, phases, run_scf, save_state

what = sys.argv[1]
system, pseudos = o2c_system()
if what == "sym":
    r = run_scf(system, pseudos, conv_thr=1e-10, max_iterations=300)
    save_state("csym", r)
else:
    rho, becsum, ns, _ = load_state("csym")
    r = run_scf(system, pseudos, starting_density=rho, starting_becsum=becsum,
                starting_ns=ns, mixing_mode="adaptive", mixing_beta=0.2,
                conv_thr=1e-14, max_iterations=300)
    save_state("cstart", r)
p = phases(r)
m = np.asarray(r.site_moments)
print(what, "converged", r.converged, "it", r.iterations, "E %.10f" % r.total_energy,
      "dr2 %.2e" % r.history[-1]["accuracy"], "phases", p.round(3).tolist(),
      "relative %.3f" % ((p[1] - p[0]) % 360.0),
      "|m|", np.linalg.norm(m, axis=1).round(5).tolist(), flush=True)
print("occupation eigenvalues", {k: np.round(np.asarray(v, dtype=float), 4).tolist()
                                 for k, v in r.hubbard_eigenvalues.items()})
