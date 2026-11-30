"""The references and the start of cell A: ``python ref.py fm|held|o2``."""
import sys

from common import fe_system, o2_system, run_scf, save_state, angle_between
import numpy as np

what = sys.argv[1]
if what == "fm":
    rows = "  0 1.868 0\n  0 1.868 0\n"
    from common import system_of, FE
    system, pseudos = system_of(FE, rows)
    r = run_scf(system, pseudos, conv_thr=1e-11, max_iterations=300)
elif what == "held":
    system, pseudos = fe_system(held=True)
    r = run_scf(system, pseudos, conv_thr=1e-9, mixing_mode="adaptive",
                mixing_beta=0.05, max_iterations=200)
elif what == "o2":
    system, pseudos = o2_system()
    r = run_scf(system, pseudos, conv_thr=1e-11, max_iterations=400)
else:
    raise SystemExit(what)
m = np.asarray(r.site_moments)
print(what, "converged", r.converged, "it", r.iterations, "E %.10f" % r.total_energy,
      "|m|", np.linalg.norm(m, axis=1).round(5).tolist(), "angle %.4f" % angle_between(m),
      "moments", m.round(5).tolist(), flush=True)
save_state(what, r)
