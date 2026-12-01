"""Is the end of a cell-C arm stationary? ``python cverify.py <arm label>``.

From the arm's final state (``end_<label>.npz``): 200 plain iterations under
each plain mixer (Stage 0 saw the symmetric state leave under Elk's mixer only
near iteration 51), reporting how far the energy moves, the relative phase and the
``becsum`` change, and one iteration with turns, reporting the projected site
torque.
"""
import sys
import warnings

import numpy as np

from common import load_state, o2c_system, phases, run_scf

label = sys.argv[1]
system, pseudos = o2c_system()
rho, becsum, ns, energy = load_state(f"end_{label}")
print(f"{label}: final energy of the arm {energy:.10f}", flush=True)
start = dict(starting_density=rho, starting_becsum=becsum, starting_ns=ns,
             conv_thr=1e-14)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    one = run_scf(system, pseudos, max_iterations=1, turn_sites=True,
                  diago_thr_init=1e-10, **start)
    print("projected site torque at the end %.3e Ry/rad, dr2 %.2e"
          % (one.history[0]["site_torque_max"], one.history[0]["accuracy"]), flush=True)
    for name, options in (("anderson", {}),
                          ("adaptive", dict(mixing_mode="adaptive", mixing_beta=0.05))):
        r = run_scf(system, pseudos, max_iterations=200, **start, **options)
        energies = np.array([h["total_energy"] for h in r.history])
        p = phases(r)
        late = [h.get("becsum_accuracy") for h in r.history[-5:]]
        print(f"{name}: becsum change over the last five {late}", flush=True)
        print(f"{name}: {len(r.history)} plain iterations, E moves {energies.min() - energy:+.2e} to "
              f"{energies.max() - energy:+.2e}, last {energies[-1] - energy:+.2e}, "
              f"dr2 {r.history[-1]['accuracy']:.2e}, relative phase "
              f"{(p[1] - p[0]) % 360.0:.3f}", flush=True)
