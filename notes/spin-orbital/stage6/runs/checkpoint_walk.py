"""The scan's ``checkpoint_dir`` route crosses q through ``continued_state`` too.

Two points of the hydrogen chain with a U, q = 0.25 and 0.31, one ``checkpoint_dir``
for both: the second point resumes from the checkpoint the first one left, at
another q, so it is now carried by the transport. Its energy must be the cold one.
"""
import tempfile
import warnings

import numpy as np

import stage6
from defuqumat.workflows.spiral import run_spiral_scan

system, pseudos = stage6.build(stage6.h_u(0.25))
qs = [(0.0, 0.0, 0.25), (0.0, 0.0, 0.31)]
options = dict(conv_thr=1e-11, mixing_beta=0.3, max_iterations=200)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    cold = run_spiral_scan(system, pseudos, qs, **options)
    with tempfile.TemporaryDirectory() as tmp:
        resumed = run_spiral_scan(system, pseudos, qs, checkpoint_dir=tmp, checkpoint_every=1,
                                  **options)
print("cold     ", cold.energies, cold.iterations)
print("resumed  ", resumed.energies, resumed.iterations, resumed.ns_distances)
print("max |E - E_cold| =", float(np.max(np.abs(resumed.energies - cold.energies))))
