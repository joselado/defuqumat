"""P204: the control variate of get_kpm_dos does not move. Run on master 1dfaa376 and on the branch, both
pinned to the same efficiency cores, and compare the saved arrays bit for bit.

Run: PYTHONPATH=<checkout> py1.sh c_variate.py <out.npz>
"""
import os
import sys

os.sched_setaffinity(0, {4, 5, 6, 7})  # the same cores in both arms (CLAUDE.local.md, 2026-10-03)
import warnings
from pathlib import Path

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__, "cores", sorted(os.sched_getaffinity(0)), flush=True)
from defuqumat import Calculator

PSEUDO = Path(defuqumat.__file__).parents[1] / "tests" / "data" / "pseudo"
out = {}
for label, dataset in (("us", "Si.pz-n-rrkjus_psl.0.1.UPF"), ("paw", "Si.pz-n-kjpaw_psl.0.1.UPF")):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calc = Calculator.from_keywords(
            pseudo_dir=PSEUDO, announce=False, conv_thr=1e-10, lattice="fcc", a=5.398,
            pseudos={"Si": dataset},
            atoms=[("Si", (0.0, 0.0, 0.0)), ("Si", (0.25, 0.25, 0.25))],
            ecut=163.3, ecutrho=4 * 163.3, kmesh=(2, 2, 2))
        calc.get_scf()
    dos = calc.get_kpm_dos(n_moments=40, n_random=2, seed=3, control_variate=True)
    out[f"{label}_samples"] = np.asarray(dos.samples)
    out[f"{label}_dos"] = np.asarray(dos.dos)
    print(label, "samples", dos.samples.shape, "mu_0", dos.samples[0, :, 0], flush=True)
np.savez(sys.argv[1], **out)
