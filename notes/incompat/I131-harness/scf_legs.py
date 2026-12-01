"""I131 harness, stage A: the self-consistent runs, which need no new code.

``leg``: the soc_scale = 0 spinor SCF along z, saved (density, ns, eigenvalues,
occupations, energies) for the force theorem. ``relaxed <s>``: the relaxed
direction runs at soc_scale = s along z and x, which is
``run_relaxed_direction``'s body written out so that the converged ``ns`` is kept
as well (to see that the relaxed state is the turned leg's minimum).
"""
import json
import os
import sys
import time

import numpy as np

import defuqumat
from defuqumat import Calculator
from defuqumat.scf.driver import run_scf
from defuqumat.workflows.anisotropy import _with_quantization_axis

print("defuqumat from", defuqumat.__file__, flush=True)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("I131_OUT", os.path.join(HERE, "out"))
os.makedirs(OUT, exist_ok=True)
CONV = float(os.environ.get("I131_CONV", "1e-11"))
PSEUDO = os.path.join(os.path.dirname(defuqumat.__file__), "..", "tests", "data", "pseudo")

calc = Calculator.from_file(os.path.join(HERE, os.environ.get("I131_INPUT", "ni-bct-u.in")),
                           pseudo_dir=PSEUDO)
system, pseudos = calc.system, calc.pseudos


def scf_at(scale, direction, tag):
    t0 = time.time()
    s = _with_quantization_axis(system.with_soc_scale(scale), direction)
    r = run_scf(s, pseudos, conv_thr=CONV, mixing_beta=0.3, max_iterations=200)
    m = np.asarray(r.magnetization_vector, dtype=float).reshape(3)
    np.savez(os.path.join(OUT, f"{tag}.npz"), density=np.asarray(r.density),
             ns=np.asarray(r.ns), eigenvalues=np.asarray(r.eigenvalues),
             occupations=np.asarray(r.occupations))
    rec = dict(tag=tag, soc_scale=scale, direction=list(direction),
               total_energy=float(r.total_energy), converged=bool(r.converged),
               iterations=int(r.iterations), accuracy=float(r.accuracy),
               fermi_energy=r.fermi_energy, moment=m.tolist(),
               band_energy=float(np.sum(np.asarray(r.occupations) * np.asarray(r.eigenvalues))),
               seconds=time.time() - t0)
    print(json.dumps(rec), flush=True)
    with open(os.path.join(OUT, f"{tag}.json"), "w") as f:
        json.dump(rec, f)


if sys.argv[1] == "leg":
    scf_at(0.0, (0.0, 0.0, 1.0), "leg")
else:
    for scale in [float(x) for x in sys.argv[2:]]:
        for name, d in (("z", (0.0, 0.0, 1.0)), ("x", (1.0, 0.0, 0.0))):
            scf_at(scale, d, f"relaxed-{scale:g}-{name}")
