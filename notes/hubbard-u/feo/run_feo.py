"""The linear-response U of FeO (the guide's cell) in one supercell, this code and the pw.x inputs.

python run_feo.py n1 n2 n3 [alphas...]
Writes resp-<n>.json (this code) and pw-<n>/ (the pw.x inputs of the same runs).
"""
import json
import os
import sys
import time

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
from defuqumat import Calculator
from defuqumat.workflows.hubbard_u import write_pw_inputs

here = os.path.dirname(os.path.abspath(__file__))
root = os.path.dirname(os.path.dirname(defuqumat.__file__))
n = tuple(int(x) for x in sys.argv[1:4])
alphas = tuple(float(x) for x in sys.argv[4:]) or (-0.1, -0.05, 0.05, 0.1)
tag = "".join(str(x) for x in n)
feo = os.path.join(root, "docs", "figures", "dft-plus-u_feo", "feo.in")
calc = Calculator.from_file(feo, pseudo_dir=os.path.join(root, "tests", "data", "pseudo"))
write_pw_inputs(calc.source_input, os.path.join(here, f"pw-{tag}"), n, alphas, conv_thr=1e-10)
t0 = time.time()
response = calc.get_hubbard_u(supercell=n, alphas=alphas)
wall = time.time() - t0
print(response.summary(), flush=True)
print("wall", round(wall, 1), "s; iterations", response.iterations.tolist())
out = {
    "supercell": n, "alphas": list(alphas), "wall": wall,
    "ground": response.ground.tolist(), "bare": response.bare.tolist(),
    "screened": response.screened.tolist(), "iterations": response.iterations.tolist(),
    "energies": response.energies.tolist(), "ground_energy": response.ground_energy,
    "bare_slopes": response.bare_slopes.tolist(), "screened_slopes": response.screened_slopes.tolist(),
    "residuals": {k: v.tolist() for k, v in response.residuals.items()},
    "asymmetry": response.asymmetry,
    "U_neutral": response.u("neutral"), "U_no": response.u("no"),
    "chi0": response.chi0.tolist(), "chi": response.chi.tolist(),
}
json.dump(out, open(os.path.join(here, f"resp-{tag}.json"), "w"), indent=1, default=float)
print("U neutral", response.u("neutral"), "U no", response.u("no"))
