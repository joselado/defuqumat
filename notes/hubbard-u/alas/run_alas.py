"""nspin = 1 and fixed occupations end to end: AlAs (alas-ldau.in at a 2x2x2 mesh), U on As 4p.

Writes the pw.x inputs to pw-alas/ and prints this code's response with the marker
U = 1e-8 eV and with U = 1e-6 eV (the largest that ALPHA accepts).
"""
import os
import time

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
from defuqumat import Calculator
from defuqumat.io.pwin import read_pw_input, format_pw_input
from defuqumat.workflows.hubbard_u import hubbard_u_response, write_pw_inputs

here = os.path.dirname(os.path.abspath(__file__))
root = os.path.dirname(os.path.dirname(defuqumat.__file__))
text = format_pw_input(read_pw_input(os.path.join(root, "tests", "data", "qe", "alas-ldau.in")))
text = text.replace("4 4 4 0 0 0", "2 2 2 0 0 0")
calc = Calculator.from_text(text, pseudo_dir=os.path.join(root, "tests", "data", "pseudo"))
alphas = (-0.1, -0.05, 0.05, 0.1)
write_pw_inputs(calc.source_input, os.path.join(here, "pw-alas"), (1, 1, 1), alphas, conv_thr=1e-12)
for marker in (1e-8, 1e-6):
    t = time.time()
    r = hubbard_u_response(calc.system, calc.source_input, calc.pseudos, (1, 1, 1), alphas,
                           marker=marker, conv_thr=1e-12)
    print(f"marker {marker:g} eV ({time.time() - t:.1f} s)")
    print(r.summary())
    print("bare", r.bare_slopes.tolist(), "screened", r.screened_slopes.tolist(),
          "U no", r.u("no"), "ground", r.ground.tolist(), flush=True)
