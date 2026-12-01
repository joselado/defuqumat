"""FeO 1x1x1 at shifts of 0.01 and 0.02 eV: is the bare slope at 0.05 and 0.1 eV off by higher orders?"""
import os
import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
from defuqumat import Calculator
root = os.path.dirname(os.path.dirname(defuqumat.__file__))
calc = Calculator.from_file(os.path.join(root, "docs", "figures", "dft-plus-u_feo", "feo.in"),
                            pseudo_dir=os.path.join(root, "tests", "data", "pseudo"))
for alphas in ((-0.02, -0.01, 0.01, 0.02), (-0.2, -0.1, 0.1, 0.2)):
    r = calc.get_hubbard_u(supercell=(1, 1, 1), alphas=alphas, conv_thr=1e-12)
    print("alphas", alphas)
    print(r.summary())
    print("bare", r.bare_slopes.round(5).tolist(), "screened", r.screened_slopes.round(5).tolist(),
          "U no", r.u("no"), flush=True)
