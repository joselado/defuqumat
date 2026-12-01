"""Wall time of get_hubbard_u on FeO 1x1x1, first and second call in one process (one core)."""
import os, time
import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
from defuqumat import Calculator
root = os.path.dirname(os.path.dirname(defuqumat.__file__))
feo = os.path.join(root, "docs", "figures", "dft-plus-u_feo", "feo.in")
for call in (1, 2):
    calc = Calculator.from_file(feo, pseudo_dir=os.path.join(root, "tests", "data", "pseudo"))
    t = time.time()
    r = calc.get_hubbard_u(supercell=(1, 1, 1))
    print(f"call {call}: {time.time() - t:.1f} s, iterations {r.iterations.sum()} + ground, U {r.U}", flush=True)
