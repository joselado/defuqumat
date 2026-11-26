"""No SCF: the grids, the sphere sizes and the tape estimate of the two cells.

    py1.sh design.py us 9.0 200
"""
import sys
import time

import defuqumat

print("defuqumat from", defuqumat.__file__, flush=True)

import numpy as np  # noqa: E402

from defuqumat.io.pwin import parse_pw_input  # noqa: E402
from defuqumat.pseudo import read_upf  # noqa: E402
from defuqumat.scf import Calculation  # noqa: E402
from defuqumat.system import build_system  # noqa: E402

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import cells  # noqa: E402

dataset = sys.argv[1] if len(sys.argv) > 1 else "us"
a = float(sys.argv[2]) if len(sys.argv) > 2 else cells.A
ecutrho = float(sys.argv[3]) if len(sys.argv) > 3 else 200.0


def build(text):
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(cells.PSEUDO_DIR / s.pseudo_file)
                    for s in system.structure.species)
    t0 = time.time()
    calc = Calculation(system, pseudos)
    return system, pseudos, calc, time.time() - t0


for name, text in (("spiral", cells.spiral(dataset, a=a, ecutrho=ecutrho)),
                   ("supercell", cells.supercell(dataset, a=a, ecutrho=ecutrho))):
    system, pseudos, calc, t = build(text)
    dense = calc.basis.dense
    pw = calc.basis.planewaves
    nh = [len(getattr(p, "beta", ())) for p in pseudos]
    line = (f"{name}: dense {dense.grid} ngm {dense.ngm} smooth {calc.basis.smooth.grid} "
            f"npwx {pw.npwx} nk(basis) {calc.basis_kpoints.nk} built {t:.1f}s")
    if calc.spiral_dense is not None:
        line += f" spiral_dense ngm {calc.spiral_dense.ngm}"
    print(line, flush=True)
    aug = calc.augmentation
    print("  augmentation", type(aug).__name__,
          None if calc.cross_augmentation is None else type(calc.cross_augmentation).__name__,
          flush=True)
    qq = np.asarray(calc.projectors.qq) if calc.projectors.qq is not None else None
    print("  qq shape", None if qq is None else qq.shape, flush=True)
