"""P207 executor harness: is the spiral's V10 offset the field's? V10 with efield = 0.

Usage: exec_spiral_v10.py <worktree> <conv_thr> <efield>

``h-chain-spiral-lelfield.in`` at 8 Ry with ``efield`` replaced. Prints the dense eigenvalues
of the fixed-density ``H`` at ``result.density`` (no term) against ``result.eigenvalues``,
per k, and the same with ``starting_magnetization`` read back: the offset ``exec_spiral``
reads at 1e-8 and 1e-11 (1.1e-4 Ry, with and without the term) is the field's only if it
goes away here.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

root = common.setup(sys.argv[1])
conv_thr, efield = float(sys.argv[2]), sys.argv[3]

from defuqumat import Calculator  # noqa: E402
from defuqumat.kpm.moments import live_mask  # noqa: E402
from defuqumat.workflows.nscf import fixed_density_hamiltonians  # noqa: E402

text = common.text_of(root, "h-chain-spiral-lelfield.in", (
    ("ecutwfc = 25.0", "ecutwfc = 8.0"), ("efield = 0.001", f"efield = {efield}")))
calculator = Calculator.from_text(text, pseudo_dir=str(root / "tests" / "data" / "pseudo"),
                                  conv_thr=conv_thr)
result = calculator.get_scf()
calc = calculator.calculation
(h,) = fixed_density_hamiltonians(calc, result.density)
e = np.asarray(result.eigenvalues)
mask = np.asarray(live_mask(h))
gaps = []
for ik in range(calc.system.kpoints.nk):
    live = mask[ik]
    w = np.linalg.eigvalsh(np.asarray(h.matrix(ik))[np.ix_(live, live)])[:e.shape[1]]
    gaps.append(np.abs(w - e[ik]))
gaps = np.array(gaps)
print(common.stamp(), f"efield {efield}, conv_thr {conv_thr:g}, active "
      f"{calc.berry_field.active}: V10 with no term {gaps.max():.3e} Ry; per band max "
      f"{np.round(gaps.max(axis=0), 8).tolist()}; iterations {getattr(result, 'iterations', '?')}",
      flush=True)
