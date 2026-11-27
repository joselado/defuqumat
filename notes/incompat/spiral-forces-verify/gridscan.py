"""Scan the period of a ``vcells`` geometry for a supercell grid of exactly (n1, n2, M n3).

``nr1..nr3`` are refused by the reader, so the period is chosen instead. The
spiral's dense box is the one its ``Calculation`` would use, widened for the
laboratory sphere where it is (``widen_for_displaced_sphere``). No SCF.

    PYTHONPATH=<worktree> py1.sh gridscan.py <dataset> <geometry> c0 c1 dc
"""
import sys
from pathlib import Path

import numpy as np

import defuqumat

print("defuqumat from", defuqumat.__file__, flush=True)
from defuqumat.basis.builder import build_basis  # noqa: E402
from defuqumat.io.pwin import parse_pw_input  # noqa: E402
from defuqumat.system import build_system  # noqa: E402
from defuqumat.system.spiral import spiral_cartesian  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vcells  # noqa: E402

try:
    from defuqumat.basis.builder import widen_for_displaced_sphere  # noqa: E402
except ImportError:  # pragma: no cover
    from defuqumat.scf.driver import widen_for_displaced_sphere  # noqa: E402

dataset, name = sys.argv[1], sys.argv[2]
c0, c1, dc = (float(x) for x in sys.argv[3:6])
for c in np.arange(c0, c1 + 1e-9, dc):
    unit = build_system(parse_pw_input(vcells.spiral(dataset, name, c=c)))
    big = build_system(parse_pw_input(vcells.supercell(dataset, name, c=c)))
    ub = build_basis(unit)
    qcart = np.asarray(spiral_cartesian(unit.spiral_q, unit.cell)) * float(unit.cell.tpiba)
    ub = widen_for_displaced_sphere(unit, ub, -qcart)
    sb = build_basis(big)
    _, _, m = vcells.geometry(name, c)
    gu, gs = ub.dense.grid, sb.dense.grid
    su, ss = ub.smooth.grid, sb.smooth.grid
    ok = gs == (gu[0], gu[1], m * gu[2]) and ss == (su[0], su[1], m * su[2])
    print(f"c={c:.3f} unit dense {gu} smooth {su} super dense {gs} smooth {ss} "
          f"{'OK' if ok else ''}", flush=True)
