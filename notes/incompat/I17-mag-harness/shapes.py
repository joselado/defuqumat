"""test_shapes_against_qe's two numbers on the new references, without an SCF.

usage: shapes.py <stem> [<stem> ...]
"""
import re
import sys
from pathlib import Path

import defuqumat
from defuqumat.basis.builder import build_basis
from defuqumat.io.pwin import read_pw_input
from defuqumat.system import build_system

print("defuqumat from", defuqumat.__file__)
cases = Path(defuqumat.__file__).resolve().parents[1] / "tests" / "data" / "qe"
for stem in sys.argv[1:]:
    text = (cases / f"reference.out.{stem}").read_text()
    nsym = int(re.search(r"(\d+)\s+Sym\. Ops\.", text).group(1))
    grid = tuple(int(n) for n in re.search(
        r"FFT dimensions:\s*\(\s*(\d+),\s*(\d+),\s*(\d+)\)", text).groups())
    system = build_system(read_pw_input(cases / f"{stem}.in"))
    ours_nsym = int(system.symmetry_group().nsym)
    ours_grid = tuple(build_basis(system).dense.grid)
    print(f"{stem}: nsym pw.x {nsym} here {ours_nsym}; grid pw.x {grid} here {ours_grid}; "
          f"{'agree' if (nsym, grid) == (ours_nsym, ours_grid) else 'DIFFER'}")
