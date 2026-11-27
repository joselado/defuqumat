"""KPM spiral plan, probe 5: does whole_grid_calculation pass h-chain-spiral-fixed.in's explicit list?

Usage: probe_fixed.py <worktree>. Construction only.
"""
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
import defuqumat  # noqa: E402

print("defuqumat from", defuqumat.__file__, flush=True)
from defuqumat.io.pwin import parse_pw_input  # noqa: E402
from defuqumat.kpm.traces import whole_grid_calculation  # noqa: E402
from defuqumat.pseudo import read_upf  # noqa: E402
from defuqumat.scf.driver import Calculation  # noqa: E402
from defuqumat.system.builder import build_system  # noqa: E402
from defuqumat.system.kpoints import covers_a_whole_grid, is_reduced  # noqa: E402

system = build_system(parse_pw_input((root / "tests/data/qe/h-chain-spiral-fixed.in").read_text()))
pseudos = tuple(read_upf(root / "tests/data/pseudo" / s.pseudo_file) for s in system.structure.species)
calc = Calculation(system, pseudos)
k = system.kpoints
print("spiral", calc.spiral, "nk", k.nk, "grid", k.grid, "reduced", is_reduced(k),
      "covers a whole grid", covers_a_whole_grid(k, system.cell), flush=True)
try:
    out = whole_grid_calculation(calc)
    print("whole_grid_calculation returns the same calculation:", out is calc, flush=True)
except Exception as exc:  # noqa: BLE001
    print("whole_grid_calculation raised", type(exc).__name__, str(exc)[:200], flush=True)
