"""The new refusals on calculators that are built and never run (the review of the fixes of
Stage 5, 2026-11-30): which states the guard of ``get_exchange`` passes and which it stops.
No SCF.

Run from the worktree root:
    PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage5/review_fixes_checks/refusal_probe.py
"""

import sys
from pathlib import Path

import numpy as np

import defuqumat

print("defuqumat from", defuqumat.__file__)
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tests" / "unit"))
sys.path.insert(0, str(ROOT / "notes" / "spin-orbital" / "stage5" / "runs"))

from defuqumat.hubbard.orbitals import OrbitalBasis  # noqa: E402
from defuqumat.workflows.exchange import require_an_exchange_regime  # noqa: E402
from feo5 import RECIPE_OPTIONS, projections, seeded  # noqa: E402
from test_exchange_workflow import _feo  # noqa: E402

PROJ = ["Fe1:s;d", "Fe2:s;d", "O:p"]


def guard(name, calculation, proj=PROJ, options=None, accept=False):
    try:
        require_an_exchange_regime(calculation, proj, options, accept)
        print(f"passes   {name}")
    except Exception as error:      # noqa: BLE001
        print(f"REFUSED  {name}: {type(error).__name__}: {str(error)[:80]}...")


free = _feo()
guard("FeO with U, no constraint", free.calculation)
cubic = np.diag([1.0, 0.0, 0.0, 1.0, 0.0])
basis = OrbitalBasis.from_calculation(free, reference={2: cubic, 3: cubic})
held = free.with_orbital_constraint(basis, {2: (0, np.radians(25.0))}, penalty=0.7)
guard("the same held by with_orbital_constraint", held.calculation)
released = held.without_orbital_constraints()
print("   constraints of the released calculator:", released.calculation.hubbard.constraints)
guard("the held one released (without_orbital_constraints)", released.calculation)
# the runs of record: the seeded recipes of runs/feo5.py, the seed by starting_ns
for kw in (dict(nosym=True, noinv=True), dict(nosym=True), dict()):
    calc, _ = seeded((2, 2, 2), state="b", **kw)
    guard(f"feo5.seeded((2, 2, 2), 'b', {kw}) with the recipe options", calc.calculation,
          projections(True), dict(RECIPE_OPTIONS))
calc, _ = seeded((2, 2, 2), state="c", nosym=True)
guard("feo5.seeded state 'c', nosym", calc.calculation, projections(True), dict(RECIPE_OPTIONS))
# the minimisation
guard("num_iter = 200", free.calculation, PROJ, dict(num_iter=200))
guard("num_iter = 200 with accept_minimisation", free.calculation, PROJ, dict(num_iter=200), True)
guard("num_iter = 0", free.calculation, PROJ, dict(num_iter=0))
guard("engine_options = {} (no num_iter)", free.calculation, PROJ, {})
guard("num_iter = None", free.calculation, PROJ, dict(num_iter=None))
guard("dis_num_iter = 50 (not refused, as the docstring says)", free.calculation, PROJ,
      dict(dis_num_iter=50))
