"""Is a chunk's pre-rotation span the whole set's to the last bit, under each start?

The eight-k-point silicon of ``tests/unit/test_startingwfc.py`` at ``nbnd = 8``,
the rotation replaced by the identity, chunks of 3. Prints the largest difference
of a chunk's rows from the whole set's, for ``'atomic'`` and ``'atomic+random'``,
and for the product computed on the host from the whole set's ``'atomic'`` span.
"""
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests" / "unit"))

import numpy as np  # noqa: E402

import defuqumat  # noqa: E402
from defuqumat.batching import k_chunks  # noqa: E402
from defuqumat.calculator import Calculator  # noqa: E402
from defuqumat.scf import driver  # noqa: E402
from test_startingwfc import SILICON_8K  # noqa: E402

print(f"defuqumat from {defuqumat.__file__}", flush=True)
warnings.simplefilter("ignore")
calc = Calculator.from_text(SILICON_8K, str(REPO / "tests/data/pseudo"), k_batch=1,
                            announce=False)
calculation = calc.calculation
hamiltonians = calculation.hamiltonian(
    calculation.potential(calculation.starting_density()).v_scf)
driver._rotate_all = lambda h, vectors, nbnd, k_batch, indices=None: (None, vectors[..., :nbnd, :])
nk = calculation.system.kpoints.nk
for start in ("atomic", "atomic+random"):
    whole = np.asarray(calculation.starting_wavefunctions(hamiltonians, 8, startingwfc=start))
    worst = 0.0
    for size in (1, 3, 5):
        for rows, live in k_chunks(nk, size):
            chunk = np.asarray(calculation.starting_wavefunctions(
                hamiltonians, 8, rows=rows, startingwfc=start))
            worst = max(worst, float(np.abs(chunk[:, :live]
                                            - whole[:, np.asarray(rows[:live])]).max()))
    print(f"{start}: largest chunk-whole difference {worst:.3e}", flush=True)
