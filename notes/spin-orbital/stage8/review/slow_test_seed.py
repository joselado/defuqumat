"""Review of Stage 8a: does the slow test seed the state m that the harness measured?

``tests/regression/test_finite_phonons.py`` was written from the D22 runs and
not run. Its seed is ``seed_occupations`` with ``complete_orbitals`` of the
vectors A1G and EGP it writes out; the harness (``fd_force.py``) uses
``seed_per_iron`` with the vectors of ``stage1/orbitals.npz``. No SCF: the two
starting matrices on the same ``Calculation`` are compared.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "..", "tests", "regression"))

from stage8_common import feo, load_orbitals, seed_per_iron  # noqa: E402
from defuqumat.hubbard import seed_occupations  # noqa: E402
from defuqumat.hubbard.orbitals import complete_orbitals  # noqa: E402

A1G = np.array([0.0, -1.0, -1.0, 0.0, 1.0]) / np.sqrt(3.0)
EGP = np.array([0.0, 1.0, 1.0, 0.0, 2.0]) / np.sqrt(6.0)
orb = load_orbitals()
for name, mine in (("a1g", A1G), ("egp", EGP)):
    theirs = np.asarray(orb[name], float)
    theirs = theirs / np.linalg.norm(theirs)
    print(f"{name}: the test's vector {np.round(mine, 4).tolist()}, the harness's "
          f"{np.round(theirs, 4).tolist()}, |overlap| {abs(mine @ theirs):.6f}", flush=True)
calc = feo()
harness = np.asarray(seed_per_iron(calc, [orb["egp"], orb["a1g"]]))
test = np.asarray(seed_occupations(calc.calculation, {
    2: (np.ones(5), [1, 0, 0, 0, 0], complete_orbitals(EGP)),
    3: (np.ones(5), [1, 0, 0, 0, 0], complete_orbitals(A1G))}))
print("shapes", harness.shape, test.shape, flush=True)
print(f"max |ns_test - ns_harness| = {np.abs(test - harness).max():.3e}", flush=True)
for spin in range(2):
    for slot in range(harness.shape[1]):
        print(f"   spin {spin} slot {slot}: trace test {np.trace(test[spin, slot]):.3f} harness "
              f"{np.trace(harness[spin, slot]):.3f}, max difference "
              f"{np.abs(test[spin, slot] - harness[spin, slot]).max():.2e}", flush=True)
