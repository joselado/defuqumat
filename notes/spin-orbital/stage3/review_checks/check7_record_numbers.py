"""Review check 7: numbers of RECORD.md that the tests do not pin.

A. the stated subgroup of FeO: 3 invariants on the star of two, 2 on the star of one;
B. suggest_states on diamond: 5 distinct rows, the unreachable relation, the condition;
C. suggest_states with an existing state: how many states it picks against how many it needs.
"""
import sys
import warnings

import numpy as np

import defuqumat
print("defuqumat:", defuqumat.__file__)
sys.path.insert(0, "tests/unit")
import test_mapping as T                                      # noqa: E402
from defuqumat.hubbard.orbitals import OrbitalBasis            # noqa: E402
from defuqumat.workflows.mapping import (BondTerm, MappingModel, SupercellState,  # noqa: E402
                                         suggest_states)

warnings.simplefilter("ignore")
feo = T._system(T.FEO)
basis = OrbitalBasis.build(feo, {2: 2, 3: 2}, {2: T.CUBIC, 3: T.CUBIC})
doublet = {2: basis.doublets(2)[0], 3: basis.doublets(3)[0]}
sub = T._feo_seed_group(feo, basis)
at = np.asarray(feo.cell.at) / feo.cell.alat
for r in ((1, -1, 0), (0, -1, 1)):
    print("  R =", r, "is along the Cartesian direction", np.array(r) @ at)
print("\n== A. bilinear orbital invariants under the four operations ==")
for bond in ((2, 2, (1, -1, 0)), (2, 2, (0, -1, 1))):
    m = MappingModel(feo.cell, feo.structure, [2, 3], [BondTerm(bond, 0, (1, 1))], basis=basis,
                     doublet=doublet, symmetries=sub)
    print(f"  bond {bond}: star of {len(m.invariants[0].bonds)}, {len(m.invariants)} invariants:",
          m.names[1:])

print("\n== B. suggest_states on diamond, J1, B1, J2, J3, up to two cells ==")
diamond, _ = T._diamond_cluster()
terms = [BondTerm((0, 1, (0, 0, 0)), 1), BondTerm((0, 1, (0, 0, 0)), 2),
         BondTerm((0, 0, (1, 0, 0)), 1), BondTerm((0, 1, (-1, 0, 0)), 1)]
model = MappingModel(diamond.cell, diamond.structure, [0, 1], terms)
s = suggest_states(model, max_cells=2)
print("  candidates:", s.candidates, " unreachable:", s.unreachable, " picked:", len(s.states),
      " condition:", s.condition)

print("\n== C. the Ising suggestion with one existing state ==")
bond = (0, 1, (0, 0, 0))
ising = MappingModel(diamond.cell, diamond.structure, [0, 1],
                     [BondTerm(bond, 1), BondTerm(bond, 0, (1, 1)), BondTerm(bond, 1, (1, 1))],
                     ising=True)
existing = [SupercellState.collinear(np.eye(3), [[1, 1]], orbitals=[[1, 1]])]
s = suggest_states(ising, max_cells=2, axes=(2,), orbital_choices=(1, -1), existing=existing)
rows = ising.design(existing + list(s.states))
print("  parameters:", len(ising.names), " picked:", len(s.states), " gains:",
      np.array2string(np.array(s.gains), precision=2))
for n in range(1, len(s.states) + 1):
    print(f"   rank with the existing state and the first {n} picks:",
          np.linalg.matrix_rank(ising.design(existing + list(s.states[:n]))))
