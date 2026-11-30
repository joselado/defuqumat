"""Review check 6: a cell where the two ends of a bond turn differently.

The cell "four" of CONVENTIONS.md: four like atoms on the four <111> axes of a simple
cubic cell, 24 operations, the sites permuted in 3-cycles, each with its own frame. In FeO
and in the pair cell every operation turns the two orbital atoms by the same W, and the
atom maps are involutions, so neither the order (pa, pb) nor the map against its inverse
is seen there.

A. how far W of two orbital atoms differ under one operation, on the three cells;
B. the invariance of check 2 on "four", with the code as it is;
C. the same with the pull-backs of the two ends exchanged (mutation M2 of check 4);
D. a generic group-averaged f in the span of the invariants on "four".
"""
import os
import sys
import types
import warnings

import numpy as np

import defuqumat
print("defuqumat:", defuqumat.__file__)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "tests/unit")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "stage1", "conventions_checks"))
import orbital_rules as R                                      # noqa: E402
import test_mapping as T                                      # noqa: E402
import check2_star_sum_without_transform_tau as C2             # noqa: E402
from defuqumat.hubbard.orbitals import OrbitalBasis            # noqa: E402
from defuqumat.workflows import mapping                        # noqa: E402
from defuqumat.workflows.mapping import BondTerm, SiteTerm, SupercellState  # noqa: E402

warnings.simplefilter("ignore")
rng = np.random.default_rng(8)

FOUR = """&control
 calculation = 'scf'
/
&system
 ibrav = 1, celldm(1) = 10.0, nat = 4, ntyp = 1, ecutwfc = 20,
 occupations = 'smearing', degauss = 0.02
/
&electrons
/
ATOMIC_SPECIES
 Fe 55.8 Fe.upf
ATOMIC_POSITIONS {crystal}
 Fe  0.21  0.21  0.21
 Fe  0.21 -0.21 -0.21
 Fe -0.21  0.21 -0.21
 Fe -0.21 -0.21  0.21
K_POINTS automatic
 2 2 2 0 0 0
"""

print("\n== A. the turns of two orbital atoms under one operation ==")
cells = {}
for name in ("feo", "pair"):
    system, atoms, bonds, basis, doublet = C2.setup(name)
    cells[name] = (system, atoms, basis, doublet)
four = T._system(FOUR)
reference = {a: R.neighbour_tensor(four, a) for a in range(4)}
basis4 = OrbitalBasis.build(four, {a: 2 for a in range(4)}, reference)
print("  four: doublets of atom 0:", basis4.doublets(0), " operations:", len(basis4.operation_keys))
cells["four"] = (four, [0, 1, 2, 3], basis4, basis4.doublets(0)[0])
for name, (system, atoms, basis, doublet) in cells.items():
    worst, cycles = 0.0, 0
    for s in range(len(basis.operation_keys)):
        ws = [mapping._turn_matrix(basis, s, a, doublet) for a in atoms]
        worst = max(worst, max(np.abs(ws[0] - w).max() for w in ws))
        perm = [int(basis.mapping[s, a]) for a in atoms]
        twice = [int(basis.mapping[s, p]) for p in perm]
        cycles += twice != list(atoms)
    print(f"  {name}: max |W(atom 0) - W(other atom)| over the operations = {worst:.3f}; "
          f"operations whose atom map is not an involution: {cycles}")

system, atoms, basis, doublet = cells["four"]
pos = np.asarray(system.structure.positions_crystal(system.cell))
at = np.asarray(system.cell.at) / system.cell.alat
bonds = [(0, 1, (0, 0, 0)), (0, 1, (0, 1, 1)), (0, 0, (1, 0, 0))]
for b in bonds:
    print("  bond", b, "length", np.linalg.norm((np.array(b[2]) + pos[b[1]] - pos[b[0]]) @ at))


def terms_of(bonds, module=mapping):
    out = []
    for bond in bonds:
        for p in (0, 1):
            if p:
                out.append(module.BondTerm(bond, p))
            for orders in ((1, 1), (1, 0), (0, 1), (2, 1)):
                out.append(module.BondTerm(bond, p, orders))
    out += [module.SiteTerm(0, n) for n in (1, 2, 3)]
    return out


def invariance(module):
    model = module.MappingModel(system.cell, system.structure, atoms, terms_of(bonds, module),
                                basis=basis, doublet=doublet)
    worst = 0.0
    for _ in range(2):
        moments = T._random_unit(rng, (len(C2.CELLS), 4))
        thetas = rng.uniform(0, 2 * np.pi, (len(C2.CELLS), 4))
        row = model.rows(module.SupercellState(C2.M, moments, orbitals=thetas))[0]
        for s in range(len(basis.operation_keys)):
            m2, t2 = C2.move(system, atoms, basis, doublet, s, moments, thetas)
            row2 = model.rows(module.SupercellState(C2.M, m2, orbitals=t2))[0]
            worst = max(worst, np.abs(row - row2).max())
    return len(model.names), len(model.vanishing), len(model.dependent), worst


print("\n== B. invariance on 'four', the code as it is ==")
print("  columns %d, vanishing %d, dependent %d, max |row(X) - row(gX)| = %.2e" % invariance(mapping))

print("\n== C. the same with pa and pb exchanged ==")
source = open("defuqumat/workflows/mapping.py").read()
old = "pa=self.pull[k].get(i), pb=self.pull[k].get(j)"
assert source.count(old) == 1
mutant = types.ModuleType("mapping_m2")
mutant.__file__ = "defuqumat/workflows/mapping.py"
sys.modules["mapping_m2"] = mutant
exec(compile(source.replace(old, "pa=self.pull[k].get(j), pb=self.pull[k].get(i)"),
             "mapping_m2", "exec"), mutant.__dict__)
print("  columns %d, vanishing %d, dependent %d, max |row(X) - row(gX)| = %.2e" % invariance(mutant))

print("\n== D. a generic group-averaged f on 'four' ==")
nsym = len(basis.operation_keys)
for bond in bonds[:2]:
    for p in (0, 1):
        i, j, lattice = bond
        a_mat, c_mat = rng.normal(size=(5, 5)), rng.normal(size=(5, 5))
        a_mat, c_mat = a_mat + a_mat.T, c_mat + c_mat.T
        b_i, b_j = basis.doublet_vectors(i, doublet), basis.doublet_vectors(j, doublet)
        shifted = np.array([C2.LOOKUP[tuple(int(x) for x in (cell + np.array(lattice)) % 3)]
                            for cell in C2.CELLS])

        def f0(moments, thetas):
            total = 0.0
            for c in range(len(C2.CELLS)):
                o = shifted[c]
                pi = b_i @ [np.cos(thetas[c, i] / 2), np.sin(thetas[c, i] / 2)]
                pj = b_j @ [np.cos(thetas[o, j] / 2), np.sin(thetas[o, j] / 2)]
                x = moments[c, i] @ moments[o, j]
                total += x**p * (pi @ a_mat @ pi) * (pj @ c_mat @ pj)
            return total / len(C2.CELLS)

        terms = [BondTerm(bond, p, o) for o in ((1, 1), (1, 0), (0, 1))]
        if p:
            terms.insert(0, BondTerm(bond, p))
        model = mapping.MappingModel(system.cell, system.structure, atoms, terms, basis=basis,
                                     doublet=doublet)
        rows, values = [], []
        for _ in range(len(model.names) + 8):
            moments = T._random_unit(rng, (len(C2.CELLS), 4))
            thetas = rng.uniform(0, 2 * np.pi, (len(C2.CELLS), 4))
            rows.append(model.rows(SupercellState(C2.M, moments, orbitals=thetas))[0])
            values.append(np.mean([f0(*C2.move(system, atoms, basis, doublet, s, moments, thetas))
                                   for s in range(nsym)]))
        rows, values = np.array(rows), np.array(values)
        solution, *_ = np.linalg.lstsq(rows, values, rcond=None)
        print(f"  {bond} p={p}: {len(model.names)} columns, rank {np.linalg.matrix_rank(rows)}, "
              f"max residual {np.abs(values - rows @ solution).max():.2e} "
              f"(std of f {np.std(values):.2e})")
