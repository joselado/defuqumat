"""Review check 2: the star sum against a group action written with D alone.

A supercell state is moved by an operation g: the site (T, i) goes to
(T @ rot + shift, mapping[s, i]) and its orbital psi = B_i (cos th/2, sin th/2) goes to
D_g psi, read back as an angle with B of the image. No transform_tau, no O_g, no alpha.

A. every design row is invariant under every operation (FeO and the pair cell);
B. the same check has power: with W in place of W^T it fails;
C. completeness: the group average of a generic f = x^p (psi_i^T A psi_i)(psi_j^T C psi_j),
   A and C random and different, lies in the span of the invariants (zero residual);
   and of a cubic single-ion f = (psi^T A psi)^3.
"""
import sys
import warnings

import numpy as np

import defuqumat
print("defuqumat:", defuqumat.__file__)
sys.path.insert(0, "tests/unit")
import test_mapping as T                                      # noqa: E402
from defuqumat.hubbard.orbitals import OrbitalBasis            # noqa: E402
from defuqumat.workflows import mapping                        # noqa: E402
from defuqumat.workflows.mapping import (BondTerm, MappingModel, SiteTerm,  # noqa: E402
                                         SupercellState, supercell_cells)

warnings.simplefilter("ignore")
M = np.diag([3, 3, 3])
CELLS = supercell_cells(M)
LOOKUP = {tuple(c): n for n, c in enumerate(CELLS)}


def setup(name):
    if name == "feo":
        system, atoms = T._system(T.FEO), [2, 3]
        bonds = [(2, 2, (1, -1, 0)), (2, 3, (0, 0, 0)), (2, 3, (-1, 0, 0))]
    else:
        system, atoms = T._system(T.PAIR), [0, 1]
        bonds = [(0, 1, (0, 0, 0)), (0, 0, (1, -1, 0)), (0, 1, (-1, 0, 0))]
    basis = OrbitalBasis.build(system, {a: 2 for a in atoms}, {a: T.CUBIC for a in atoms})
    return system, atoms, bonds, basis, basis.doublets(atoms[0])[0]


def move(system, atoms, basis, doublet, s, moments, thetas):
    """The state g X on the 3x3x3 supercell, with D alone."""
    rot = np.array(basis.operation_keys[s][0])
    tr = np.array(basis.operation_keys[s][1])
    pos = np.asarray(system.structure.positions_crystal(system.cell))
    d = basis._d[2][s]
    new_m, new_t = np.zeros_like(moments), np.zeros_like(thetas)
    for k, i in enumerate(atoms):
        image = pos[i] @ rot + tr
        diff = image[None, :] - pos
        a = int(np.flatnonzero(np.all(np.abs(diff - np.rint(diff)) < 1e-5, axis=1))[0])
        assert a == int(basis.mapping[s, i])
        shift = np.rint(diff[a]).astype(int)
        ka = atoms.index(a)
        b_i, b_a = basis.doublet_vectors(i, doublet), basis.doublet_vectors(a, doublet)
        for c, cell in enumerate(CELLS):
            target = (cell @ rot + shift) % 3
            n = LOOKUP[tuple(int(x) for x in target)]
            new_m[n, ka] = moments[c, k]
            psi = b_i @ np.array([np.cos(thetas[c, k] / 2), np.sin(thetas[c, k] / 2)])
            coefficients = b_a.T @ (d @ psi)
            assert abs(np.linalg.norm(coefficients) - 1) < 1e-10      # stays in the doublet
            new_t[n, ka] = 2 * np.arctan2(coefficients[1], coefficients[0])
    return new_m, new_t


def all_terms(atoms, bonds):
    terms = []
    for bond in bonds:
        for p in (0, 1, 2):
            if p:
                terms.append(BondTerm(bond, p))
            for orders in ((1, 1), (1, 0), (0, 1), (2, 1), (1, 2), (2, 2), (3, 0), (0, 3)):
                terms.append(BondTerm(bond, p, orders))
    for a in atoms:
        terms += [SiteTerm(a, n) for n in (1, 2, 3, 4, 6)]
    return terms


def invariance(name, rng):
    system, atoms, bonds, basis, doublet = setup(name)
    model = MappingModel(system.cell, system.structure, atoms, all_terms(atoms, bonds),
                         basis=basis, doublet=doublet)
    worst = 0.0
    for _ in range(3):
        moments = T._random_unit(rng, (len(CELLS), 2))
        thetas = rng.uniform(0, 2 * np.pi, (len(CELLS), 2))
        row = model.rows(SupercellState(M, moments, orbitals=thetas))[0]
        for s in range(len(basis.operation_keys)):
            m2, t2 = move(system, atoms, basis, doublet, s, moments, thetas)
            row2 = model.rows(SupercellState(M, m2, orbitals=t2))[0]
            worst = max(worst, np.abs(row - row2).max())
    return len(model.names), len(model.vanishing), len(model.dependent), worst


def completeness(name, rng):
    system, atoms, bonds, basis, doublet = setup(name)
    nsym = len(basis.operation_keys)
    out = []
    for bond in bonds:
        for p in (0, 1):
            i, j, lattice = bond
            ki, kj = atoms.index(i), atoms.index(j)
            a_mat, c_mat = rng.normal(size=(5, 5)), rng.normal(size=(5, 5))
            a_mat, c_mat = a_mat + a_mat.T, c_mat + c_mat.T
            b_i, b_j = basis.doublet_vectors(i, doublet), basis.doublet_vectors(j, doublet)
            shifted = np.array([LOOKUP[tuple(int(x) for x in (cell + np.array(lattice)) % 3)]
                                for cell in CELLS])

            def f0(moments, thetas):
                total = 0.0
                for c in range(len(CELLS)):
                    o = shifted[c]
                    pi = b_i @ [np.cos(thetas[c, ki] / 2), np.sin(thetas[c, ki] / 2)]
                    pj = b_j @ [np.cos(thetas[o, kj] / 2), np.sin(thetas[o, kj] / 2)]
                    x = moments[c, ki] @ moments[o, kj]
                    total += x**p * (pi @ a_mat @ pi) * (pj @ c_mat @ pj)
                return total / len(CELLS)

            terms = [BondTerm(bond, p, o) for o in ((1, 1), (1, 0), (0, 1))]
            if p:
                terms.insert(0, BondTerm(bond, p))
            model = MappingModel(system.cell, system.structure, atoms, terms, basis=basis,
                                 doublet=doublet)
            nstate = len(model.names) + 12
            rows, values = [], []
            for _ in range(nstate):
                moments = T._random_unit(rng, (len(CELLS), 2))
                thetas = rng.uniform(0, 2 * np.pi, (len(CELLS), 2))
                rows.append(model.rows(SupercellState(M, moments, orbitals=thetas))[0])
                values.append(np.mean([f0(*move(system, atoms, basis, doublet, s, moments, thetas))
                                       for s in range(nsym)]))
            rows, values = np.array(rows), np.array(values)
            solution, *_ = np.linalg.lstsq(rows, values, rcond=None)
            residual = np.abs(values - rows @ solution).max()
            out.append((bond, p, len(model.names), np.linalg.matrix_rank(rows), residual,
                        np.std(values)))
    # the cubic single-ion term
    a_mat = rng.normal(size=(5, 5))
    a_mat = a_mat + a_mat.T
    i = atoms[0]
    b_i = basis.doublet_vectors(i, doublet)

    def g0(moments, thetas):
        total = 0.0
        for c in range(len(CELLS)):
            pi = b_i @ [np.cos(thetas[c, 0] / 2), np.sin(thetas[c, 0] / 2)]
            total += (pi @ a_mat @ pi) ** 3
        return total / len(CELLS)

    model = MappingModel(system.cell, system.structure, atoms,
                         [SiteTerm(i, n) for n in (1, 2, 3)], basis=basis, doublet=doublet)
    rows, values = [], []
    for _ in range(len(model.names) + 8):
        moments = T._random_unit(rng, (len(CELLS), 2))
        thetas = rng.uniform(0, 2 * np.pi, (len(CELLS), 2))
        rows.append(model.rows(SupercellState(M, moments, orbitals=thetas))[0])
        values.append(np.mean([g0(*move(system, atoms, basis, doublet, s, moments, thetas))
                               for s in range(nsym)]))
    rows, values = np.array(rows), np.array(values)
    solution, *_ = np.linalg.lstsq(rows, values, rcond=None)
    out.append((f"site {i} cubic", "-", len(model.names), np.linalg.matrix_rank(rows),
                np.abs(values - rows @ solution).max(), np.std(values)))
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    print("\n== A. invariance of every row under every operation, moved with D alone ==")
    for name in ("feo", "pair"):
        ncol, nvan, ndep, worst = invariance(name, rng)
        print(f"  {name}: {ncol} columns ({nvan} seeds vanish, {ndep} dependent); "
              f"max |row(X) - row(gX)| = {worst:.2e}")
    print("\n== B. the same with the pull-back in the wrong direction (W for W^T) ==")
    right = mapping._pullback_matrix
    mapping._pullback_matrix = lambda w: w
    for name in ("feo", "pair"):
        ncol, nvan, ndep, worst = invariance(name, rng)
        print(f"  {name}: {ncol} columns; max |row(X) - row(gX)| = {worst:.2e}")
    mapping._pullback_matrix = right
    print("\n== C. a generic group-averaged f in the span of the invariants ==")
    for name in ("feo", "pair"):
        for bond, p, ncol, rank, residual, scale in completeness(name, rng):
            print(f"  {name} {bond} p={p}: {ncol} columns, rank {rank}, "
                  f"max residual {residual:.2e} (std of f {scale:.2e})")
