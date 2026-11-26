"""``sublattice_exchange``: a Heisenberg fit with bonds between two sublattices.

The check is exact recovery on synthetic data whose bonds are **not** made by
the symmetry expansion under test: they are listed by brute force, every pair of
atoms within a cutoff, grouped by length and by whether the bond stays inside a
sublattice. The crystal is diamond (two H atoms on the two sites), where an
inversion with a translation swaps the sublattices, so the A-A and B-B bonds of
one length are one shell. Within 0.85 alat there are three: A-B at sqrt(3)/4
(4 bonds a cell), A-A and B-B at sqrt(2)/2 (12) and A-B at sqrt(11)/4 (12).
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from defuqumat.io.pwin import parse_pw_input
from defuqumat.system.builder import build_system
from defuqumat.workflows.spiral import sublattice_exchange

_DIAMOND = """&control
/
&system
  ibrav = 2, celldm(1) = 6.0, nat = 2, ntyp = {ntyp}, ecutwfc = 10.0
/
&electrons
/
ATOMIC_SPECIES
{species}
ATOMIC_POSITIONS alat
 {a} 0.00 0.00 0.00
 {b} 0.25 0.25 0.25
K_POINTS gamma
"""


def _crystal(labels=("H", "H")):
    species = "\n".join(f" {x} 1.0 H.pz-vbc.UPF" for x in dict.fromkeys(labels))
    text = _DIAMOND.format(ntyp=len(set(labels)), species=species,
                           a=labels[0], b=labels[1])
    system = build_system(parse_pw_input(text))
    return system.cell, system.structure


def _brute_force_bonds(cell, structure, cutoff=0.85):
    """``{(i, j, R): (length, inside)}``, one per (bond, reverse) pair, lengths in alat."""
    positions = np.asarray(structure.positions_crystal(cell))
    at = np.asarray(cell.at) / cell.alat
    bonds = {}
    for i, j in itertools.product(range(len(positions)), repeat=2):
        for lattice in itertools.product(range(-3, 4), repeat=3):
            length = float(np.linalg.norm(
                (positions[j] + np.array(lattice) - positions[i]) @ at))
            if 1e-8 < length < cutoff:
                key = min((i, j, lattice), (j, i, tuple(-x for x in lattice)))
                bonds[key] = (round(length, 6), i == j)
    return bonds


def test_three_shells_are_recovered_exactly():
    cell, structure = _crystal()
    bonds = _brute_force_bonds(cell, structure)
    groups = sorted(set(bonds.values()))
    assert [sum(1 for v in bonds.values() if v == g) for g in groups] == [4, 12, 12]
    truth = dict(zip(groups, (0.0031, -0.0012, 0.0004)))
    representatives = [next(k for k, v in bonds.items() if v == g) for g in groups]

    rng = np.random.default_rng(7)
    q = rng.uniform(-0.5, 0.5, size=(40, 3))
    phi = rng.uniform(0.0, 2.0 * np.pi, size=40)
    energy = np.full(40, -1.25)
    sublattice = np.array([0, 1])
    tau = np.asarray(structure.positions_crystal(cell))

    def theta(atom, lattice):
        """The spiral code's sense (``m_+ ~ exp(-i q . r)``), phi in the turning frame."""
        return phi * sublattice[atom] - 2 * np.pi * q @ (np.array(lattice, dtype=float) + tau[atom])

    for (i, j, lattice), key in bonds.items():
        energy -= truth[key] * np.cos(theta(j, lattice) - theta(i, (0, 0, 0)))
    fit = sublattice_exchange(q, phi, energy, cell, structure, shells=representatives,
                              sublattice=sublattice)
    assert [len(star) for star in fit.bonds] == [4, 12, 12]
    assert [set(star) for star in fit.bonds] == [
        {k for k, v in bonds.items() if v == g} for g in groups]
    assert np.allclose(fit.couplings, [truth[g] for g in groups], atol=1e-13)
    assert fit.offset == pytest.approx(-1.25, abs=1e-13)
    assert fit.residual < 1e-13

    # The same state with the angle per cell: phi_cell = phi - 2 pi q . (tau_B - tau_A).
    per_cell = phi - 2 * np.pi * q @ (tau[1] - tau[0])
    cell_fit = sublattice_exchange(q, per_cell, energy, cell, structure,
                                   shells=representatives, sublattice=sublattice,
                                   frame="cell")
    assert np.allclose(cell_fit.couplings, fit.couplings, atol=1e-13)
    # ...and the falsifier: the turning angle read as a per-cell one misses.
    wrong = sublattice_exchange(q, phi, energy, cell, structure, shells=representatives,
                                sublattice=sublattice, frame="cell")
    assert wrong.residual > 1e-4


def test_distinct_labels_split_the_shell_of_each_sublattice():
    """With the two sites labelled apart no operation swaps them, so the A-A and
    B-B bonds of one length are two shells of 6, which is the group's answer."""
    cell, structure = _crystal(("H1", "H2"))
    bonds = _brute_force_bonds(cell, structure)
    inside = [k for k, (length, same) in bonds.items() if same]
    a_a = next(k for k in inside if k[0] == 0)
    b_b = next(k for k in inside if k[0] == 1)
    fit = sublattice_exchange(np.zeros((3, 3)), np.array([0.0, 1.0, 2.0]), np.zeros(3),
                              cell, structure, shells=[a_a, b_b], sublattice=[0, 1])
    assert [len(star) for star in fit.bonds] == [6, 6]


def test_a_bond_to_an_atom_without_a_moment_is_refused():
    cell, structure = _crystal()
    with pytest.raises(ValueError, match="carries no moment"):
        sublattice_exchange(np.zeros((2, 3)), np.zeros(2), np.zeros(2), cell, structure,
                            shells=[(0, 1, (0, 0, 0))], sublattice=[0, -1])
