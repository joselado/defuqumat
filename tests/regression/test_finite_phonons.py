"""Phonons by finite displacements, and the force an orbital order allows (``PLAN.md`` P214).

Slow: every function runs SCFs. The bounds are from the D22 runs of
``notes/spin-orbital/stage8/`` (one core each, at ``fc5d5b4d``); this file was
written from them and not run in the session that wrote it.

* Silicon and AlAs (norm-conserving LDA, 16 Ry, 4x4x4, conv_thr 1e-12): the
  finite route against ``get_phonons()`` on the same cell. Measured: the optical
  mode 0.03 cm^-1 below (516.8208 against 516.8506 on silicon, 366.3259 against
  366.3514 on AlAs, the analytic part of a polar cell), the force constants
  4.1e-5 and 4.3e-5 Ry/bohr^2 apart. The bound is 0.1 cm^-1 and 1e-4.
* FeO at 2x2x2 (U = 4.3 eV, nosym), the state m with ``e_g'+`` on Fe1 and
  ``a_1g`` on Fe2: the O force along [11-2], which the threefold axis of the
  symmetric state forbids, against a central difference of the energy over a
  displacement that keeps the inversion. Measured 7.979944e-3 from the forces,
  7.964165e-3 and 7.984367e-3 at 0.01 and 0.02 bohr. The control is state b,
  ``a_1g`` on both irons, where the same combination reads 2.7e-6.
"""

import numpy as np
import pytest

from defuqumat import Calculator
from defuqumat.units import RY_TO_EV, BOHR_TO_ANGSTROM

pytestmark = pytest.mark.slow


def _two_atom(pseudo_dir, species):
    pseudos = {"Si": "Si.pz-vbc.UPF", "Al": "Al.pz-vbc.UPF", "As": "As.pz-bhs.UPF"}
    return Calculator.from_keywords(
        lattice="fcc", a=5.43 if species[0] == "Si" else 5.596,
        atoms=[(species[0], (0, 0, 0)), (species[1], (0.25, 0.25, 0.25))],
        pseudos={s: pseudos[s] for s in set(species)}, pseudo_dir=str(pseudo_dir),
        ecut=16.0 * RY_TO_EV, kmesh=(4, 4, 4), qe={"electrons": {"conv_thr": 1e-12}})


@pytest.mark.parametrize("species", [("Si", "Si"), ("Al", "As")])
def test_the_finite_route_meets_the_linear_response(pseudo_dir, species):
    calc = _two_atom(pseudo_dir, species)
    calc.get_scf()
    linear = calc.get_phonons()
    finite = calc.get_phonons(method="finite")
    assert finite.displaced_atoms == ((0,) if species[0] == species[1] else (0, 1))
    assert np.abs(finite.frequencies[3:] - linear.frequencies[3:]).max() < 0.1
    assert np.abs(finite.matrix - linear.matrix).max() < 1e-4


def _feo(pseudo_dir):
    a = 8.19 * BOHR_TO_ANGSTROM
    return Calculator.from_keywords(
        lattice=a * np.array([[0.5, 0.5, 1.0], [0.5, 1.0, 0.5], [1.0, 0.5, 0.5]]),
        atoms=[("O", (0.25,) * 3), ("O", (0.75,) * 3), ("Fe1", (0, 0, 0)),
               ("Fe2", (0.5,) * 3)],
        pseudos={"O": "O.pz-rrkjus.UPF", "Fe1": "Fe.pz-nd-rrkjus.UPF",
                 "Fe2": "Fe.pz-nd-rrkjus.UPF"}, pseudo_dir=str(pseudo_dir),
        ecut=30.0 * RY_TO_EV, ecutrho=240.0 * RY_TO_EV, kmesh=(2, 2, 2), nbands=20,
        smearing=0.01 * RY_TO_EV, spin="collinear", hubbard={"U": {"Fe1-3d": 4.3, "Fe2-3d": 4.3}},
        qe={"system": {"starting_magnetization(2)": 0.5, "starting_magnetization(3)": -0.5,
                       "hubbard_occ(2,1)": 6.0, "hubbard_occ(3,1)": 6.0, "nosym": True},
            "electrons": {"mixing_mode": "plain", "mixing_beta": 0.3, "conv_thr": 1e-11}})


A1G = np.array([0.0, -1.0, -1.0, 0.0, 1.0]) / np.sqrt(3.0)
EGP = np.array([0.0, 1.0, 1.0, 0.0, 2.0]) / np.sqrt(6.0)
N = np.array([1.0, 1.0, -2.0]) / np.sqrt(6.0)


def _seeded(calc, first, second):
    from defuqumat.hubbard import seed_occupations
    from defuqumat.hubbard.orbitals import complete_orbitals
    ns = seed_occupations(calc.calculation, {
        2: (np.ones(5), [1, 0, 0, 0, 0], complete_orbitals(first)),
        3: (np.ones(5), [1, 0, 0, 0, 0], complete_orbitals(second))})
    calc.get_scf(starting_ns=ns, max_iterations=300)
    return calc


@pytest.mark.parametrize("state, force, tolerance", [
    ("m", -7.98e-3, 3e-5),   # the order allows it
    ("b", 0.0, 1e-5),        # the threefold axis forbids it
])
def test_the_force_of_an_orbital_order_is_a_derivative_of_the_energy(
        pseudo_dir, state, force, tolerance):
    calc = _seeded(_feo(pseudo_dir), EGP if state == "m" else A1G, A1G)
    forces = np.asarray(calc.get_forces().forces)
    predicted = -float((forces[0] - forces[1]) @ N)
    assert abs(predicted - force) < tolerance
    h = 0.02
    positions = np.asarray(calc.system.structure.positions)
    energies = []
    for sign in (+1, -1):
        moved = positions.copy()
        moved[0] += sign * h * N
        moved[1] -= sign * h * N
        child = calc.with_positions(moved)
        energies.append(child.get_scf(max_iterations=300).total_energy)
        # It stayed in the state it started from.
        assert max(child.get_scf(max_iterations=300).ns_distance_from_start.values()) < 0.1
    central = (energies[0] - energies[1]) / (2 * h)
    assert abs(central - predicted) < tolerance
