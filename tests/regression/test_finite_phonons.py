"""Phonons by finite displacements, and the force an orbital order allows (``PLAN.md`` P214).

Slow: every function runs SCFs. The bounds are from the D22 runs of
``notes/spin-orbital/stage8/`` (one core each, at ``fc5d5b4d``); this file was
written from them and not run in the session that wrote it.

* Silicon and AlAs (norm-conserving LDA, 16 Ry, 4x4x4, conv_thr 1e-12): the
  finite route against ``get_phonons()`` on the same cell. Measured: the optical
  mode 0.03 cm^-1 below (516.8208 against 516.8506 on silicon, 366.3259 against
  366.3514 on AlAs, the analytic part of a polar cell), the force constants
  4.1e-5 and 4.3e-5 Ry/bohr^2 apart. The bound is 0.1 cm^-1 and 1e-4.
* The same against the star of a shifted 4x4x4 grid (``REVIEW.md`` of Stage 8,
  finding 1), not measured with the star at this mesh; at 2x2x2 the fast test
  ``tests/unit/test_finite_phonons.py`` carries it.
* FeO at 2x2x2 (U = 4.3 eV, nosym), the state m with ``e_g'+`` on Fe1 and
  ``a_1g`` on Fe2: the O force along [11-2], which the threefold axis of the
  symmetric state forbids, against a central difference of the energy over a
  displacement that keeps the inversion. **With Perdew-Wang correlation**
  (``functional="sla+pw"``) at ``conv_thr = 1e-12``: with the datasets' own
  Perdew-Zunger the energy is a staircase of up to 1.5e-6 Ry (its step at
  r_s = 1) and the difference scattered by 1.6e-5 Ry/bohr; with Perdew-Wang it
  meets the force to 1.14e-6 and 1.38e-6 at 0.01 and 0.02 bohr. The state b
  row is not a check of the derivative, since both sides are zero by symmetry.
"""

import numpy as np
import pytest

from defuqumat import Calculator
from defuqumat.units import RY_TO_EV, BOHR_TO_ANGSTROM

pytestmark = pytest.mark.slow


def _two_atom(pseudo_dir, species, shift=(0, 0, 0)):
    pseudos = {"Si": "Si.pz-vbc.UPF", "Al": "Al.pz-vbc.UPF", "As": "As.pz-bhs.UPF"}
    return Calculator.from_keywords(
        lattice="fcc", a=5.43 if species[0] == "Si" else 5.596,
        atoms=[(species[0], (0, 0, 0)), (species[1], (0.25, 0.25, 0.25))],
        pseudos={s: pseudos[s] for s in set(species)}, pseudo_dir=str(pseudo_dir),
        ecut=16.0 * RY_TO_EV, kmesh=(4, 4, 4), kshift=shift,
        qe={"electrons": {"conv_thr": 1e-12}})


@pytest.mark.parametrize("species, shift", [
    (("Si", "Si"), (0, 0, 0)),
    (("Al", "As"), (0, 0, 0)),
    # A grid the group does not map onto itself: the displaced runs sum its
    # star (REVIEW.md finding 1; on the raw grid 4.7e-5 here, 2.0e-3 at 2x2x2).
    (("Si", "Si"), (1, 1, 1)),
])
def test_the_finite_route_meets_the_linear_response(pseudo_dir, species, shift):
    calc = _two_atom(pseudo_dir, species, shift)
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
        # Perdew-Wang: Perdew-Zunger has a step at r_s = 1 that makes E(h) a
        # staircase of up to 1.5e-6 Ry on this cell (the trap of traps.md).
        functional="sla+pw",
        qe={"system": {"starting_magnetization(2)": 0.5, "starting_magnetization(3)": -0.5,
                       "hubbard_occ(2,1)": 6.0, "hubbard_occ(3,1)": 6.0, "nosym": True},
            "electrons": {"mixing_mode": "plain", "mixing_beta": 0.3, "conv_thr": 1e-12}})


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
    # The order allows it, and the central difference of the energy is its
    # derivative. Measured with Perdew-Wang at conv_thr 1e-12 (slow_check_pw.py,
    # logs/slow_pw12.log): the force -8.057500e-3, the central difference
    # -8.056361e-3 and -8.056117e-3 at h = 0.01 and 0.02, so 1.14e-6 and
    # 1.38e-6 off. At 1e-11 the force alone moved by 3.8e-6 (-8.061256e-3).
    ("m", -8.0575e-3, 5e-6),
    # Not a check of the derivative (both sides are zero by symmetry): it says
    # that state b kept the symmetry that forbids the force (9.8e-7 measured).
    ("b", 0.0, 5e-6),
])
def test_the_force_of_an_orbital_order_is_a_derivative_of_the_energy(
        pseudo_dir, state, force, tolerance):
    calc = _seeded(_feo(pseudo_dir), EGP if state == "m" else A1G, A1G)
    forces = np.asarray(calc.get_forces().forces)
    predicted = -float((forces[0] - forces[1]) @ N)
    assert abs(predicted - force) < 2 * tolerance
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
