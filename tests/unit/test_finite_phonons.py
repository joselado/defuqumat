"""The assembly of finite-displacement phonons, on a harmonic model (``PLAN.md`` P214).

``run_finite_phonons(forces_at=...)`` takes the forces from a function instead
of an SCF, so what is checked here in seconds is everything but the forces:
which atoms are displaced, the central difference, the fill of an orbit's rows
by the group, the sum rule as an option, and the refusal of a displaced run
that left its DFT+U solution. The force constants of the model are a random
matrix made symmetric under the crystal's group and under the exchange of the
pair, so the exact answer is known; an anharmonic cubic term checks that the
difference is central. The comparison with the linear response and the DFT+U
run are the slow file ``tests/regression/test_finite_phonons.py``.
"""

import numpy as np
import pytest

from defuqumat import Calculator
from defuqumat.workflows.finite_phonons import (FinitePhonons, assemble_force_constants,
                                                representatives, run_finite_phonons)

pytestmark = pytest.mark.unit

A_SI = 5.43


class _Converged:
    converged = True


def _calculator(pseudo_dir, *, species=("Si", "Si"), nosym=False, kmesh=(2, 2, 2)):
    pseudos = {"Si": "Si.pz-vbc.UPF", "Al": "Al.pz-vbc.UPF", "As": "As.pz-bhs.UPF"}
    qe = {"system": {"nosym": True}} if nosym else {}
    return Calculator.from_keywords(
        lattice="fcc", a=A_SI,
        atoms=[(species[0], (0, 0, 0)), (species[1], (0.25, 0.25, 0.25))],
        pseudos={s: pseudos[s] for s in set(species)}, pseudo_dir=str(pseudo_dir),
        ecut=80.0, kmesh=kmesh, qe=qe)


def _model(calculation, seed=0):
    """A force-constant matrix with the group's symmetry, the pair symmetry and the sum rule."""
    nat = calculation.system.structure.nat
    rng = np.random.default_rng(seed)
    phi = rng.normal(size=(nat, 3, nat, 3)) * 0.1
    for _ in range(4):
        phi = 0.5 * (phi + phi.transpose(2, 3, 0, 1))
        phi = calculation.symmetrize_atom_pair_tensor(phi)
        for atom in range(nat):
            phi[atom, :, atom, :] -= phi[atom].sum(axis=1)
    # A stable lattice, so that the three lowest modes are the acoustic ones.
    if np.linalg.eigvalsh(phi.reshape(3 * nat, 3 * nat)).sum() < 0:
        phi = -phi
    return phi


def _harmonic(phi, positions0, cubic=0.0):
    nat = phi.shape[0]

    def forces_at(positions):
        u = (np.asarray(positions) - positions0).reshape(3 * nat)
        flat = phi.reshape(3 * nat, 3 * nat)
        forces = -(flat @ u) - cubic * u ** 2
        return forces.reshape(nat, 3), {"energy": 0.0, "iterations": 1, "ns_distance": None}

    return forces_at


def test_one_atom_per_orbit_is_displaced_and_the_orbit_is_filled(pseudo_dir):
    calc = _calculator(pseudo_dir)
    calculation = calc.calculation
    assert calculation.use_symmetry
    chosen, sizes = representatives(calculation)
    assert chosen == (0,) and list(sizes) == [2, 2]
    phi = _model(calculation)
    positions0 = np.asarray(calculation.system.structure.positions)
    phonons = run_finite_phonons(calc.system, calc.pseudos, _Converged(),
                                 calculation=calculation, displacement=0.02,
                                 forces_at=_harmonic(phi, positions0, cubic=0.3))
    assert isinstance(phonons, FinitePhonons)
    assert phonons.displaced_atoms == (0,) and len(phonons.runs) == 6
    # The cubic term is even in u, so the central difference cancels it exactly.
    np.testing.assert_allclose(phonons.matrix, phi, atol=1e-12)
    assert phonons.asymmetry < 1e-12


def test_without_the_orbit_weight_the_filled_rows_are_wrong(pseudo_dir):
    """The guard of the fill: the rows of a representative alone are half the answer."""
    calc = _calculator(pseudo_dir)
    calculation = calc.calculation
    phi = _model(calculation, seed=1)
    rows = {0: phi[0]}
    right = assemble_force_constants(rows, 2, np.array([2, 2]),
                                     calculation.symmetrize_atom_pair_tensor)
    wrong = assemble_force_constants(rows, 2, np.array([1, 1]),
                                     calculation.symmetrize_atom_pair_tensor)
    np.testing.assert_allclose(right, phi, atol=1e-12)
    assert np.abs(wrong - phi).max() > 0.1 * np.abs(phi).max()


def test_two_orbits_and_nosym_displace_every_atom(pseudo_dir):
    calc = _calculator(pseudo_dir, species=("Al", "As"))
    assert representatives(calc.calculation)[0] == (0, 1)
    nosym = _calculator(pseudo_dir, nosym=True)
    assert not nosym.calculation.use_symmetry
    chosen, sizes = representatives(nosym.calculation)
    assert chosen == (0, 1) and list(sizes) == [1, 1]
    phi = _model(calc.calculation, seed=2)
    positions0 = np.asarray(calc.calculation.system.structure.positions)
    phonons = run_finite_phonons(calc.system, calc.pseudos, _Converged(),
                                 calculation=calc.calculation,
                                 forces_at=_harmonic(phi, positions0))
    np.testing.assert_allclose(phonons.matrix, phi, atol=1e-12)
    assert len(phonons.runs) == 12


def test_the_sum_rule_is_an_option(pseudo_dir):
    calc = _calculator(pseudo_dir)
    calculation = calc.calculation
    phi = _model(calculation, seed=3)
    # A uniform residue on each diagonal block, which breaks the sum rule.
    broken = phi + 0.002 * np.einsum("ab,ij->aibj", np.eye(2), np.eye(3))
    positions0 = np.asarray(calculation.system.structure.positions)
    plain = run_finite_phonons(calc.system, calc.pseudos, _Converged(),
                               calculation=calculation,
                               forces_at=_harmonic(broken, positions0))
    imposed = run_finite_phonons(calc.system, calc.pseudos, _Converged(),
                                 calculation=calculation, acoustic_sum_rule=True,
                                 forces_at=_harmonic(broken, positions0))
    assert plain.acoustic_residue > 10.0
    assert imposed.acoustic_residue < 1e-4


def test_a_displaced_run_that_left_its_solution_is_refused(pseudo_dir):
    calc = _calculator(pseudo_dir)
    calculation = calc.calculation
    phi = _model(calculation)
    positions0 = np.asarray(calculation.system.structure.positions)
    harmonic = _harmonic(phi, positions0)
    calls = []

    def leaves(positions):
        forces, record = harmonic(positions)
        calls.append(1)
        record["ns_distance"] = 0.4 if len(calls) == 3 else 1e-3
        return forces, record

    with pytest.raises(RuntimeError, match="another solution of the DFT\\+U functional"):
        run_finite_phonons(calc.system, calc.pseudos, _Converged(),
                           calculation=calculation, forces_at=leaves)
    # Under the bound it runs.
    calls.clear()
    run_finite_phonons(calc.system, calc.pseudos, _Converged(), calculation=calculation,
                       forces_at=leaves, max_ns_distance=0.5)


def test_an_unconverged_reference_is_refused(pseudo_dir):
    calc = _calculator(pseudo_dir)

    class _Unconverged:
        converged = False

    with pytest.raises(ValueError, match="converged ground state"):
        run_finite_phonons(calc.system, calc.pseudos, _Unconverged(),
                           calculation=calc.calculation, forces_at=lambda p: None)


def test_without_symmetry_samples_the_whole_grid(pseudo_dir):
    calc = _calculator(pseudo_dir, kmesh=(4, 4, 4))
    symmetric = calc.system
    whole = symmetric.without_symmetry()
    assert whole.nosym and not symmetric.nosym
    # Every point of the 4x4x4 grid: nosym here does not pair k with -k.
    assert len(np.asarray(symmetric.kpoints.weights)) < len(np.asarray(whole.kpoints.weights)) == 64
    np.testing.assert_allclose(np.sum(whole.kpoints.weights), np.sum(symmetric.kpoints.weights))
    assert whole.without_symmetry() is whole


def test_an_unknown_method_is_refused(pseudo_dir):
    with pytest.raises(ValueError, match="unknown phonon method"):
        _calculator(pseudo_dir).get_phonons(method="frozen")


def test_a_group_that_swaps_the_spins_is_refused_before_anything_is_read():
    """``use_spinflip``: the group average of the rows under a channel swap is not measured."""
    from pathlib import Path
    from types import SimpleNamespace

    from defuqumat.system.builder import system_from_file

    system = system_from_file(Path(__file__).parents[1] / "data" / "qe" / "rutile-h-spinflip.in")
    with pytest.raises(NotImplementedError, match="use_spinflip"):
        run_finite_phonons(system, None, None, calculation=SimpleNamespace(system=system))


# ----------------------------------------------------------------------
# the real route, with SCFs, on two-atom silicon at 12 Ry
# ----------------------------------------------------------------------

def _silicon(pseudo_dir, *, shift=(0, 0, 0), nosym=False):
    from defuqumat.units import RY_TO_EV

    qe = {"electrons": {"conv_thr": 1e-12}}
    if nosym:
        qe["system"] = {"nosym": True}
    return Calculator.from_keywords(
        lattice="fcc", a=10.20 * 0.529177210903,
        atoms=[("Si", (0, 0, 0)), ("Si", (0.25, 0.25, 0.25))],
        pseudos={"Si": "Si.pz-vbc.UPF"}, pseudo_dir=str(pseudo_dir),
        ecut=12.0 * RY_TO_EV, kmesh=(2, 2, 2), kshift=shift, qe=qe, announce=False)


def test_the_real_route_takes_the_forces_before_sumfor(pseudo_dir):
    """One atom moved, 6 SCFs on the 8 points of the star, against the linear response.

    The sum over the force index is not zero: the forces are differenced
    before their net force is removed (8.4e-5 measured; 5.6e-17 with the
    corrected forces, the sum rule applied silently).
    """
    calc = _silicon(pseudo_dir)
    calc.get_scf()
    finite = calc.get_phonons(method="finite")
    linear = calc.get_phonons()
    assert finite.displaced_atoms == (0,) and finite.nks == 8
    assert np.abs(finite.centre_forces).max() < 1e-6
    assert np.abs(finite.matrix - linear.matrix).max() < 1e-4
    assert np.abs(finite.matrix.sum(axis=2)).max() > 1e-7


def test_a_shifted_grid_is_sampled_on_its_star(pseudo_dir):
    """The shifted 2x2x2 grid of fcc: 8 raw points, a star of 32 (REVIEW.md finding 1).

    On the raw grid the twin was another crystal: a force of 2.0e-3 Ry/bohr at
    the symmetric positions and the matrix 2.0e-3 from the linear response.
    """
    calc = _silicon(pseudo_dir, shift=(1, 1, 1))
    star = calc.system.without_symmetry().kpoints
    assert len(np.asarray(star.weights)) == 32
    np.testing.assert_allclose(np.sum(star.weights), np.sum(calc.system.kpoints.weights))
    calc.get_scf()
    finite = calc.get_phonons(method="finite")
    linear = calc.get_phonons()
    assert finite.nks == 32 and np.abs(finite.centre_forces).max() < 1e-6
    assert np.abs(finite.matrix - linear.matrix).max() < 1e-4


def test_a_twin_on_another_k_set_is_refused_at_the_centre(pseudo_dir):
    """The guard of the centre fires on the raw shifted grid, the defect it is there for."""
    calc = _silicon(pseudo_dir, shift=(1, 1, 1))
    calc.get_scf()
    raw = _silicon(pseudo_dir, shift=(1, 1, 1), nosym=True).calculation
    assert len(np.asarray(raw.system.kpoints.weights)) == 8
    with pytest.raises(RuntimeError, match="differ from the reference"):
        run_finite_phonons(calc.system, calc.pseudos, calc.scf_result,
                           calculation=calc.calculation, displaced_calculation=raw,
                           conv_thr=1e-12)


def test_a_displaced_calculation_with_symmetry_is_refused(pseudo_dir):
    calc = _silicon(pseudo_dir)
    calc.get_scf()
    with pytest.raises(ValueError, match="uses symmetry"):
        run_finite_phonons(calc.system, calc.pseudos, calc.scf_result,
                           calculation=calc.calculation,
                           displaced_calculation=calc.calculation)


def test_a_named_start_is_refused(pseudo_dir):
    calc = _silicon(pseudo_dir)
    calc.get_scf()
    with pytest.raises(ValueError, match="starts from the reference state"):
        calc.get_phonons(method="finite", starting_ns=None)


def test_the_hermitisation_and_its_measure(pseudo_dir):
    """An antisymmetric part of the forces is measured by ``asymmetry`` and removed."""
    calc = _calculator(pseudo_dir, nosym=True)
    calculation = calc.calculation
    phi = _model(_calculator(pseudo_dir).calculation, seed=4)
    skew = np.zeros_like(phi)
    skew[0, 0, 1, 1], skew[1, 1, 0, 0] = 1e-3, -1e-3
    positions0 = np.asarray(calculation.system.structure.positions)
    phonons = run_finite_phonons(calc.system, calc.pseudos, _Converged(),
                                 calculation=calculation,
                                 forces_at=_harmonic(phi + skew, positions0))
    assert abs(phonons.asymmetry - 2e-3) < 1e-9
    np.testing.assert_allclose(phonons.matrix, phi, atol=1e-12)


def test_without_symmetry_drops_the_kept_operations(pseudo_dir):
    from defuqumat.system.symmetry import operation_keys

    system = _calculator(pseudo_dir).system
    group = system.symmetry_group(parent=True)
    first = [i for i, r in enumerate(group.rotation_array()) if (r == np.eye(3)).all()][0]
    kept = system.with_kept_operations((operation_keys(group)[first],))
    assert kept.kept_operations
    whole = kept.without_symmetry()
    assert whole.nosym and whole.kept_operations == ()
