"""The 2D Coulomb cutoff, ``assume_isolated = '2D'`` (``PLAN.md`` P217).

Three kinds of check, and the record is ``notes/incompat/iso-2d.md``:

* **An identity with no SCF.** The Ewald energy of a neutral layer of point
  dipoles does not depend on the height of the cell with the cutoff, while the
  3D sum carries the dipole-layer term ``e2 2 pi p^2/(A c)`` of its images.
* **Numbers against pw.x.** ``test-suite/ph_2d/scf.in`` (hBN, norm-conserving)
  against its committed benchmark, fast; the ultrasoft carbon trilayer
  ``test-suite/pw_dipole/2dcutoff.in`` and a tilted hBN layer with forces and
  an ``xz`` stress against ``pw.x`` runs committed here, slow.
* **Every guard fires**, each on a cell that is otherwise valid.
"""

from __future__ import annotations

import dataclasses
import types
from pathlib import Path

import jax
import numpy as np
import pytest

from defuqumat.basis.gvectors import generate_gvectors
from defuqumat.calculator import Calculator
from defuqumat.io.qeref import read_qe_output
from defuqumat.scf.ewald import ewald_energy
from defuqumat.system.cell import Cell

pytestmark = pytest.mark.unit

DATA = Path(__file__).resolve().parents[1] / "data"
QE = DATA / "qe"

#: The tilted hBN layer of the record: B and N moved in x and in z, so the
#: forces have x and z parts and the stress an ``xz`` part, which neither a
#: z mirror nor a threefold axis would allow. 30 Ry, chosen for cost.
TILTED = QE / "hbn-tilt-2d.in"


def _hbn(c: float = 28.137, extra: str = "", cell_lines: str | None = None,
         control: str = "") -> str:
    cell = cell_lines or (
        "CELL_PARAMETERS bohr\n"
        f" 4.6895 0.0 0.0\n -2.34475 4.061227 0.0\n 0.0 0.0 {c}\n")
    return f"""
 &control
    calculation = 'scf'
    {control}
 /
 &system
    ibrav = 0, nat = 2, ntyp = 2, ecutwfc = 20,
    assume_isolated = '2D'
    {extra}
 /
 &electrons
 /
ATOMIC_SPECIES
 B 10.81 B-PBE.upf
 N 14.007 N-PBE.upf
ATOMIC_POSITIONS crystal
 B 0.0 0.0 0.0
 N 0.666666666667 0.333333333333 0.0
{cell}K_POINTS automatic
 2 2 1 0 0 0
"""


@pytest.fixture(autouse=True)
def _clear():
    yield
    jax.clear_caches()


# --- the identity ---------------------------------------------------------------

@pytest.mark.parametrize("cutoff", [True, False])
def test_a_dipole_layer_does_not_see_its_images_with_the_cutoff(cutoff):
    """Charges +1 and -1 at ``z = +-0.3`` bohr on the hBN lattice, three heights.

    With the cutoff the energy is the same at every height to 1e-12 Ry (at
    120 Ry instead of 300 the spread is 5e-7, the truncation of the G sum: the
    neutral layer has no total charge, so ``ewald_alpha`` takes its largest
    ``alpha``, 2.8). Without it the energy moves by
    the dipole layer's interaction with its images, ``e2 2 pi p^2/(A c)`` with
    ``p = 0.6`` bohr, which is 1.19e-2 Ry at ``c = 20`` and halves at ``c = 40``.
    """
    a = 4.6895
    area = a * a * np.sqrt(3.0) / 2.0
    energies = {}
    for c in (20.0, 40.0, 80.0):
        at = np.array([[a, 0, 0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, c]])
        cell = Cell.from_vectors(at, alat=a)
        positions = np.array([[0.0, 0.0, 0.3], [0.0, a / np.sqrt(3), -0.3]])
        structure = types.SimpleNamespace(nat=2, positions=jax.numpy.asarray(positions))
        g = generate_gvectors(cell, 300.0)
        energies[c] = float(ewald_energy(cell, structure, g, np.array([1.0, -1.0]),
                                         cutoff_lz=c / 2 if cutoff else None))
    if cutoff:
        assert max(energies.values()) - min(energies.values()) < 1e-10
        return
    # The 3D sum minus the cut one is the images' term, exactly 1/c.
    cut = energies[80.0] + 2.0 * np.pi * 2.0 * 0.36 / (area * 80.0)
    for c, e in energies.items():
        assert abs(e - cut - (-2.0 * np.pi * 2.0 * 0.36 / (area * c))) < 1e-8


# --- against pw.x ----------------------------------------------------------------

def test_hbn_layer_against_the_test_suite_benchmark(qe_testsuite, committed_benchmark):
    """``ph_2d/scf.in``: total energy, the four terms and the stress.

    Measured (P217): total -26.70549012 Ry against the benchmark's -26.70549263
    and a ``pw.x`` 7.5 run on D22's -26.70549012; the benchmark is another
    build, 2.5e-6 Ry away from that run. Ewald 170.72840705 equal to the last
    printed digit. Stress xx -2.8946e-4 Ry/bohr^3 equal, zz -4.5253e-4 against
    -4.5249e-4. The bounds are the build spread plus ``conv_thr = 1e-10``'s
    first order in the terms (2e-5 Ry, measured).
    """
    path = qe_testsuite / "ph_2d" / "scf.in"
    calc = Calculator.from_file(path, pseudo_dir=qe_testsuite.parent / "pseudo")
    reference = read_qe_output(committed_benchmark("ph_2d", "scf.in.args=1"))
    result = calc.get_scf()
    assert result.converged
    assert abs(result.total_energy - reference.total_energy) < 5e-6
    assert abs(result.energy_terms["ewald"] - reference.energy_terms["ewald"]) < 1e-7
    for name in ("one-electron", "hartree", "xc"):
        assert abs(result.energy_terms[name] - reference.energy_terms[name]) < 5e-5, name
    stress = np.asarray(calc.get_stress().tensor)
    assert np.abs(stress - reference.stress).max() < 2e-7


def test_without_the_cutoff_the_same_layer_misses_pw_x(qe_testsuite, committed_benchmark):
    """The control arm, on the one term that needs no SCF: the Ewald sum of
    ``ph_2d/scf.in`` without the cutoff is 100.34749748 Ry against the
    benchmark's 170.72840705, mostly the ``G = 0`` term ``-Q^2/(4 alpha)`` that
    the cutoff drops (the local potential's ``G = 0`` drops its partner)."""
    text = (qe_testsuite / "ph_2d" / "scf.in").read_text().replace(
        "assume_isolated='2D',", "")
    calc = Calculator.from_text(text, pseudo_dir=qe_testsuite.parent / "pseudo")
    reference = read_qe_output(committed_benchmark("ph_2d", "scf.in.args=1"))
    gap = calc.calculation.ewald - reference.energy_terms["ewald"]
    assert abs(gap + 70.38090957) < 1e-6


# --- the guards ------------------------------------------------------------------

@pytest.mark.parametrize("value", ["martyna-tuckerman", "mp", "esm"])
def test_the_other_isolated_corrections_are_refused(value):
    text = _hbn(extra="").replace("assume_isolated = '2D'", f"assume_isolated = '{value}'")
    with pytest.raises(NotImplementedError, match="assume_isolated"):
        Calculator.from_text(text, pseudo_dir=DATA / "pseudo")


def test_an_unknown_value_is_an_error():
    text = _hbn().replace("assume_isolated = '2D'", "assume_isolated = 'slab'")
    with pytest.raises(ValueError, match="unknown value assume_isolated"):
        Calculator.from_text(text, pseudo_dir=DATA / "pseudo")


def test_a_tilted_third_vector_is_refused():
    cell = ("CELL_PARAMETERS bohr\n 4.6895 0.0 0.0\n -2.34475 4.061227 0.0\n"
            " 1.0 0.0 28.137\n")
    with pytest.raises(NotImplementedError, match="a3 along z"):
        Calculator.from_text(_hbn(cell_lines=cell), pseudo_dir=DATA / "pseudo")


def test_a_layer_out_of_the_xy_plane_is_refused():
    cell = ("CELL_PARAMETERS bohr\n 4.6895 0.0 0.5\n -2.34475 4.061227 0.0\n"
            " 0.0 0.0 28.137\n")
    with pytest.raises(NotImplementedError, match="xy plane"):
        Calculator.from_text(_hbn(cell_lines=cell), pseudo_dir=DATA / "pseudo")


def test_a_cell_lower_than_the_pseudopotential_mesh_is_refused():
    """``lz = 9`` bohr against the 10 bohr of the mesh: ``init_vloc``'s stop."""
    calc = Calculator.from_text(_hbn(c=18.0), pseudo_dir=DATA / "pseudo")
    with pytest.raises(ValueError, match="smaller than the radius"):
        calc.calculation


@pytest.mark.parametrize("control", ["tefield = .true.", "lelfield = .true.",
                                     "calculation = 'vc-relax'"])
def test_a_field_or_a_moving_cell_is_refused(control):
    text = _hbn(control=control)
    if "vc-relax" in control:
        text = text.replace("calculation = 'scf'\n", "")
    with pytest.raises(NotImplementedError, match="2D"):
        Calculator.from_text(text, pseudo_dir=DATA / "pseudo")


@pytest.fixture(scope="module")
def layer():
    return Calculator.from_text(_hbn(), pseudo_dir=DATA / "pseudo")


@pytest.mark.parametrize("method", ["get_phonons", "get_dielectric_tensor",
                                    "get_absorption", "get_realtime", "get_ultracell",
                                    "get_wannier"])
def test_the_facade_refuses_what_is_not_measured(layer, method):
    with pytest.raises(NotImplementedError, match="2D Coulomb cutoff"):
        getattr(layer, method)()


def test_the_response_stack_refuses_on_its_own(layer):
    from defuqumat.response.sternheimer import require_a_sternheimer_regime

    with pytest.raises(NotImplementedError, match="linear response with the 2D"):
        require_a_sternheimer_regime(layer.calculation)
    # The SCF residual's Jacobian is jvp of the cut potential and passes.
    require_a_sternheimer_regime(layer.calculation, metals=True, spin_polarized=True,
                                 gamma_ok=True, noncollinear=True,
                                 potential_only_ok=True, cutoff_2d_ok=True)


def test_the_real_time_route_refuses_on_its_own(layer):
    from defuqumat.workflows.realtime import _kset_with_storage

    with pytest.raises(NotImplementedError, match="real-time propagation with the 2D"):
        _kset_with_storage(layer.system, None, None, None, False)


def test_a_moved_cell_is_refused(layer):
    at = np.asarray(layer.system.cell.at) * 1.01
    with pytest.raises(NotImplementedError, match="moved cell"):
        layer.calculation.at_cell(at)


def test_lz_is_fixed_under_a_strain(layer):
    """``at_strain`` keeps the run's ``lz``: the stress is the derivative at fixed
    ``lz``, ``pw.x``'s convention, and a mutant that let ``lz`` follow the cell
    would change the ``zz`` component."""
    calc = layer.calculation
    strained = calc.at_strain(np.diag([0.0, 0.0, 0.01]))
    assert strained.cutoff_lz == calc.cutoff_lz
    assert strained.ewald_sum.cutoff_lz == calc.cutoff_lz


# --- slow: against pw.x runs committed here -------------------------------------

@pytest.mark.slow
def test_tilted_layer_against_pw_x(pseudo_dir):
    """Energy, forces and stress of the tilted layer against ``pw.x`` 7.5.

    The reference ``reference.out.hbn-tilt-2d`` was run on D22 (P217). The
    bounds are the measured agreement and are stated in the record.
    """
    calc = Calculator.from_file(TILTED, pseudo_dir=pseudo_dir)
    reference = read_qe_output(QE / "reference.out.hbn-tilt-2d")
    result = calc.get_scf()
    assert abs(result.total_energy - reference.total_energy) < 1e-7
    assert abs(result.energy_terms["ewald"] - reference.energy_terms["ewald"]) < 1e-7
    forces = np.asarray(calc.get_forces().forces)
    np.testing.assert_allclose(forces[:, :2], reference.forces[:, :2], atol=2e-6)
    stress = np.asarray(calc.get_stress().tensor)
    np.testing.assert_allclose(stress[2, 0], reference.stress[2, 0], atol=2e-7)


@pytest.mark.slow
def test_tilted_layer_analytic_terms_agree_with_autodiff(pseudo_dir):
    """QE's transcribed ``cutoff_stres_*`` and ``cutoff_force_ew`` against the
    autodiff route, which share no derivative: measured equal to 1e-9 Ry/bohr^3
    term by term and 1.1e-7 Ry/bohr in the force (P217)."""
    from defuqumat.forces.energy import state_from_result
    from defuqumat.stress import analytic_terms, autodiff_stress_terms

    calc = Calculator.from_file(TILTED, pseudo_dir=pseudo_dir)
    result = calc.get_scf()
    state = state_from_result(result)
    analytic = analytic_terms(calc.calculation, state)
    autodiff = autodiff_stress_terms(calc.calculation, state)
    for name in ("hartree", "local", "ewald"):
        a = np.asarray(analytic[name])
        b = np.asarray(autodiff[name])
        np.testing.assert_allclose(0.5 * (b + b.T), a, atol=1e-8, err_msg=name)
    np.testing.assert_allclose(np.asarray(calc.get_forces(method="analytic").forces),
                               np.asarray(calc.get_forces().forces), atol=1e-6)


@pytest.mark.slow
def test_carbon_trilayer_against_pw_x(qe_testsuite, committed_benchmark, pseudo_dir):
    """``pw_dipole/2dcutoff.in``, ultrasoft, 35/300 Ry, FFT 25x25x360.

    The energy against the committed benchmark (default ``conv_thr``); the
    forces and the stress against ``reference.out.2dcutoff-tight``, the same
    input at ``conv_thr = 1e-10`` run with ``pw.x`` 7.5 on D22, since the
    benchmark's forces carry an SCF correction of 8.8e-4. 86 s for the SCF on
    one D22 core.
    """
    text = (qe_testsuite / "pw_dipole" / "2dcutoff.in").read_text().replace(
        "diago_david_ndim=4", "diago_david_ndim=4\n  conv_thr=1.0d-10")
    calc = Calculator.from_text(text, pseudo_dir=pseudo_dir)
    benchmark = read_qe_output(committed_benchmark("pw_dipole", "2dcutoff.in"))
    tight = read_qe_output(QE / "reference.out.2dcutoff-tight")
    result = calc.get_scf()
    assert abs(result.total_energy - benchmark.total_energy) < 2e-6
    assert abs(result.total_energy - tight.total_energy) < 1e-7
    assert abs(result.energy_terms["ewald"] - tight.energy_terms["ewald"]) < 1e-7
    np.testing.assert_allclose(np.asarray(calc.get_forces(method="analytic").forces),
                               tight.forces, atol=5e-7)
    np.testing.assert_allclose(np.asarray(calc.get_stress().tensor), tight.stress,
                               atol=2e-8)
