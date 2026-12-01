"""The third derivatives walked a k-chunk at a time against the whole-k route.

``notes/GPU-MEMORY-NEXT.md`` item 2 (:mod:`defuqumat.response.chunked_third`). The
same re-diagonalised states give the field response twice, once whole and once
walked with its stores in host memory, and the same tangents (the whole route's
strain or displacement response) are handed to the whole route's third
derivative and to the walked one, so what is compared is the third derivative
alone:

* **electrostriction's** ``d(eps)/d(strain)`` on norm-conserving silicon (a
  closed grid, 8 k-points in chunks of 3) and ultrasoft silicon (the occupied
  block ``ort`` and ``adddvepsi_us``'s tail in ``db``);
* the end-to-end :func:`~defuqumat.response.electrostriction.electrostriction`
  on a host store against the whole route on the device, where the two
  re-diagonalisations are different programs and agree only to their
  threshold;
* the end-to-end **Raman tensors** the same way, on norm-conserving,
  ultrasoft and PAW silicon: the walked displacement response (the Gamma
  phonon's stages without the assembly), ``ort`` rebuilt from the overlap
  derivatives and added after the projection, and the third derivative along
  the positions;
* the end-to-end **vibrational spectrum**, whose dynamical matrix is assembled
  from the walked displacement response the Raman tensors hand back, rather
  than solved again or put on the device whole.
"""

import dataclasses
import warnings
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from defuqumat import Calculator
from defuqumat.response.chunked_third import walked_susceptibility_derivative
from defuqumat.response.efield import dielectric_tensor
from defuqumat.response.electrostriction import (
    VOIGT, electrostriction, field_blocks, refined_states,
    susceptibility_strain_derivative,
)
from defuqumat.response.nonlinear import raman_tensors
from defuqumat.response.spectra import vibrational_spectrum
from defuqumat.response.strain import strain_response, strain_tangent

pytestmark = [pytest.mark.regression, pytest.mark.slow]

CASES = [("si-electrostriction", 3), ("si-us-nosym", 3)]

TOLERANCE = 1e-10


@pytest.fixture(autouse=True)
def _drop_compiled_code():
    """``jax.clear_caches()`` between tests, for ``CLAUDE.md``'s reason."""
    yield
    jax.clear_caches()


@lru_cache(maxsize=2)
def _converged(case: str, k_batch: int):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calculator = Calculator.from_file(
            f"tests/data/qe/{case}.in", pseudo_dir="tests/data/pseudo",
            k_batch=k_batch, conv_thr=1e-12, announce=False,
        )
        return calculator.calculation, calculator.get_scf()


#: The CG held at a fixed threshold, as it was before 2026-10-03, so that the two
#: routes differ only by the order of their sums: at the scheduled default they
#: still stop at the same pass but a band's CG can stop a step apart near the looser
#: threshold, which on D22 read 1.5e-6 relative on the electrostriction and the Raman tensors and 3.5e-6 on a
#: vibrational spectrum's activities.
ROUTE = {"threshold": 1.0e-12}


def _strain_derivatives(case, k_batch):
    calculation, result = _converged(case, k_batch)
    eigenvalues, psi = refined_states(calculation, result)
    density = jnp.asarray(result.density)
    strain = strain_response(calculation, psi, eigenvalues, density, result.becsum,
                             **ROUTE)

    whole_field = dielectric_tensor(calculation, psi, eigenvalues, density,
                                    result.becsum, born_charges=False,
                                    keep_internals=True, **ROUTE)
    _, solver, _, b, u, stored = field_blocks(whole_field)
    whole = susceptibility_strain_derivative(calculation, solver, density, b, u,
                                             strain, stored=stored)

    walked_field = dielectric_tensor(calculation, np.asarray(psi), eigenvalues,
                                     density, result.becsum, born_charges=False,
                                     **ROUTE,
                                     keep_internals=True, streamed_internals=True)
    tangents = [(strain_tangent(k, l), strain.dpsi[k, l],
                 None if strain.ort is None else strain.ort[k, l],
                 strain.drho[k, l]) for (k, l) in VOIGT]
    columns = walked_susceptibility_derivative(
        calculation, walked_field.internals["field"], density, "strain",
        jnp.zeros((3, 3)), tangents)
    walked = np.zeros((3, 3, 3, 3))
    for (k, l), column in zip(VOIGT, columns):
        walked[:, :, k, l] = walked[:, :, l, k] = column
    return whole, walked


@pytest.mark.parametrize("case, k_batch", CASES)
def test_the_walked_strain_derivative_is_the_whole_k_one(case, k_batch):
    whole, walked = _strain_derivatives(case, k_batch)
    scale = float(np.abs(whole).max())
    assert scale > 1.0, "a tensor of zeros agreeing with another"
    assert float(np.abs(walked - whole).max()) < TOLERANCE * scale


def test_the_walked_electrostriction_is_the_whole_route():
    """End to end: the route is chosen by the store, and the two
    re-diagonalisations agree only to their threshold."""
    calculation, result = _converged(*CASES[0])
    whole = electrostriction(calculation, result, **ROUTE)
    hosted = dataclasses.replace(result, wavefunctions=np.asarray(result.wavefunctions))
    walked = electrostriction(calculation, hosted, **ROUTE)
    scale = float(np.abs(whole.depsilon_dstrain).max())
    assert float(np.abs(walked.depsilon_dstrain - whole.depsilon_dstrain).max()) < 1e-7 * scale
    np.testing.assert_allclose(walked.elastic.voigt, whole.elastic.voigt, rtol=0,
                               atol=1e-6)


@pytest.mark.parametrize("case, k_batch",
                         [("si-electrostriction", 3), ("si-us-nosym", 3),
                          ("si-paw-nosym", 3)])
def test_the_walked_raman_tensors_are_the_whole_route(case, k_batch):
    calculation, result = _converged(case, k_batch)
    whole = raman_tensors(calculation, result, **ROUTE)
    hosted = dataclasses.replace(result, wavefunctions=np.asarray(result.wavefunctions))
    walked = raman_tensors(calculation, hosted, **ROUTE)
    scale = float(np.abs(whole.raman).max())
    assert scale > 1e-2, "a tensor of zeros agreeing with another"
    assert float(np.abs(walked.raman - whole.raman).max()) < 1e-7 * scale
    assert walked.converged and whole.converged


def _multiplet_sums(frequencies, values, tolerance=1e-3):
    """``values`` summed over each degenerate group of frequencies (rule D4)."""
    order = np.argsort(frequencies)
    groups, sums = [], []
    for index in order:
        if groups and abs(frequencies[index] - groups[-1]) < tolerance:
            sums[-1] += values[index]
        else:
            groups.append(frequencies[index])
            sums.append(values[index])
    return np.array(groups), np.array(sums)


@pytest.mark.parametrize("case, k_batch", [("si-us-nosym", 3)])
def test_the_walked_vibrational_spectrum_is_the_whole_route(case, k_batch):
    calculation, result = _converged(case, k_batch)
    whole = vibrational_spectrum(calculation, result, **ROUTE)
    hosted = dataclasses.replace(result, wavefunctions=np.asarray(result.wavefunctions))
    walked = vibrational_spectrum(calculation, hosted, **ROUTE)
    np.testing.assert_allclose(np.sort(walked.frequencies),
                               np.sort(whole.frequencies), rtol=0, atol=1e-6)
    _, whole_sums = _multiplet_sums(whole.frequencies, whole.raman_activity)
    _, walked_sums = _multiplet_sums(walked.frequencies, walked.raman_activity)
    scale = float(np.abs(whole_sums).max())
    assert scale > 0.0
    assert float(np.abs(walked_sums - whole_sums).max()) < 1e-7 * scale


# -- a spinor without a magnetization (PLAN.md P229) ---------------------------
#
# ``plans/spinor-raman-walk.md``: the walked displacement response carries a
# spinor (``qq_so`` in ``S'``, the spinor frozen energy of the pull-back), so the
# Raman tensors of a nonmagnetic spinor walk in memory mode. **The two arms are
# two calculations on one ground state**: the whole arm in ``memory_mode =
# 'speed'`` on a device store, the walked arm in memory mode at ``k_batch`` on a
# host store. They cannot be two stores of one memory-mode calculation, since
# memory mode at a chunk smaller than the mesh walks a device store too
# (``forces.chunked.walks_chunks``), and each arm asserts which route it took,
# since on a CPU the fallback to the whole-k route is silent.
#
# The stops are ``tr2 = 1e-24`` and a CG threshold of 1e-12: at 1e-14 and 1e-10
# a band's CG stops a step apart on the two routes, 9.1e-9 on the Raman tensors
# of AlAs at 25 Ry with 27 k-points. Measured on D22 with
# ``notes/spinor-raman-walk/probe.py --real`` on the branch (``PLAN.md`` P229 has
# every row): 1e-15 to 1.5e-13 relative on the Raman tensors, the Born charges
# and the force constants, and 1e-11 to 1.5e-9 cm^-1 on the frequencies. The
# smallest wrong spin rule reads 5.3e-6 on the force constants, 2.1e-5 on the
# Raman tensors and 2.9e-2 cm^-1, on the fully relativistic ultrasoft AlAs pair,
# the one committed cell where ``qq_so`` has a spin off-diagonal block (the
# second read, finding 2): the scalar-relativistic cells read the layout of the
# ``2 npwx`` band and not the convention.

SPINOR_IDENTITY = {"tr2": 1.0e-24, "threshold": 1.0e-12}
SPINOR_TOLERANCE = 1e-10
FREQUENCY_TOLERANCE = 1e-6

#: ``id: (case, &system overrides, unshifted n n n mesh or None, keep the
#: file's symmetry)``. Se is taken at 12 Ry for its cost (380 s an arm against
#: 700 to 830 at the committed 20 Ry, where the walk read 1.6e-14), since a
#: route identity holds at any cutoff.
SPINOR_CELLS = {
    "alas-nc": ("alas-raman", {"noncolin": True}, 2, False),
    "alas-nc-wedge": ("alas-raman-wedge", {"noncolin": True}, None, True),
    "si-us": ("si-us-nosym", {"noncolin": True}, None, False),
    "si-paw": ("si-paw-nosym", {"noncolin": True}, None, False),
    "se-soc-12ry": ("se-trigonal-soc", {"ecutwfc": 12.0, "ecutrho": 48.0}, None,
                    False),
    "alas-us-rel": ("alas-epsilon-us-soc", {"ecutwfc": 20.0, "ecutrho": 160.0}, 2,
                    False),
}


def _spinor_case(cell: str):
    """``(system, pseudos)`` of one cell of :data:`SPINOR_CELLS`, no SCF.

    Built by a fast test as well (``tests/unit/test_spinor_walk_routing.py``), so a
    typo in a cell id is caught without running the slow identity.
    """
    import re
    import tempfile
    from pathlib import Path

    from defuqumat.io.pwin import read_pw_input
    from defuqumat.pseudo import read_upf
    from defuqumat.system import build_system

    case, overrides, kmesh, wedge = SPINOR_CELLS[cell]
    root = Path(__file__).resolve().parents[1] / "data"
    text = (root / "qe" / f"{case}.in").read_text()
    if kmesh is not None:
        text = re.sub(r"(K_POINTS[^\n]*\n)[^\n]*\n",
                      rf"\g<1> {kmesh} {kmesh} {kmesh} 0 0 0\n", text)
    with tempfile.NamedTemporaryFile("w", suffix=".in", delete=False) as handle:
        handle.write(text)
    parsed = read_pw_input(handle.name)
    namelist = parsed.namelists["system"]
    if not wedge:
        namelist.update({"nosym": True, "noinv": True})
    namelist.update(overrides)
    system = build_system(parsed)
    pseudos = tuple(read_upf(root / "pseudo" / s.pseudo_file)
                    for s in system.structure.species)
    return system, pseudos


@lru_cache(maxsize=2)
def _spinor_ground(cell: str):
    """``(system, pseudos, result)``: one converged spinor state for both arms."""
    from defuqumat.scf import Calculation, run_scf

    system, pseudos = _spinor_case(cell)
    calculation = Calculation(system, pseudos, memory_mode="speed")
    assert calculation.noncolin and calculation.nspin_mag == 1
    result = run_scf(system, pseudos, calculation=calculation, conv_thr=1e-12,
                     max_iterations=300)
    assert result.converged
    return system, pseudos, result


def _spinor_arms(cell: str, k_batch: int):
    """The whole calculation on a device store, the walked one on a host store."""
    from defuqumat.scf import Calculation

    system, pseudos, result = _spinor_ground(cell)
    whole = Calculation(system, pseudos, memory_mode="speed")
    walked = Calculation(system, pseudos, memory_mode="memory", k_batch=k_batch)
    assert system.kpoints.nk > 1
    hosted = dataclasses.replace(result,
                                 wavefunctions=np.asarray(result.wavefunctions))
    return (whole, result), (walked, hosted)


def _relative(ours, reference):
    ours, reference = np.asarray(ours), np.asarray(reference)
    scale = float(np.abs(reference).max())
    assert scale > 1e-3, "a tensor of zeros agreeing with another"
    return float(np.abs(ours - reference).max()) / scale


def _counted_assembly(monkeypatch):
    """Count the walked assembly, so a response solved again whole-k cannot pass."""
    from defuqumat.response import chunked_phonon

    calls = []
    original = chunked_phonon.StreamedDisplacements.force_constants

    def counted(self, *args, **keywords):
        calls.append(1)
        return original(self, *args, **keywords)

    monkeypatch.setattr(chunked_phonon.StreamedDisplacements, "force_constants",
                        counted)
    return calls


@pytest.mark.parametrize("cell, k_batch", [
    ("alas-nc", 1), ("alas-nc", 3), ("alas-nc-wedge", 3), ("si-us", 3),
    ("si-paw", 3), ("se-soc-12ry", 1), ("alas-us-rel", 1), ("alas-us-rel", 3),
])
def test_the_walked_raman_tensors_of_a_spinor_are_the_whole_route(cell, k_batch,
                                                                  monkeypatch):
    """The Raman tensors, their Born charges and the matrix from the kept response.

    ``k_batch = 3`` on the 8-point meshes is chunks of 3, 3 and 2 plus a padded
    row; the ultrasoft relativistic pair at 3 is the second read's row 13. The
    matrix is assembled from the walked response by
    :meth:`~defuqumat.response.chunked_phonon.StreamedDisplacements.force_constants`,
    counted.
    """
    from defuqumat.response.phonon import dynamical_matrix

    calls = _counted_assembly(monkeypatch)
    (whole_calc, whole_result), (walk_calc, walk_result) = _spinor_arms(cell, k_batch)
    whole = raman_tensors(whole_calc, whole_result, born_charges=True,
                          keep_internals=True, **SPINOR_IDENTITY)
    walked = raman_tensors(walk_calc, walk_result, born_charges=True,
                           keep_internals=True, **SPINOR_IDENTITY)
    assert whole.displacement.walked is None
    assert walked.displacement.walked is not None
    assert whole.converged and walked.converged
    assert _relative(walked.raman, whole.raman) < SPINOR_TOLERANCE
    assert _relative(walked.field.born_charges,
                     whole.field.born_charges) < SPINOR_TOLERANCE

    eigenvalues, psi = refined_states(whole_calc, whole_result)
    matrix_whole = dynamical_matrix(
        whole_calc, psi, eigenvalues, jnp.asarray(whole_result.density),
        whole_result.becsum, response=whole.displacement, **SPINOR_IDENTITY)
    assert not calls
    matrix_walked = dynamical_matrix(
        walk_calc, None, walk_result.eigenvalues, jnp.asarray(walk_result.density),
        response=walked.displacement, **SPINOR_IDENTITY)
    assert len(calls) == 1
    assert _relative(matrix_walked.matrix, matrix_whole.matrix) < SPINOR_TOLERANCE
    np.testing.assert_allclose(np.sort(matrix_walked.frequencies),
                               np.sort(matrix_whole.frequencies), rtol=0,
                               atol=FREQUENCY_TOLERANCE)


@pytest.mark.parametrize("cell, k_batch", [("si-us", 3), ("alas-us-rel", 1)])
def test_the_walked_vibrational_spectrum_of_a_spinor_is_the_whole_route(
        cell, k_batch, monkeypatch):
    """End to end: ``vibrational_spectrum`` picks the route from the store."""
    calls = _counted_assembly(monkeypatch)
    (whole_calc, whole_result), (walk_calc, walk_result) = _spinor_arms(cell, k_batch)
    whole = vibrational_spectrum(whole_calc, whole_result, **SPINOR_IDENTITY)
    assert not calls
    walked = vibrational_spectrum(walk_calc, walk_result, **SPINOR_IDENTITY)
    assert len(calls) == 1
    np.testing.assert_allclose(np.sort(walked.frequencies),
                               np.sort(whole.frequencies), rtol=0,
                               atol=FREQUENCY_TOLERANCE)
    _, whole_sums = _multiplet_sums(whole.frequencies, whole.raman_activity)
    _, walked_sums = _multiplet_sums(walked.frequencies, walked.raman_activity)
    assert float(np.abs(whole_sums).max()) > 0.0
    assert _relative(walked_sums, whole_sums) < SPINOR_TOLERANCE
