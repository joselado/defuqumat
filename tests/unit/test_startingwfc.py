"""``startingwfc``: ``pw.x``'s ``atomic+random`` factor on the first SCF's start.

``wfcinit.f90:324-356`` multiplies each coefficient of the atomic orbitals by
``1 + 0.05 rr1 exp(2 pi i rr2)`` when they number at least ``nbnd`` (there is
then no random top-up). Without it the start keeps the crystal's symmetry
sectors, and a state of a sector the atomic span does not reach never enters
the occupied manifold: bismuthene at 12/96 Ry locks 47.3 mRy above its ground
state (``notes/incompat/startingwfc.md``, the slow test at the end).

The fast tests here are on the eight-k-point silicon of ``test_streaming.py``
(eight atomic orbitals, four occupied bands): where the factor applies, that
it has no k axis, and the refusals.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from defuqumat.batching import k_chunks
from defuqumat.calculator import SCF_ONLY_OPTIONS, SHARED_OPTIONS, Calculator
from defuqumat.scf.driver import (
    ATOMIC_RANDOM_NOISE, STARTINGWFC, atomic_random_factor, run_scf,
)
from defuqumat.workflows.relax import CARRIED_NOISE

pytestmark = pytest.mark.unit

PSEUDO = "tests/data/pseudo"

#: Two-atom, eight-k-point silicon with ``nosym``: eight atomic orbitals
#: (3s and 3p on each atom) and four occupied bands.
SILICON_8K = """
 &control
    calculation = 'scf'
 /
 &system
    ibrav = 2, celldm(1) = 10.2, nat = 2, ntyp = 1,
    ecutwfc = 12.0, nosym = .true.
 /
 &electrons
    conv_thr = 1.0d-12
 /
ATOMIC_SPECIES
 Si 28.086 Si.pz-vbc.UPF
ATOMIC_POSITIONS crystal
 Si 0.00 0.00 0.00
 Si 0.25 0.25 0.25
K_POINTS (automatic)
 2 2 2 0 0 0
"""


@pytest.fixture(scope="module")
def silicon():
    """The calculation at ``k_batch = 1`` and its Hamiltonians at the atomic density."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calc = Calculator.from_text(SILICON_8K, PSEUDO, k_batch=1, announce=False)
        calculation = calc.calculation
        potential = calculation.potential(calculation.starting_density())
        hamiltonians = calculation.hamiltonian(potential.v_scf)
    return calc, calculation, hamiltonians


def test_the_constants():
    """``pw.x``'s amplitude, shared with a relaxation's carried states, and the names."""
    assert ATOMIC_RANDOM_NOISE == 0.05
    assert CARRIED_NOISE is ATOMIC_RANDOM_NOISE
    assert STARTINGWFC == ("atomic+random", "atomic")
    assert "startingwfc" in SHARED_OPTIONS
    assert "startingwfc" in SCF_ONLY_OPTIONS


def test_an_unknown_startingwfc_is_refused(silicon):
    """By name, before any work; ``pw.x``'s 'random' and 'file' are named as such."""
    calc, calculation, hamiltonians = silicon
    with pytest.raises(ValueError, match="unknown startingwfc 'atomik'"):
        run_scf(calc.system, calc.pseudos, startingwfc="atomik")
    with pytest.raises(NotImplementedError, match="startingwfc = 'random'"):
        run_scf(calc.system, calc.pseudos, startingwfc="random")
    with pytest.raises(NotImplementedError, match="startingwfc = 'file'"):
        calc.get_scf(startingwfc="file")
    with pytest.raises(ValueError, match="unknown startingwfc"):
        calculation.starting_wavefunctions(hamiltonians, 4, startingwfc="Atomic")


def test_the_factor_applies_exactly_without_a_top_up(silicon):
    """``nbnd <= natomwfc`` and no span: perturbed. A top-up or a span: untouched, bitwise."""
    _, calculation, hamiltonians = silicon

    def start(nbnd, startingwfc, span=None):
        return np.asarray(calculation.starting_wavefunctions(
            hamiltonians, nbnd, span=span, startingwfc=startingwfc))

    # Eight orbitals: at nbnd 4 and 8 there is no top-up and the factor applies.
    for nbnd in (4, 8):
        moved = np.abs(start(nbnd, "atomic+random") - start(nbnd, "atomic")).max()
        assert moved > 1e-3, nbnd
    # At nbnd 10 two random vectors top the span up, and pw.x does not randomize.
    np.testing.assert_array_equal(start(10, "atomic+random"), start(10, "atomic"))
    # A given span is the caller's set, never perturbed.
    span = start(8, "atomic")[0]
    np.testing.assert_array_equal(start(8, "atomic+random", span=span),
                                  start(8, "atomic", span=span))


def test_the_factor_is_drawn_at_the_own_width():
    """A padded basis multiplies its plane waves by the unpadded run's numbers."""
    dtype = np.complex128
    own = atomic_random_factor(3, 2, 5, 5, dtype).reshape(3, 2, 5)
    padded = atomic_random_factor(3, 2, 5, 9, dtype).reshape(3, 2, 9)
    np.testing.assert_array_equal(padded[..., :5], own)
    np.testing.assert_array_equal(padded[..., 5:], 1.0)
    size = np.abs(own - 1.0)
    assert size.max() <= ATOMIC_RANDOM_NOISE and size.min() >= 0.0


def test_a_chunked_start_is_the_whole_start_under_the_factor(silicon):
    """No k axis in the factor: a chunk's start is the whole set's at its rows.

    ``nbnd = 8``, the whole atomic set, so the factor applies and the start
    *is* the perturbed span rotated. The span is compared through the
    singular values of the overlap (rule D4, as ``test_streaming.py`` does
    for the top-up); the vectors themselves are compared too, since the
    factor splits silicon's multiplets inside the span.
    """
    _, calculation, hamiltonians = silicon
    nbnd = 8
    whole = np.asarray(calculation.starting_wavefunctions(hamiltonians, nbnd))
    atomic = np.asarray(calculation.starting_wavefunctions(
        hamiltonians, nbnd, startingwfc="atomic"))
    assert np.abs(whole - atomic).max() > 1e-3
    for rows, live in k_chunks(calculation.system.kpoints.nk, 3):
        chunk = np.asarray(calculation.starting_wavefunctions(
            hamiltonians, nbnd, rows=rows))
        for position, ik in enumerate(rows[:live]):
            overlap = chunk[0, position] @ whole[0, ik].conj().T
            np.testing.assert_allclose(np.linalg.svd(overlap, compute_uv=False),
                                       1.0, atol=1e-10)
            np.testing.assert_allclose(np.abs(np.diag(overlap)), 1.0, atol=1e-8)


@pytest.mark.slow
def test_bismuthene_reaches_its_ground_state_by_default(pytestconfig):
    """The lock of ``OPEN.md`` Part XXXIII item 1, and the guard seen to fire.

    Bismuthene of ``bismuthene-epsilon-us-soc.in`` with the scalar ultrasoft
    dataset, collinear and unpolarized, at 12/96 Ry, 4x4x1, fixed occupations
    and the default ``nbnd`` (15 bands, 18 atomic orbitals). From the plain
    atomic start it converges to -259.3604365474 Ry, 47.3 mRy above the
    ground state a random top-up reaches (-259.4077281706 Ry), and says
    nothing; ``atomic+random`` reaches the ground state.
    """
    root = pytestconfig.rootpath
    text = (root / "tests/data/qe/bismuthene-epsilon-us-soc.in").read_text()
    for old, new in (
        ("noncolin = .true., lspinorb = .true.,", ""),
        ("starting_magnetization = 0.0,", ""),
        ("Bi.rel-pbe-dn-rrkjus_psl.1.0.0.UPF", "Bi.pbe-dn-rrkjus_psl.1.0.0.UPF"),
        ("ecutwfc = 20.0, ecutrho = 160.0,", "ecutwfc = 12.0, ecutrho = 96.0,"),
    ):
        assert text.count(old) == 1
        text = text.replace(old, new)
    energies = {}
    for start in STARTINGWFC:
        calc = Calculator.from_text(
            text, pseudo_dir=root / PSEUDO, memory_mode="speed", conv_thr=1e-14,
            max_iterations=300, startingwfc=start, announce=False)
        scf = calc.get_scf()
        assert scf.converged
        energies[start] = scf.total_energy
    assert energies["atomic+random"] == pytest.approx(-259.4077281706, abs=1e-8)
    assert energies["atomic"] == pytest.approx(-259.3604365474, abs=1e-8)
