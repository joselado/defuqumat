"""The dynamical matrix walked a k-chunk at a time against the whole-k route.

``notes/GPU-MEMORY-NEXT.md`` item 2 (:mod:`defuqumat.response.chunked_phonon`). A
streamed SCF store -- a numpy array in host memory -- is handed to
:func:`~defuqumat.response.phonon.dynamical_matrix` without being put on the
device, and the bare perturbations, the overlap's derivatives, the solves, the
multipliers and the assembly then walk the k axis. The claim is that this is the
whole-k route's matrix to round-off, and the check is the same converged state
through both routes, on cells chosen so that each regime the whole route accepts
is reached by one of them:

* **norm-conserving silicon on its wedge** (10 k-points in chunks of 4, the last
  padded with repeats at zero weight): the symmetrisation of the response and of
  the assembled matrix act on whole sums, after the walks;
* **two-atom aluminium, a metal**: the Fermi level's shift with ``ldos`` walked
  once, ``ef_shift_wfc`` on the host store, and P28's split between the frozen
  Hessian at ``wg`` and the state response at ``wk`` -- which needs the padded
  rows' ``wk`` to be zero as well;
* **ultrasoft AlAs on its closed grid**, the arsenic atom's three
  displacements: the polar cell, where a chunk's projector occupations couple to
  the whole-cell energy, and where the multipliers' tangent is the term the
  padding broke -- read back by global row index, the padded repeat got its
  original's ``dLambda``, and since the constraint is weighted by the multipliers
  rather than by the occupations that was 1.3e-2 on force constants of 0.22;
* **PAW silicon on its wedge**: ``dbecsum``, the one-centre loop, and the
  becsum correction the assembly carries apart from the density's;
* **half-sphere storage**, whole and with one atom displaced: the ``G = 0``
  halving in every separable term, and the rows of a subset rather than of the
  cell.

The phonon at ``q`` (:class:`~defuqumat.response.chunked_phonon.
StreamedDisplacementsAtQ`) is checked at the end of the file on a small
norm-conserving cell, three ways, because its ``k + q`` states are a second
eigensolve that the two routes run as different programs at a chunk larger
than one k-point.
"""

import logging
import warnings
from functools import lru_cache

import jax
import numpy as np
import pytest

from defuqumat import Calculator
from defuqumat.response.phonon import dynamical_matrix

pytestmark = [pytest.mark.regression, pytest.mark.slow]

#: ``(case, k_batch, atoms)``.
CASES = [
    ("si-epsilon", 4, None),                            # 10 k: 4, 4, 2 + 2 pad
    ("al2-metal", 3, None),                             # 32 k: ... 2 + 1 pad
    ("alas-epsilon-us-unshifted-nosym", 3, (1,)),       # 8 k: 3, 3, 2 + 1 pad
    ("si-epsilon-paw", 3, None),                        # 10 k: 3, 3, 3, 1 + 2 pad
    ("gamma", 1, None),
    ("gamma", 1, (0,)),
    ("si-epsilon-paw-unshifted-nosym", 3, None),        # 8 k: 3, 3, 2 + 1 pad
]

#: Measured, the matrix: 5.1e-15 on silicon's force constants of 0.28, 4.3e-15
#: on aluminium's 0.048, 5.2e-14 on AlAs's 0.22, 3.7e-14 on PAW silicon's 0.36
#: without symmetry, and 2.2e-16 on the half sphere; the induced densities 1e-14
#: or below. On the cells without symmetry the grids are in host memory, and
#: the history then agrees to round-off rather than to the bit (a numpy sum).
TOLERANCE = 1e-11

#: Two-atom silicon at Gamma, stored on the half sphere (``K_POINTS gamma``).
GAMMA = """&control
  calculation = 'scf'
/
&system
  ibrav = 2, celldm(1) = 10.20, nat = 2, ntyp = 1, ecutwfc = 12.0,
  nosym = .true.
/
&electrons
  conv_thr = 1.0d-12
/
ATOMIC_SPECIES
 Si 28.086 Si.pz-vbc.UPF
ATOMIC_POSITIONS alat
 Si 0.00 0.00 0.00
 Si 0.25 0.25 0.25
K_POINTS gamma
"""


@pytest.fixture(autouse=True)
def _drop_compiled_code():
    """``jax.clear_caches()`` between tests, for ``CLAUDE.md``'s reason."""
    yield
    jax.clear_caches()


@lru_cache(maxsize=2)
def _converged(case: str, k_batch: int):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if case == "gamma":
            calculator = Calculator.from_text(
                GAMMA, "tests/data/pseudo", k_batch=k_batch, announce=False)
            assert calculator.calculation.gamma_only
        else:
            calculator = Calculator.from_file(
                f"tests/data/qe/{case}.in", pseudo_dir="tests/data/pseudo",
                k_batch=k_batch, conv_thr=1e-12, announce=False,
            )
        return calculator.calculation, calculator.get_scf()


def _phonons(calculation, result, wavefunctions, atoms, on_row=None):
    return dynamical_matrix(
        calculation, wavefunctions, result.eigenvalues, result.density,
        result.becsum, atoms=atoms, on_row=on_row,
    )


@pytest.mark.parametrize("case, k_batch, atoms", CASES,
                         ids=[f"{c}-{a}" for c, _, a in CASES])
def test_the_streamed_phonon_is_the_whole_k_phonon(case, k_batch, atoms):
    calculation, result = _converged(case, k_batch)
    rows = {"whole": [], "streamed": []}
    whole = _phonons(calculation, result, result.wavefunctions, atoms,
                     lambda a, c, r: rows["whole"].append((a, c)))
    streamed = _phonons(calculation, result, np.asarray(result.wavefunctions),
                        atoms, lambda a, c, r: rows["streamed"].append((a, c)))

    np.testing.assert_allclose(streamed.matrix, whole.matrix, rtol=0,
                               atol=TOLERANCE)
    np.testing.assert_allclose(streamed.induced_density, whole.induced_density,
                               rtol=0, atol=TOLERANCE)
    assert len(streamed.history) == len(whole.history)
    assert streamed.converged and whole.converged
    assert streamed.average_iterations == whole.average_iterations
    # ``on_row`` still fires a row at a time, in the whole route's order.
    assert rows["streamed"] == rows["whole"]


def test_a_run_without_symmetry_keeps_its_grids_in_host_memory(monkeypatch):
    """The ``3 nat`` dense grids stay on the host where the run has no symmetry.

    The loop's ``dvscf``, response, induced potential, ``drhous`` and core term
    are ``P`` grids each, and with no symmetry the displacement average is the
    identity, so the chunked route keeps them in host memory and puts one mode
    at a time on the device. The comparison above says the answer is the same;
    this says the mode was the one taken, on the PAW cell, whose one-centre
    fields go through the host mixer beside ``dvscf``.
    """
    import defuqumat.response.phonon as phonon

    seen = {}
    original = phonon.screening_loop

    def spy(calculation, displacements, *args, **kwargs):
        seen["host"] = getattr(displacements, "host_fields", None)
        out = original(calculation, displacements, *args, **kwargs)
        seen["drho"] = type(out[1])
        seen["dvscf"] = type(out[5]["dvscf"])
        return out

    monkeypatch.setattr(phonon, "screening_loop", spy)
    calculation, result = _converged("si-epsilon-paw-unshifted-nosym", 3)
    _phonons(calculation, result, np.asarray(result.wavefunctions), None)
    assert seen == {"host": True, "drho": np.ndarray, "dvscf": np.ndarray}

    seen.clear()
    calculation, result = _converged("si-epsilon", 4)
    _phonons(calculation, result, np.asarray(result.wavefunctions), None)
    assert seen["host"] is False


def test_a_second_streamed_call_compiles_nothing():
    """The walks are compiled once per structure, not per chunk, mode or call.

    The ultrasoft cell, so that every pass is reached -- the overlap's
    derivatives, the multipliers and the three assembly walks -- and the unit
    tangent of each displacement is an argument rather than a constant, which
    a second call with the same three tangents would not catch but a fourth
    program per pass would show here as a compilation on the first atom of a
    later call. ``CLAUDE.md``'s check for the eager-closure trap.
    """
    calculation, result = _converged("alas-epsilon-us-unshifted-nosym", 3)
    store = np.asarray(result.wavefunctions)
    _phonons(calculation, result, store, (1,))

    compiles = []

    class Count(logging.Handler):
        def emit(self, record):
            if "ompiling" in record.getMessage():
                compiles.append(record.getMessage())

    handler = Count()
    logger = logging.getLogger("jax")
    logger.addHandler(handler)
    level = logger.level
    logger.setLevel(logging.WARNING)
    try:
        with jax.log_compiles(True):
            _phonons(calculation, result, store, (0,))
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    assert compiles == []


# ---------------------------------------------------------------------------
# A partial matrix from the response the Raman tensors keep (I54).
# ---------------------------------------------------------------------------

#: The CG at a fixed threshold on every call, so that the kept response and the
#: fresh solve run the same passes.
KEPT = {"threshold": 1.0e-12}


@pytest.mark.parametrize("case", ["si-epsilon-unshifted-nosym",
                                  "alas-epsilon-us-unshifted-nosym"])
def test_a_partial_matrix_from_a_kept_response_is_its_rows(case):
    """``atoms=`` with a response solved for every atom, on both routes.

    The response is the Raman tensors' (``keep_internals``), walked from a host
    store and whole from the device store. Assembled with ``atoms=(1,)``, the
    walked matrix is the block of the same response's whole matrix **bit for
    bit**, since each row reads only its own atom's response; and both routes
    give the block of a fresh whole-cell solve at the same states (measured on
    D22: 0 bit for bit, 1.2e-14 and 4.2e-14 between the routes). Read row by
    row, as the whole-k route did before, the silicon block was 2.57 off, and on
    AlAs ``atoms=(1,)`` raised ``IndexError`` while ``atoms=(1, 0)`` was 0.95 off
    (``/l/ladovj1/review/incompat/I54-ver/h-rev.log``).

    The block is the reference rather than a fresh *subset* solve because the
    two are not the same number on an ultrasoft dataset, independently of this
    assembly: on AlAs the fresh subset solve is 3.7e-8 from the fresh whole
    block (10 passes each, different histories), where on norm-conserving
    silicon it is 1e-14.
    """
    import dataclasses

    from defuqumat.response.electrostriction import refined_states
    from defuqumat.response.nonlinear import raman_tensors

    calculation, result = _converged(case, 3)
    assert not calculation.use_symmetry
    atoms, a = (1,), np.asarray([1])
    density = jax.numpy.asarray(result.density)
    hosted = dataclasses.replace(
        result, wavefunctions=np.asarray(result.wavefunctions))

    walked = raman_tensors(calculation, hosted, keep_internals=True,
                           **KEPT).displacement
    assert walked.walked is not None
    whole = dynamical_matrix(calculation, None, result.eigenvalues, density,
                             response=walked, **KEPT)
    rows = []
    partial = dynamical_matrix(calculation, None, result.eigenvalues, density,
                               response=walked, atoms=atoms, **KEPT,
                               on_row=lambda at, c, r: rows.append((at, c)))
    assert np.array_equal(partial.matrix, whole.matrix[a][:, :, a, :])
    assert np.abs(partial.matrix).max() > 0.1, "a block of zeros agreeing"
    assert rows == [(1, 0), (1, 1), (1, 2)]

    kept = raman_tensors(calculation, result, keep_internals=True,
                         **KEPT).displacement
    assert kept.walked is None
    eigenvalues, psi = refined_states(calculation, result)
    from_kept = dynamical_matrix(calculation, psi, eigenvalues, density,
                                 result.becsum, response=kept, atoms=atoms,
                                 **KEPT)
    fresh = dynamical_matrix(calculation, psi, eigenvalues, density,
                             result.becsum, **KEPT).matrix[a][:, :, a, :]
    np.testing.assert_allclose(from_kept.matrix, fresh, rtol=0, atol=TOLERANCE)
    np.testing.assert_allclose(partial.matrix, fresh, rtol=0, atol=TOLERANCE)


# ---------------------------------------------------------------------------
# A spinor without a magnetization (PLAN.md P229).
# ---------------------------------------------------------------------------
#
# The matrix solved by ``dynamical_matrix`` itself, ``get_phonons``' route, which
# walks for a spinor in memory mode since the user's decision of 2026-12-01
# ("walk it", ``plans/spinor-raman-walk.md``). **The two arms are two
# calculations on one ground state**: whole in ``memory_mode='speed'``, walked
# in memory mode at ``k_batch``. Two stores of one memory-mode calculation would
# both walk, since memory mode at a chunk smaller than the mesh walks a device
# store too (``forces.chunked.walks_chunks``), so the walked assembly is
# counted. Stops ``tr2 = 1e-24`` and 1e-12, at which the planning and the code
# read 1.6e-15 to 6.4e-14 relative on the force constants and 1.9e-11 to
# 1.5e-10 cm^-1 (``PLAN.md`` P229).

SPINOR_IDENTITY = {"tr2": 1.0e-24, "threshold": 1.0e-12}
SPINOR_TOLERANCE = 1e-10
FREQUENCY_TOLERANCE = 1e-6

#: ``id: (case, &system overrides, unshifted n n n mesh or None, keep the
#: file's symmetry)``. The fully relativistic ultrasoft pair is the one cell
#: where a wrong spin rule reads differently (the second read, finding 2).
SPINOR_CELLS = {
    "alas-nc": ("alas-raman", {"noncolin": True}, 2, False),
    "si-us": ("si-us-nosym", {"noncolin": True}, None, False),
    "si-paw-wedge": ("si-epsilon-paw", {"noncolin": True}, None, True),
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


def _counted_assembly(monkeypatch):
    from defuqumat.response import chunked_phonon

    calls = []
    original = chunked_phonon.StreamedDisplacements.force_constants

    def counted(self, *args, **keywords):
        calls.append(1)
        return original(self, *args, **keywords)

    monkeypatch.setattr(chunked_phonon.StreamedDisplacements, "force_constants",
                        counted)
    return calls


def _spinor_matrices(cell, k_batch, monkeypatch, store="host", atoms=None):
    """The whole-k and the walked matrix of ``cell``, on one ground state."""
    from defuqumat.scf import Calculation

    calls = _counted_assembly(monkeypatch)
    system, pseudos, result = _spinor_ground(cell)
    assert system.kpoints.nk > 1
    whole_calc = Calculation(system, pseudos, memory_mode="speed")
    walk_calc = Calculation(system, pseudos, memory_mode="memory", k_batch=k_batch)
    density = jax.numpy.asarray(result.density)
    whole = dynamical_matrix(whole_calc, result.wavefunctions, result.eigenvalues,
                             density, result.becsum, atoms=atoms, **SPINOR_IDENTITY)
    assert not calls
    states = (np.asarray(result.wavefunctions) if store == "host"
              else jax.numpy.asarray(result.wavefunctions))
    walked = dynamical_matrix(walk_calc, states, result.eigenvalues, density,
                              result.becsum, atoms=atoms, **SPINOR_IDENTITY)
    assert len(calls) == 1, "the walked arm took the whole-k route"
    return whole, walked


def _assert_same_matrix(walked, whole):
    scale = float(np.abs(whole.matrix).max())
    assert scale > 1e-2, "a matrix of zeros agreeing with another"
    assert float(np.abs(walked.matrix - whole.matrix).max()) < SPINOR_TOLERANCE * scale
    np.testing.assert_allclose(np.sort(walked.frequencies), np.sort(whole.frequencies),
                               rtol=0, atol=FREQUENCY_TOLERANCE)
    assert walked.converged and whole.converged


@pytest.mark.parametrize("cell, k_batch", [
    ("alas-nc", 1), ("alas-nc", 3), ("si-us", 3), ("si-paw-wedge", 3),
    ("alas-us-rel", 1), ("alas-us-rel", 3),
])
def test_the_walked_phonon_of_a_spinor_is_the_whole_k_phonon(cell, k_batch,
                                                             monkeypatch):
    """``si-paw-wedge`` is 10 points of a shifted grid, in chunks of 3, 3, 3 and 1
    plus two padded rows; the 8-point meshes at 3 are 3, 3, 2 plus one."""
    whole, walked = _spinor_matrices(cell, k_batch, monkeypatch)
    _assert_same_matrix(walked, whole)


def test_the_walked_phonon_of_a_spinor_from_a_device_store(monkeypatch):
    """``run_scf`` returns a device store on a CPU, and ``get_phonons`` walks it.

    The second read's finding 1: every arm of the planning handed the walk a
    host store, and the Raman tensors re-diagonalise into one, but the matrix
    solved by ``dynamical_matrix`` itself walks the store it is given.
    """
    whole, walked = _spinor_matrices("alas-us-rel", 1, monkeypatch, store="device")
    _assert_same_matrix(walked, whole)


def test_the_walked_phonon_of_a_subset_of_a_spinor_s_atoms(monkeypatch):
    """``atoms=(0,)`` on a ``nosym`` spinor, solved for the subset, both routes.

    I54's row map was measured on collinear cells; nothing in it is spin
    dependent, and this is the spinor's row (the second read, finding 1).
    """
    whole, walked = _spinor_matrices("alas-us-rel", 1, monkeypatch, atoms=(0,))
    assert walked.matrix.shape == (1, 3, 1, 3)
    _assert_same_matrix(walked, whole)


def test_a_subset_from_a_spinor_s_kept_walked_response(monkeypatch):
    """``atoms=(0,)`` assembled from the Raman tensors' walked response of a spinor."""
    import dataclasses

    from defuqumat.response.electrostriction import refined_states
    from defuqumat.response.nonlinear import raman_tensors
    from defuqumat.scf import Calculation

    calls = _counted_assembly(monkeypatch)
    system, pseudos, result = _spinor_ground("alas-us-rel")
    whole_calc = Calculation(system, pseudos, memory_mode="speed")
    walk_calc = Calculation(system, pseudos, memory_mode="memory", k_batch=1)
    density = jax.numpy.asarray(result.density)
    hosted = dataclasses.replace(result,
                                 wavefunctions=np.asarray(result.wavefunctions))
    kept = raman_tensors(whole_calc, result, keep_internals=True,
                         **SPINOR_IDENTITY).displacement
    assert kept.walked is None
    eigenvalues, psi = refined_states(whole_calc, result)
    whole = dynamical_matrix(whole_calc, psi, eigenvalues, density, result.becsum,
                             response=kept, atoms=(0,), **SPINOR_IDENTITY)
    response = raman_tensors(walk_calc, hosted, keep_internals=True,
                             **SPINOR_IDENTITY).displacement
    assert response.walked is not None
    walked = dynamical_matrix(walk_calc, None, result.eigenvalues, density,
                              response=response, atoms=(0,), **SPINOR_IDENTITY)
    assert len(calls) == 1
    _assert_same_matrix(walked, whole)


# ---------------------------------------------------------------------------
# The phonon at q.
# ---------------------------------------------------------------------------

#: Two-atom silicon on the whole unshifted 2x2x2 grid, ``nosym``: 8 k-points,
#: and the regime the phonon at ``q`` admits (norm-conserving, no core charge).
SMALL = GAMMA.replace("K_POINTS gamma", "K_POINTS automatic\n 2 2 2 0 0 0")

#: ``q = (1/2, 0, 0)`` in crystal coordinates, where ``D(q)`` is complex.
Q = (0.5, 0.0, 0.0)

#: End to end at a chunk of 3, where the two routes diagonalise ``k + q``
#: with different compiled programs and so hold states that agree only up to a
#: rotation inside each degenerate multiplet: measured 1.3e-10 on force
#: constants of 0.27. At one k-point a chunk the two diagonalisations are
#: bit-identical and the routes agree to 2.1e-14.
END_TO_END = 1e-8


@lru_cache(maxsize=2)
def _converged_small(k_batch: int):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calculator = Calculator.from_text(
            SMALL, "tests/data/pseudo", k_batch=k_batch, announce=False)
        return calculator.calculation, calculator.get_scf()


def _at_q(calculation, result, wavefunctions, q=Q):
    from defuqumat.response.phononq import dynamical_matrix_at_q

    return dynamical_matrix_at_q(
        calculation, wavefunctions, result.eigenvalues, result.density,
        result.becsum, q=q,
    )


def test_the_streamed_phonon_at_q_is_the_whole_k_phonon():
    """End to end at one k-point a chunk, where everything is the same program.

    The ``k + q`` states included: the streamed route writes them into a host
    store a chunk at a time (``stream_states``) where the whole route
    diagonalises the whole list, and at one k-point a chunk the two are
    bit-identical.
    """
    calculation, result = _converged_small(1)
    whole = _at_q(calculation, result, result.wavefunctions)
    streamed = _at_q(calculation, result, np.asarray(result.wavefunctions))
    np.testing.assert_allclose(streamed.matrix, whole.matrix, rtol=0,
                               atol=TOLERANCE)
    np.testing.assert_allclose(streamed.induced_density, whole.induced_density,
                               rtol=0, atol=TOLERANCE)
    assert len(streamed.history) == len(whole.history)
    assert streamed.average_iterations == whole.average_iterations


def test_the_streamed_phonon_at_q_walks_a_padded_chunk(monkeypatch):
    """Eight k-points in chunks of 3, both routes handed one ``k + q`` store.

    The padded row of the last chunk is a repeat of a real k-point on *both*
    spheres, at zero weight: measured 1.9e-14 on the matrix. **The CG counts are
    not asserted equal here**: the last chunk is a width-3 program where the
    whole route runs a width-2 tail, which moved one band's convergence by one
    step in 78 solves.
    """
    import defuqumat.response.phononq as phononq

    calculation, result = _converged_small(3)
    original = phononq.states_at_k_plus_q
    held = {}

    def one_store(calculation, v_scf, q_cart, nbnd, ethr=1e-13, stream=False):
        if "states" not in held:
            held["states"] = original(calculation, v_scf, q_cart, nbnd, ethr)
        kq, hamiltonians, eigenvalues, psi = held["states"]
        return kq, hamiltonians, eigenvalues, np.asarray(psi) if stream else psi

    monkeypatch.setattr(phononq, "states_at_k_plus_q", one_store)
    whole = _at_q(calculation, result, result.wavefunctions)
    streamed = _at_q(calculation, result, np.asarray(result.wavefunctions))
    np.testing.assert_allclose(streamed.matrix, whole.matrix, rtol=0,
                               atol=TOLERANCE)
    np.testing.assert_allclose(streamed.induced_density, whole.induced_density,
                               rtol=0, atol=TOLERANCE)
    assert len(streamed.history) == len(whole.history)


def test_the_streamed_phonon_at_q_with_its_own_k_plus_q_states():
    """The same chunks end to end, each route with the states it computes."""
    calculation, result = _converged_small(3)
    whole = _at_q(calculation, result, result.wavefunctions)
    streamed = _at_q(calculation, result, np.asarray(result.wavefunctions))
    np.testing.assert_allclose(streamed.matrix, whole.matrix, rtol=0,
                               atol=END_TO_END)


def test_a_second_streamed_phonon_at_q_compiles_nothing():
    """At the same ``q``, a second call compiles nothing.

    At a *new* ``q`` the ``k + q`` diagonalisation compiles again, which it must
    (its subspace is bounded by the new sphere's plane-wave counts), and nothing
    else does: the passes take ``q`` as an argument and the ``k + q`` sphere as
    row leaves on the calculation's own fields, and the solve pass is handed
    the ``k + q`` Hamiltonians without those static counts.
    """
    calculation, result = _converged_small(3)
    store = np.asarray(result.wavefunctions)
    _at_q(calculation, result, store)

    compiles = []

    class Count(logging.Handler):
        def emit(self, record):
            if "ompiling" in record.getMessage():
                compiles.append(record.getMessage())

    handler = Count()
    logger = logging.getLogger("jax")
    logger.addHandler(handler)
    level = logger.level
    logger.setLevel(logging.WARNING)
    try:
        with jax.log_compiles(True):
            _at_q(calculation, result, store)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    assert compiles == []
