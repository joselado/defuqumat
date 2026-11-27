"""``startingwfc``: ``pw.x``'s ``atomic+random`` factor on the first SCF's start.

``wfcinit.f90:324-356`` multiplies each coefficient of the atomic orbitals by
``1 + 0.05 rr1 exp(2 pi i rr2)`` when they number at least ``nbnd`` (there is
then no random top-up). Without it the start keeps the crystal's symmetry
sectors, and a state of a sector the atomic span does not reach never enters
the occupied manifold: bismuthene at 12/96 Ry locks 47.3 mRy above its ground
state (``notes/incompat/startingwfc.md``, the slow test at the end).

The fast tests here are on the eight-k-point silicon of ``test_streaming.py``
(eight atomic orbitals, four occupied bands): where the factor applies, that
it has no k axis, and the refusals. Three spinor starts (the doubled scalar
orbitals, a spiral's two spheres, a fully-relativistic dataset's spin-angle
functions) are checked to go through the factor, since each builds its atomic
set its own way. The file builds more than three cells, so the compiled code
is dropped after each test (``.claude/rules/memory-design.md``).
"""
from __future__ import annotations

import warnings

import jax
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


@pytest.fixture(autouse=True)
def _drop_compiled_code():
    yield
    jax.clear_caches()


def _bismuthene(root, kmesh=None) -> str:
    """The lock cell: ``bismuthene-epsilon-us-soc.in`` scalar, collinear, 12/96 Ry.

    The rewrite of ``notes/incompat/I3-debug/harness.py`` (``input_text``,
    arm ``scalar``), with the k-mesh replaced when one is given.
    """
    text = (root / "tests/data/qe/bismuthene-epsilon-us-soc.in").read_text()
    edits = [
        ("noncolin = .true., lspinorb = .true.,", ""),
        ("starting_magnetization = 0.0,", ""),
        ("Bi.rel-pbe-dn-rrkjus_psl.1.0.0.UPF", "Bi.pbe-dn-rrkjus_psl.1.0.0.UPF"),
        ("ecutwfc = 20.0, ecutrho = 160.0,", "ecutwfc = 12.0, ecutrho = 96.0,"),
    ]
    if kmesh is not None:
        edits.append((" 4 4 1 0 0 0", kmesh))
    for old, new in edits:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    return text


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


def test_the_factor_adds_no_chunk_dependence_to_the_span(silicon, monkeypatch):
    """The span handed to the Rayleigh-Ritz, a chunk's rows against the whole set's.

    The rotation is replaced by the identity, so what is compared is the
    atomic orbitals times the factor, after the cast to the band precision.
    **It is not bitwise, and that is not the factor's doing**: the atomic
    orbitals a chunk builds already differ from the whole set's by 2.0e-16
    here (measured, ``notes/incompat/startingwfc/chunk_bits.py``), the batch
    shape being different. What the factor must not do is add to that, so the
    chunk-to-whole difference under ``'atomic+random'`` is held to the one under
    ``'atomic'``, scaled by the factor's largest modulus (1.05), plus one
    rounding of the product.
    """
    from defuqumat.scf import driver

    _, calculation, hamiltonians = silicon
    monkeypatch.setattr(
        driver, "_rotate_all",
        lambda hamiltonian, vectors, nbnd, k_batch, indices=None: (None, vectors[..., :nbnd, :]))
    nbnd = 8
    whole = {start: np.asarray(calculation.starting_wavefunctions(
        hamiltonians, nbnd, startingwfc=start)) for start in STARTINGWFC}
    assert np.abs(whole["atomic+random"] - whole["atomic"]).max() > 1e-3
    for rows, live in k_chunks(calculation.system.kpoints.nk, 3):
        picked = np.asarray(rows[:live])
        moved = {}
        for start in STARTINGWFC:
            chunk = np.asarray(calculation.starting_wavefunctions(
                hamiltonians, nbnd, rows=rows, startingwfc=start))
            moved[start] = np.abs(chunk[:, :live] - whole[start][:, picked]).max()
        assert moved["atomic"] < 1e-15
        assert moved["atomic+random"] <= 1.05 * moved["atomic"] + 2.3e-16


def test_the_factor_is_one_array_at_every_k(silicon, monkeypatch):
    """The span over the plain one is ``atomic_random_factor`` itself, at each k-point.

    The chunk tests above cannot see a draw keyed by the global k index, since
    such a draw is the same in a chunk and in the whole set. This pins the
    documented property, one draw with no k axis, so that a change to it is
    a decision rather than a drift. The rotation is replaced by the identity.
    """
    from defuqumat.scf import driver

    _, calculation, hamiltonians = silicon
    monkeypatch.setattr(
        driver, "_rotate_all",
        lambda hamiltonian, vectors, nbnd, k_batch, indices=None: (None, vectors[..., :nbnd, :]))
    span = {start: np.asarray(calculation.starting_wavefunctions(
        hamiltonians, 8, startingwfc=start))[0] for start in STARTINGWFC}
    own = int(np.asarray(calculation.basis.planewaves.mask).sum(-1).max())
    factor = np.asarray(atomic_random_factor(8, 1, own, calculation.basis.npwx,
                                             np.complex128))
    for ik in range(calculation.system.kpoints.nk):
        live = np.abs(span["atomic"][ik]) > 1e-8
        assert live.sum() > 100, ik
        ratio = span["atomic+random"][ik][live] / span["atomic"][ik][live]
        np.testing.assert_allclose(ratio, factor[live], rtol=0, atol=1e-12)


class _StartSeen(Exception):
    """Raised by the spies below once they have recorded what reached them."""


@pytest.mark.parametrize("store", ["stream", "whole"])
def test_run_scf_hands_startingwfc_to_the_start(store, monkeypatch):
    """The value reaches ``starting_wavefunctions`` from ``run_scf`` and from a calculator default.

    The other fast tests call ``starting_wavefunctions`` directly, so a
    ``run_scf`` call site or ``stream_start`` that dropped the keyword would
    turn ``'atomic'`` into the default unseen. The spy records the call and
    stops the run before any Davidson step. ``rows`` is recorded too, which is
    what tells the streamed start (one chunk at a time) from the whole one; on
    a CPU every memory mode keeps the store on the device, so the stream is
    asked for by name.
    """
    from defuqumat.scf import driver

    stream = dict(wfc_store="stream") if store == "stream" else {}
    options = dict(k_batch=1, **stream) if store == "stream" else dict(k_batch=None)
    seen = []

    def spy(self, hamiltonians, nbnd, span=None, rows=None, startingwfc="atomic+random"):
        seen.append((startingwfc, rows is None))
        raise _StartSeen

    monkeypatch.setattr(driver.Calculation, "starting_wavefunctions", spy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calc = Calculator.from_text(SILICON_8K, PSEUDO, announce=False, **options)
        for given in ({}, {"startingwfc": "atomic"}):
            with pytest.raises(_StartSeen):
                run_scf(calc.system, calc.pseudos, calculation=calc.calculation,
                        **stream, **given)
        default = Calculator.from_text(SILICON_8K, PSEUDO, announce=False,
                                       startingwfc="atomic", **options)
        with pytest.raises(_StartSeen):
            default.get_scf()
    whole = store == "whole"
    assert seen == [("atomic+random", whole), ("atomic", whole), ("atomic", whole)]


def test_the_relaxations_hand_startingwfc_to_their_scf(monkeypatch):
    """``run_relax`` and ``run_vc_relax`` pass it on, given by name or as a calculator default.

    A relaxation driver drops any option it neither names nor forwards
    (``SCF_LOOP_OPTIONS``), and a calculator default reaches the driver only
    through a named parameter. The spy keeps ``run_scf``'s signature, for the
    reason ``test_calculator._spy`` gives, and stops the run at the first SCF.
    """
    import inspect

    import defuqumat.workflows.relax as relax
    import defuqumat.workflows.vc_relax as vc_relax

    seen = []

    def spy(*args, **options):
        seen.append(options.get("startingwfc"))
        raise _StartSeen

    spy.__signature__ = inspect.signature(run_scf)
    monkeypatch.setattr(relax, "run_scf", spy)
    monkeypatch.setattr(vc_relax, "run_scf", spy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        default = Calculator.from_text(SILICON_8K, PSEUDO, announce=False,
                                       startingwfc="atomic")
        plain = Calculator.from_text(SILICON_8K, PSEUDO, announce=False)
        for variable_cell in (False, True):
            with pytest.raises(_StartSeen):
                default.get_relax(variable_cell=variable_cell)
            with pytest.raises(_StartSeen):
                plain.get_relax(variable_cell=variable_cell, startingwfc="atomic")
            with pytest.raises(_StartSeen):
                plain.get_relax(variable_cell=variable_cell)
    assert seen == ["atomic", "atomic", None] * 2


def test_the_spiral_relaxation_hands_startingwfc_to_its_scf(pytestconfig, monkeypatch):
    """``relax_spiral_q``, the third driver of ``SCF_LOOP_OPTIONS``, on the hydrogen chain.

    The same spy as for the two geometry relaxations, at the first SCF of
    ``get_spiral_relaxation``.
    """
    import inspect

    import defuqumat.workflows.spiral as spiral

    seen = []

    def spy(*args, **options):
        seen.append(options.get("startingwfc"))
        raise _StartSeen

    spy.__signature__ = inspect.signature(run_scf)
    monkeypatch.setattr(spiral, "run_scf", spy)
    root = pytestconfig.rootpath
    case = root / "tests/data/qe/h-chain-spiral.in"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        default = Calculator.from_file(case, pseudo_dir=root / PSEUDO, announce=False,
                                       startingwfc="atomic")
        plain = Calculator.from_file(case, pseudo_dir=root / PSEUDO, announce=False)
        for calc, given in ((default, {}), (plain, {"startingwfc": "atomic"}), (plain, {})):
            with pytest.raises(_StartSeen):
                calc.get_spiral_relaxation(**given)
    assert seen == ["atomic", "atomic", None]


#: Three workflows that run ``run_scf`` themselves, each with the cheapest cell
#: their checks admit before the first SCF, and the value a plain calculator
#: hands on: the two that name the keyword pass their own default, the
#: magnetoelectric difference passes nothing and leaves ``run_scf``'s.
_OWN_SCF = {
    "ladder": ("alas-piezo-tiny.in",
               lambda calc: calc.get_piezoelectric_kmesh_ladder(meshes=(2,)),
               "atomic+random"),
    "sublattice": ("fe2-canted-nosoc.in",
                   lambda calc: calc.get_relaxed_sublattice_angle([1]),
                   "atomic+random"),
    "magnetoelectric": ("h-atom-noncolin.in",
                        lambda calc: calc.get_magnetoelectric_tensor(),
                        None),
}


@pytest.mark.parametrize("path", sorted(_OWN_SCF))
def test_a_calculator_default_reaches_a_workflow_that_runs_its_own_scf(
        path, pytestconfig, monkeypatch):
    """``Calculator(startingwfc='atomic')`` reaches the SCFs of these workflows.

    Each forwards ``**options`` filtered by named parameter, so a keyword it
    does not name is dropped: the ladder and the sublattice relaxation now name
    it, and the magnetoelectric difference takes it with the other SCF-only
    defaults (``Calculator._inner_scf_options``). The spy keeps ``run_scf``'s
    signature and stops the run at the first SCF, so nothing is computed; the
    ladder builds its first rung's ``Calculation`` before it.
    """
    import inspect

    import defuqumat.scf.driver as driver_module
    import defuqumat.workflows.piezo_ladder as ladder

    seen = []

    def spy(*args, **options):
        seen.append(options.get("startingwfc"))
        raise _StartSeen

    spy.__signature__ = inspect.signature(run_scf)
    # The ladder imports ``run_scf`` with the module; the other two at the call.
    monkeypatch.setattr(ladder, "run_scf", spy)
    monkeypatch.setattr(driver_module, "run_scf", spy)
    root = pytestconfig.rootpath
    case, call, plain_value = _OWN_SCF[path]
    text = (root / "tests/data/qe" / case).read_text()
    if path == "sublattice":
        # The constraint and the card the workflow asks for, as
        # ``test_sublattice_relaxation._iron`` adds them.
        text = text.replace(
            "    nosym = .true.\n",
            "    nosym = .true.\n"
            "    constrained_magnetization = 'atomic fsm direction'\n    lambda = 0.02\n")
        text += "STARTING_MOMENTS\n  1.868 0 0\n  0 1.868 0\n"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for given in ({"startingwfc": "atomic"}, {}):
            calc = Calculator.from_text(text, root / PSEUDO, announce=False, **given)
            with pytest.raises(_StartSeen):
                call(calc)
    assert seen == ["atomic", plain_value]


@pytest.mark.parametrize("case, nbnd", [
    # A hydrogen atom, a scalar dataset: its orbital used in both spin
    # components (``atomic_wfc_nc``), 2 spinors.
    ("h-atom-noncolin.in", 2),
    # A spiral: the up orbitals on the ``k + q/2`` sphere, the down ones on
    # ``k - q/2``, 2 spinors from one hydrogen atom.
    ("h-chain-spiral.in", 2),
    # A fully-relativistic dataset: the spin-angle functions, 12 for platinum
    # (``atomic_wfc_so``), where the doubling would give 22.
    ("pt-soc-nosym.in", 12),
])
def test_a_spinor_start_goes_through_the_factor(pytestconfig, case, nbnd):
    """Each spinor branch builds its atomic set its own way; the factor fits all three."""
    root = pytestconfig.rootpath
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calculation = Calculator.from_file(
            root / "tests/data/qe" / case, pseudo_dir=root / PSEUDO,
            announce=False).calculation
        potential = calculation.potential(calculation.starting_density())
        hamiltonians = calculation.hamiltonian(potential.v_scf)
    assert calculation.npol == 2
    starts = {start: np.asarray(calculation.starting_wavefunctions(
        hamiltonians, nbnd, startingwfc=start)) for start in STARTINGWFC}
    assert starts["atomic+random"].shape == starts["atomic"].shape
    assert starts["atomic+random"].shape[-2] == nbnd
    assert np.all(np.isfinite(starts["atomic+random"]))
    assert np.abs(starts["atomic+random"] - starts["atomic"]).max() > 1e-3


@pytest.mark.slow
def test_the_bismuthene_lock_on_a_small_mesh(pytestconfig):
    """The lock of ``OPEN.md`` Part XXXIII item 1 on a 2x2x1 mesh, and the guard seen to fire.

    The cell of the slow test below with the mesh cut to 2x2x1 and ``conv_thr``
    loosened to 1e-6, where the lock is larger: the plain atomic start
    converges to -259.3299054269 Ry, **192 mRy** above the -259.5216576744 Ry
    of ``atomic+random``, and ``nbnd = 22`` (a random top-up, so no factor)
    gives -259.5216576507 Ry from either start, which is the ground state the
    default is held to. The default arm passes no ``startingwfc``, so it is a
    plain ``get_scf()`` that takes the factor. Slow: 18.3 s measured with a warm
    compilation cache, above the gate's budget of about 10 s.
    """
    root = pytestconfig.rootpath
    text = _bismuthene(root, kmesh=" 2 2 1 0 0 0")
    options = dict(pseudo_dir=root / PSEUDO, memory_mode="speed", conv_thr=1e-6,
                   announce=False)
    default = Calculator.from_text(text, **options).get_scf()
    atomic = Calculator.from_text(text, startingwfc="atomic", **options).get_scf()
    assert default.converged and atomic.converged
    assert default.total_energy == pytest.approx(-259.5216576507, abs=1e-6)
    assert atomic.total_energy - default.total_energy > 0.1


@pytest.mark.slow
def test_bismuthene_reaches_its_ground_state_by_default(pytestconfig):
    """The lock of ``OPEN.md`` Part XXXIII item 1 on the cell of the record.

    Bismuthene of ``bismuthene-epsilon-us-soc.in`` with the scalar ultrasoft
    dataset, collinear and unpolarized, at 12/96 Ry, 4x4x1, fixed occupations
    and the default ``nbnd`` (15 bands, 18 atomic orbitals). From the plain
    atomic start it converges to -259.3604365474 Ry, 47.3 mRy above the
    ground state a random top-up reaches (-259.4077281706 Ry), and says
    nothing; ``atomic+random`` reaches the ground state. ``pw.x`` gives the
    same pair from its own two starts.
    """
    root = pytestconfig.rootpath
    text = _bismuthene(root)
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
