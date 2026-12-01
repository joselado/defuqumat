"""Buffer bands, the residual check at the exit and the second pass of a fixed-density solve.

``plans/bands-robustness.md`` and its second read. A fixed-density solve whose
block ends inside a dense set of bands stalls: on the 1H-NbSe2 monolayer at
``ecutwfc = 40`` a block of 24 bands took the whole budget at K with an error of
4e-4 Ry against a dense ``eigh``. The cure is a block with buffer bands above
the returned ones, a residual test at the exit for the false exit that the test
on ``|de|`` allows, and one second pass with a larger buffer for a point still
unsettled. All three are opt-in (``nbnd_buffer``) until the 3x3 sweep sets the
default, so the first test here is that nothing a caller does without the
knob reaches the solver differently.

Everything is checked on two-atom silicon at ``ecutwfc = 12`` at its starting
density (no SCF), with ``tests/exact_reference.py`` as the reference, and on an
ultrasoft and a spin-orbit cell for the two regimes the exit check is on for
beside the norm-conserving scalar one. The numbers the bounds rest on were
measured on these cells on 2026-12-01: the returned bands of a buffered solve
within 3e-12 Ry of the dense ones at ``ethr = 1e-10`` while the first buffer
row is 1e-4 to 2e-3 Ry off; at a loose ``ethr = 1e-2`` the plain exit 5e-4 to
4e-3 Ry off and the checked one below 1.4e-12; the tangent of the eigenvalues
in a scale of the potential 9e-7 from a central difference.
"""

from __future__ import annotations

import copy
import functools
import types
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg

from defuqumat.calculator import Calculator
from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.scf.driver import run_scf
from defuqumat.solvers import davidson
from defuqumat.system.builder import build_system
from defuqumat.system.kpoints import KPoints
from defuqumat.workflows import nscf
from defuqumat.workflows.bands import run_bands
from defuqumat.workflows.topology import DFTSource
from tests.exact_reference import exact_eigenpairs

pytestmark = pytest.mark.unit

#: Gamma, a point a little off it where the conduction triplet is split, and
#: one further out. Six bands cut that triplet at the second point.
SILICON = """
&control
  calculation = 'scf'
/
&system
  ibrav = 2, celldm(1) = 10.2, nat = 2, ntyp = 1, ecutwfc = 12.0,
  nosym = .true., noinv = .true.
/
&electrons
  conv_thr = 1.0d-8
/
ATOMIC_SPECIES
 Si 28.086 Si.pz-vbc.UPF
ATOMIC_POSITIONS alat
 Si 0.00 0.00 0.00
 Si 0.25 0.25 0.25
K_POINTS crystal
 3
 0.0 0.0 0.0 1
 0.02 0.0 0.0 1
 0.25 0.0 0.0 1
"""

ULTRASOFT = """
&control
  calculation = 'scf'
/
&system
  ibrav = 2, celldm(1) = 10.20, nat = 2, ntyp = 1, nosym = .true., noinv = .true.,
  occupations = 'smearing', degauss = 0.02, ecutwfc = 10.0, ecutrho = 40.0,
/
&electrons
/
ATOMIC_SPECIES
 Si 28.086 Si.pz-n-rrkjus_psl.0.1.UPF
ATOMIC_POSITIONS alat
 Si 0.00 0.00 0.00
 Si 0.25 0.25 0.25
K_POINTS automatic
 2 1 1 0 0 0
"""

SPIN_ORBIT = """
&control
  calculation = 'scf'
/
&system
  ibrav = 2, celldm(1) = 7.42, nat = 1, ntyp = 1,
  noncolin = .true., lspinorb = .true., nosym = .true., noinv = .true.,
  occupations = 'smearing', degauss = 0.02, smearing = 'mp',
  ecutwfc = 15.0, ecutrho = 120.0,
/
&electrons
/
ATOMIC_SPECIES
 Pt 195.08 Pt.rel-pz-n-rrkjus.UPF
ATOMIC_POSITIONS alat
 Pt 0.0 0.0 0.0
K_POINTS automatic
 2 1 1 0 0 0
"""

ETHR = 1.0e-10
NBND = 8
#: The keywords the SCF and a solve without the knob hand the compiled solver.
BEFORE = {"robust", "return_steps", "return_finite", "indices"}


@pytest.fixture(scope="module", autouse=True)
def _drop_compiled_code():
    """Free the compiled programs of the three cells at the end (``.claude/rules/memory-design.md``)."""
    yield
    jax.clear_caches()


def _quiet_calculator(text, pseudo_dir, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Calculator.from_text(text, pseudo_dir, announce=False, **options)


@pytest.fixture(scope="module")
def silicon(pseudo_dir):
    """``(calc, calculation, density, hamiltonian, exact)`` at the starting density."""
    calc = _quiet_calculator(SILICON, pseudo_dir, memory_mode="memory")
    calculation = calc.calculation
    density = calculation.starting_density()
    (hamiltonian,) = nscf.fixed_density_hamiltonians(calculation, density)
    exact = np.array([np.asarray(exact_eigenpairs(hamiltonian, ik, 16)[0])
                      for ik in range(hamiltonian.nk)])
    return calc, calculation, density, hamiltonian, exact


@functools.lru_cache(maxsize=2)
def _augmented(text, pseudo_dir):
    """``(calculation, hamiltonian)`` of an augmented cell at its starting density."""
    calculation = _quiet_calculator(text, pseudo_dir).calculation
    (hamiltonian,) = nscf.fixed_density_hamiltonians(
        calculation, calculation.starting_density())
    return calculation, hamiltonian


def _solve(hamiltonian, nbnd, nbuffer=0, ethr=ETHR, exit_residual=None):
    return davidson.davidson_eigensolver_all(
        hamiltonian, nbnd + nbuffer, None, ethr, return_steps=True,
        robust_retry=False, nbuffer=nbuffer, exit_residual=exit_residual)


# --------------------------------------------------------------------------
# what reaches the solver without the knob
# --------------------------------------------------------------------------


def test_without_the_knob_the_solver_is_called_as_before(silicon, pseudo_dir,
                                                         monkeypatch):
    """The SCF and a fixed-density solve that does not ask hand the solver today's keywords.

    A keyword passed at its default is a second trace of the compiled solver
    (the review, finding 3), so the new ones must not be passed at all. The
    lowered text of ``_every_k`` on master and on this branch was compared by
    hand (equal); this is the guard that stays, and it would fire on an
    implementation that always forwards them.
    """
    seen = []

    def recording(compiled):
        def call(*args, **kwargs):
            seen.append(frozenset(kwargs))
            return compiled(*args, **kwargs)
        call.clear_cache = compiled.clear_cache
        return call

    monkeypatch.setattr(davidson, "_every_k", recording(davidson._every_k))
    monkeypatch.setattr(davidson, "_every_k_donating",
                        recording(davidson._every_k_donating))
    _, calculation, density, _, _ = silicon
    system = build_system(parse_pw_input(SILICON))
    pseudos = tuple(read_upf(pseudo_dir / s.pseudo_file) for s in system.structure.species)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_scf(system, pseudos, conv_thr=1e-6)
        nscf.fixed_density_states(system, pseudos, density, nbnd=NBND,
                                  calculation=calculation)
    assert seen and all(keys <= BEFORE for keys in seen), sorted(set().union(*seen))

    # and the recorder does see them when they are asked for
    seen.clear()
    nscf.fixed_density_states(system, pseudos, density, nbnd=NBND,
                              calculation=calculation, nbnd_buffer=4)
    assert {"nbuffer", "exit_residual"} <= set().union(*seen)


# --------------------------------------------------------------------------
# the solver
# --------------------------------------------------------------------------


def test_buffer_rows_are_passive_and_dropped(silicon):
    """The returned bands are exact to ``ethr``; the buffer rows are neither returned nor converged.

    The first buffer eigenvalue (the last returned one plus the edge gap) is
    1e-4 to 2e-3 Ry off the dense one, so the buffer rows were not held to
    ``ethr``, and the block with them takes fewer steps than the same twelve
    bands all tested (11 to 14 against 15 to 21).
    """
    _, _, _, hamiltonian, exact = silicon
    energies, states, steps, unsettled, edge, residual = _solve(hamiltonian, NBND, 4)
    assert energies.shape == (3, NBND) and states.shape[1] == NBND
    assert np.all(np.asarray(unsettled) == 0)
    assert np.isnan(np.asarray(residual)).all()
    assert np.abs(np.asarray(energies) - exact[:, :NBND]).max() < ETHR
    buffer = np.asarray(energies)[:, -1] + np.asarray(edge)
    assert np.abs(buffer - exact[:, NBND]).min() > 1e3 * ETHR

    plain = _solve(hamiltonian, NBND + 4)
    assert np.all(np.asarray(steps) < np.asarray(plain[2])), (steps, plain[2])


def test_the_residual_check_removes_a_false_exit(silicon):
    """At ``ethr = 1e-2`` the test on ``|de|`` passes with a large residual; the check does not.

    Built so that it fires by construction (the review, finding 4): without the
    check the eigenvalues are 5e-4 to 4e-3 Ry off the dense ones, with it below
    1.4e-12.
    """
    _, _, _, hamiltonian, exact = silicon
    bound = davidson.exit_residual_threshold(ETHR)
    loose = _solve(hamiltonian, NBND, ethr=1e-2)
    checked = _solve(hamiltonian, NBND, ethr=1e-2, exit_residual=bound)
    assert np.abs(np.asarray(loose[0]) - exact[:, :NBND]).max() > 1e-4
    assert np.abs(np.asarray(checked[0]) - exact[:, :NBND]).max() < ETHR
    assert np.asarray(checked[5]).max() < bound


def test_a_buffer_row_never_sets_the_tangent_width(silicon):
    """The tangent of the returned eigenvalues does not read the buffer rows' thresholds.

    The buffer rows are handed ``ethr = inf``: through ``tangent_width`` that
    would set ``eta = inf`` and move the tangent (by 1.8e-2 on this cell's
    eight-point mesh, the review, finding 4), so the two tangents being
    bit-identical is the slice. The tangent is also within 1e-5 of a central
    difference (9e-7 measured; the derivative of the approximate solver moves
    with the block by 3e-7, so 1e-8 would fail a correct solve).
    """
    _, calculation, density, _, _ = silicon
    v_scf = calculation.potential(density).v_scf

    def eigenvalues(scale, row):
        (h,) = calculation.hamiltonian(v_scf * scale)
        return davidson.davidson_eigensolver_all(
            h, NBND + 4, None, row, robust_retry=False, nbuffer=4)[0]

    finite = jnp.full((NBND + 4,), ETHR)
    infinite = finite.at[NBND:].set(jnp.inf)
    _, tangent = jax.jvp(lambda s: eigenvalues(s, finite), (1.0,), (1.0,))
    _, guarded = jax.jvp(lambda s: eigenvalues(s, infinite), (1.0,), (1.0,))
    assert np.array_equal(np.asarray(tangent), np.asarray(guarded))
    step = 1e-4
    up, _ = jax.jvp(lambda s: eigenvalues(s, finite), (1.0 + step,), (1.0,))
    down, _ = jax.jvp(lambda s: eigenvalues(s, finite), (1.0 - step,), (1.0,))
    difference = (np.asarray(up) - np.asarray(down)) / (2 * step)
    assert np.abs(np.asarray(tangent) - difference).max() < 1e-5


@pytest.mark.parametrize("text, regime, nbnd", [
    (ULTRASOFT, "ultrasoft scalar", 8),
    (SPIN_ORBIT, "spinor", 12),
], ids=["ultrasoft", "spin-orbit"])
def test_the_exit_check_holds_against_the_dense_reference(text, regime, nbnd,
                                                          pseudo_dir):
    """With the buffer and the check the bands are those of ``eigh(H, S)`` to ``ethr``.

    The two regimes besides the norm-conserving scalar one that the check is
    on for. The residual is formed outside the solver, ``H psi - e S psi``
    from ``apply`` and ``apply_s``, in the plain norm the check uses, and is
    below the bound.
    """
    calculation, hamiltonian = _augmented(text, pseudo_dir)
    assert nscf.exit_check_regime(calculation, (hamiltonian,)) == regime
    bound = nscf.exit_residual_for(calculation, ETHR, (hamiltonian,))
    assert bound == pytest.approx(np.sqrt(ETHR * davidson.EXIT_RESIDUAL_ENERGY))
    energies, states, _, unsettled, _, largest = _solve(
        hamiltonian, nbnd, 4, exit_residual=bound)
    assert np.all(np.asarray(unsettled) == 0)
    for ik in range(hamiltonian.nk):
        live = np.asarray(hamiltonian.state_mask[ik])
        eye = jnp.eye(hamiltonian.ndim, dtype=hamiltonian.dtype)
        s = np.asarray(hamiltonian.apply_s(eye, ik)).T[np.ix_(live, live)]
        h = np.asarray(hamiltonian.matrix(ik))[np.ix_(live, live)]
        values = scipy.linalg.eigh(0.5 * (h + h.conj().T), 0.5 * (s + s.conj().T),
                                   eigvals_only=True)
        assert np.abs(np.asarray(energies[ik]) - values[:nbnd]).max() < ETHR
        psi = states[ik]
        residual = (hamiltonian.apply(psi, ik)
                    - energies[ik][:, None] * hamiltonian.apply_s(psi, ik))
        norms = np.sqrt(np.sum(np.abs(np.asarray(residual)) ** 2, axis=1))
        assert norms.max() < bound
        assert float(largest[ik]) == pytest.approx(norms.max(), rel=1e-3, abs=1e-12)


# --------------------------------------------------------------------------
# the count and the list
# --------------------------------------------------------------------------


def test_the_buffer_count_is_resolved_and_clamped(monkeypatch):
    resolve = nscf.resolve_nbnd_buffer
    monkeypatch.delenv(nscf.NBND_BUFFER_ENV, raising=False)
    assert nscf.NBND_BUFFER_DEFAULT == 0
    assert resolve(None, 24, 10_000) == 0
    assert resolve("auto", 24, 10_000) == 8
    assert resolve("auto", 120, 10_000) == 30
    assert resolve(2, 24, 10_000) == 2            # explicit and unclamped: as asked
    monkeypatch.setenv(nscf.NBND_BUFFER_ENV, "auto")
    assert resolve(None, 24, 10_000) == 8
    monkeypatch.setenv(nscf.NBND_BUFFER_ENV, "5")
    assert resolve(None, 24, 10_000) == 5
    assert resolve(0, 24, 10_000) == 0            # the call wins over the environment
    # david (nbnd + B) <= space: 169 // 4 - 36 = 6 left, 169 // 4 - 39 = 3 is none
    assert resolve("auto", 36, 169) == 6
    assert resolve("auto", 39, 169) == 0
    with pytest.warns(UserWarning, match="6 buffer bands are used"):
        assert resolve(8, 36, 169) == 6
    with pytest.raises(ValueError, match="negative"):
        resolve(-1, 24, 10_000)
    with pytest.raises(ValueError, match="whole number"):
        resolve("many", 24, 10_000)


def test_the_exit_check_is_on_only_for_the_tested_regimes(silicon):
    _, calculation, _, hamiltonian, _ = silicon
    assert nscf.exit_check_regime(calculation, (hamiltonian,)) == "norm-conserving scalar"
    assert nscf.exit_residual_for(calculation, ETHR, (hamiltonian,)) == pytest.approx(1e-6)

    def moved(**changes):
        other = copy.copy(calculation)
        for name, value in changes.pop("calculation", {}).items():
            object.__setattr__(other, name, value)
        if changes:
            other.system = types.SimpleNamespace(**{
                name: getattr(calculation.system, name)
                for name in ("spiral", "nspin", "domag")} | changes)
        return other

    single = types.SimpleNamespace(name="single")
    for other in (moved(calculation={"gamma_only": True}),
                  moved(calculation={"band_precision": single}),
                  moved(spiral=True), moved(nspin=2), moved(nspin=4, domag=True)):
        assert nscf.exit_check_regime(other, (hamiltonian,)) is None
        assert nscf.exit_residual_for(other, ETHR, (hamiltonian,)) is None
    # an operator of another class, the orbital-field route's, has its own norm
    assert nscf.exit_check_regime(calculation, (object(),)) is None


# --------------------------------------------------------------------------
# the workflow
# --------------------------------------------------------------------------


def _path():
    return KPoints.from_cartesian(
        np.linspace([0.0, 0.0, 0.0], [0.5, 0.5, 0.5], 7), np.full(7, 1.0 / 7))


def test_bands_come_back_at_nbnd_with_the_report(silicon, capsys):
    """``run_bands`` returns ``(nk, nbnd)`` with or without a buffer, and fills the four fields."""
    calc, calculation, density, _, _ = silicon
    options = dict(nbnd=NBND, conv_thr=1e-8, calculation=calculation)
    plain = run_bands(calc.system, calc.pseudos, density, _path(), **options)
    assert capsys.readouterr().out == ""
    buffered = run_bands(calc.system, calc.pseudos, density, _path(),
                         nbnd_buffer=4, verbose=True, **options)
    printed = capsys.readouterr().out
    assert printed.count("Computing kpt #:") == 7 and "of     7" in printed
    assert "ethr =  1.25E-10,  avg # of iterations =" in printed

    assert plain.eigenvalues.shape == buffered.eigenvalues.shape == (7, NBND)
    assert plain.nbnd_buffer == 0 and plain.edge_gap is None
    assert plain.davidson_iterations.shape == plain.davidson_unconverged.shape == (7,)
    assert buffered.nbnd_buffer == 4 and buffered.edge_gap.shape == (7,)
    assert (buffered.edge_gap >= 0).all()
    assert plain.converged and buffered.converged
    assert (buffered.davidson_iterations < plain.davidson_iterations).all()
    np.testing.assert_allclose(buffered.eigenvalues, plain.eigenvalues, atol=1e-8, rtol=0)


def _short(calculation, budget=6):
    """A copy of ``calculation`` whose eigensolver stops after ``budget`` steps."""
    short = copy.copy(calculation)
    short.eigensolver = functools.partial(davidson.davidson_eigensolver_all,
                                          max_iterations=budget)
    return short


def _unsettled_warnings(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = call()
    return result, [str(w.message) for w in caught if "did not converge" in str(w.message)]


def test_a_point_still_unsettled_is_solved_again_once_and_warned_once(silicon,
                                                                       monkeypatch):
    """Over two blocks of a path: the steps of the two passes add, and one warning names both.

    Six steps settle nothing here, so every point takes the first pass and the
    second, ``6 + 6``, and stays unsettled.
    """
    calc, calculation, density, _, _ = silicon
    short = _short(calculation)
    per_k = nscf._per_k_table_bytes(short)
    monkeypatch.setattr(nscf, "KSET_BLOCK_BYTES", 4 * per_k + 1)
    blocks, _ = nscf.kset_blocks(short, _path())
    assert len(blocks) == 2
    bands, said = _unsettled_warnings(lambda: run_bands(
        calc.system, calc.pseudos, density, _path(), nbnd=NBND, conv_thr=1e-8,
        calculation=short, nbnd_buffer=4))
    assert (bands.davidson_iterations == 12).all(), bands.davidson_iterations
    assert not bands.converged
    assert len(said) == 1, said
    assert "7 of 7 k-points" in said[0] and "took 12 Davidson steps" in said[0]
    assert "4 buffer bands" in said[0] and "second pass" in said[0]


def test_the_topology_source_takes_the_buffer_and_the_second_pass(silicon):
    """The Wannier route solves through ``DFTSource.states``, and gets the same second pass."""
    calc, calculation, density, _, _ = silicon
    points = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.5, 0.5]])

    def states(source_calculation, nbnd_buffer):
        return DFTSource(system=calc.system, pseudos=calc.pseudos, density=density,
                         nocc=4, nbnd=NBND, calculation=source_calculation,
                         nbnd_buffer=nbnd_buffer).states(points)

    plain, said = _unsettled_warnings(lambda: states(calculation, 0))
    buffered, said_buffered = _unsettled_warnings(lambda: states(calculation, 4))
    assert not said and not said_buffered
    assert np.asarray(buffered.energies).shape == (3, NBND)
    np.testing.assert_allclose(np.asarray(buffered.energies), np.asarray(plain.energies),
                               atol=1e-8, rtol=0)
    _, said = _unsettled_warnings(lambda: states(_short(calculation), 4))
    assert len(said) == 1 and "took 12 Davidson steps" in said[0], said
