"""Non-self-consistent diagonalisation at a fixed density.

``PW/src/non_scf.f90``. The density comes from a converged SCF run, the
potential built from it is frozen, and the Hamiltonian is diagonalised wherever
the caller asks -- which is the same operation whether those k-points form a
band path (:mod:`defuqumat.workflows.bands`) or a denser uniform grid for a
density of states (:mod:`defuqumat.workflows.dos`). This module is that shared
core; the two workflows differ only in what they do with the eigenvalues
afterwards.

A denser grid is the whole reason a DOS is an NSCF run rather than a by-product
of the SCF: the density converges on a coarse grid, but a density of states
resolved to a few tens of meV needs an order of magnitude more k-points, and
paying for those inside the SCF loop would be waste.
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import warnings

import numpy as np

from defuqumat.batching import resolve_k_batch, resolve_memory_mode, resolve_wfc_store
from defuqumat.parallel import current_pools
from defuqumat.pseudo.upf import Pseudopotential
from defuqumat.scf.driver import Calculation
from defuqumat.solvers.davidson import (
    DAVID_NDIM, ETHR_MIN, MAX_ITERATIONS, exit_residual_threshold,
)
from defuqumat.system.builder import System
from defuqumat.system.cell import Cell
from defuqumat.system.kpoints import KPoints, for_spin as kpoints_for_spin
from defuqumat.units import RY_TO_EV

__all__ = [
    "NSCFResult",
    "FixedDensitySolve",
    "ProgressLine",
    "exit_check_regime",
    "exit_residual_for",
    "fixed_density_bands",
    "fixed_density_solve",
    "fixed_density_states",
    "resolve_nbnd_buffer",
    "run_nscf",
    "denser_grid",
    "grid_symmetry",
]


@dataclass
class NSCFResult:
    """Eigenvalues on a fixed density, with whatever occupation statistic applies.

    ``eigenvalues`` and ``occupations`` are ``(nk, nbnd)`` for an unpolarized run
    and ``(2, nk, nbnd)`` for LSDA -- the spin axis is squeezed away when there
    is only one channel, the same convention
    :class:`~defuqumat.scf.driver.SCFResult` uses, so that everything written
    against the unpolarized shape keeps working and a polarized result cannot be
    mistaken for one. :attr:`eigenvalues_by_spin` always has the axis.
    """

    kpoints: KPoints
    eigenvalues: np.ndarray  # (nk, nbnd) or (2, nk, nbnd), Ry
    occupations: np.ndarray | None = None  # same shape, QE's wg
    fermi_energy: float | None = None  # Ry
    homo: float | None = None  # Ry
    lumo: float | None = None  # Ry
    nspin: int = 1
    #: Only when ``tot_magnetization`` constrained the channels separately.
    fermi_energy_up: float | None = None
    fermi_energy_down: float | None = None
    #: The scalar threshold every band was converged to, in Ry
    #: (:func:`fixed_density_ethr`); what a degeneracy tolerance read on these
    #: eigenvalues is resolved against.
    ethr: float | None = None
    #: Davidson steps per k-point, both passes added, ``(nk,)`` or ``(2, nk)``
    #: at ``nspin = 2``. The SCF's history has a key of the same name that is
    #: the *mean* over k of one iteration; this is per k-point.
    davidson_iterations: np.ndarray | None = None
    #: Returned bands still unsettled per k-point after the solve, same shape.
    davidson_unconverged: np.ndarray | None = None
    #: The buffer bands solved above the returned ones (0: none).
    nbnd_buffer: int | None = None
    #: The first buffer eigenvalue minus the last returned one per k-point, Ry,
    #: same shape, ``None`` without a buffer. A Ritz upper bound at the edge of
    #: the solved block, not the gap at the filling (``SCFResult.cut_gap``): a
    #: small one proves a multiplet cut by the returned bands.
    edge_gap: np.ndarray | None = None

    @property
    def converged(self) -> bool | None:
        """Whether every returned band settled at every k-point; ``None`` if not recorded."""
        if self.davidson_unconverged is None:
            return None
        return not bool(np.any(np.asarray(self.davidson_unconverged) > 0))

    @property
    def eigenvalues_ev(self) -> np.ndarray:
        return self.eigenvalues * RY_TO_EV

    @property
    def eigenvalues_by_spin(self) -> np.ndarray:
        """``(nspin, nk, nbnd)`` whatever ``nspin`` is."""
        return self.eigenvalues if self.nspin == 2 else self.eigenvalues[None]

    @property
    def occupations_by_spin(self) -> np.ndarray:
        return self.occupations if self.nspin == 2 else self.occupations[None]


def fixed_density_ethr(conv_thr: float, nelec: float) -> float:
    """The scalar ``ethr`` every band of a fixed-density solve is held to.

    ``setup.f90``'s rule, ``max(ETHR_MIN, 0.1 min(1e-2, conv_thr / nelec))``:
    with no SCF to tighten the threshold over it is picked once from the
    accuracy of the density the bands are computed in, and a scalar holds
    every band to it, the empty ones included (``diago_full_acc`` is an SCF
    notion). It is the promise a consumer of these states reads a degeneracy
    tolerance against (:func:`~defuqumat.solvers.davidson.resolve_degeneracy_tol`),
    which is why it is one function rather than the same line in two places.
    """
    return max(ETHR_MIN, 0.1 * min(1.0e-2, float(conv_thr) / max(1.0, float(nelec))))


#: The buffer count a fixed-density solve uses when neither the caller nor
#: ``DEFUQUMAT_NBND_BUFFER`` asks for one. **0, the solve of before**, until the
#: sweep on the 27-atom NbSe2 cell sets the fraction of the rule
#: (:func:`nbnd_buffer_rule`; ``plans/bands-robustness.md``, "The run on the
#: 3x3 cell"); ``"auto"`` here is the rule. Flipping it moves every
#: fixed-density number, so it is done once, with the rule the sweep chose.
NBND_BUFFER_DEFAULT: int | str = 0

#: The environment variable that sets the buffer count for every fixed-density
#: solve that does not name one: an integer, or ``auto`` for the rule.
NBND_BUFFER_ENV = "DEFUQUMAT_NBND_BUFFER"

#: The fewest buffer bands the clamp leaves in force. A small buffer can be
#: worse than none: on the NbSe2 monolayer at ``ecutwfc = 60`` two buffers left
#: one k-point with 7 unsettled bands where the plain block had none
#: (``notes/bands-buffer/probe60.log``, ``c1e-10-buf2-inf``), so a clamp that
#: would leave fewer than this uses none. A count asked for explicitly and not
#: clamped is honoured as asked.
MIN_NBND_BUFFER = 4

#: The regimes the residual check at the exit is on for, each with a fast test
#: against a dense ``eigh`` (``tests/unit/test_fixed_density_buffer.py``). A
#: list of what is tested and not of what is excluded, so a new regime is off
#: until it has its test (:func:`exit_check_regime`).
TESTED_EXIT_REGIMES = ("norm-conserving scalar", "ultrasoft scalar", "spinor")


def nbnd_buffer_rule(nbnd: int) -> int:
    """The buffer count ``"auto"`` asks for: ``max(8, nbnd // 4)``.

    The level spacing at the top of a block goes as one over the size of the
    cell, so a fixed energy window above the block needs a fixed fraction of
    the bands. At ``nbnd = 24`` this is the 8 measured on the NbSe2 monolayer;
    the fraction is the one number the monolayer cannot set, and the 3x3 sweep
    does (``notes/bands-buffer/sweep_3x3.py``).
    """
    return max(8, int(nbnd) // 4)


def _clamp_buffer(count: int, nbnd: int, space: int, david: int) -> int:
    """``count`` buffer bands cut to what the space holds beside ``nbnd``.

    ``david (nbnd + B) <= space``, so the Davidson workspace of the larger block
    is not capped below ``david`` times it: a capped workspace takes expansion
    room from the returned bands, and the ``DAVID_NDIM`` note records that a
    smaller one moved a one-shot number. A clamp that leaves fewer than
    :data:`MIN_NBND_BUFFER` uses none.
    """
    room = int(space) // int(david) - int(nbnd)
    if count <= room:
        return count
    return room if room >= MIN_NBND_BUFFER else 0


def resolve_nbnd_buffer(asked, nbnd: int, space: int, david: int | None = None,
                        *, quiet: bool = False) -> int:
    """How many buffer bands a fixed-density solve of ``nbnd`` bands carries.

    ``asked`` is an integer (0 is the block of before), ``"auto"`` for
    :func:`nbnd_buffer_rule`, or ``None`` for ``DEFUQUMAT_NBND_BUFFER`` and then
    :data:`NBND_BUFFER_DEFAULT`. The count is then clamped so that ``david
    (nbnd + B)`` fits the smallest space of the k-set (``npol min_k npw``,
    :attr:`~defuqumat.hamiltonian.operator.Hamiltonian.space`), and a clamp
    that would leave fewer than :data:`MIN_NBND_BUFFER` gives 0. An explicit
    count that is clamped is warned about. The caller's ``nbnd`` is never
    touched, so a request that runs without a buffer runs with one.

    Which callers the clamp turns off: any ``nbnd`` above ``space / david - 4``,
    which is the ultracell's basis solve (``PLAN.md`` P88, ``4 nbnd > npw``)
    and any band count near a quarter of the space.
    """
    if asked is None:
        env = os.environ.get(NBND_BUFFER_ENV, "").strip()
        asked = env if env else NBND_BUFFER_DEFAULT
    if isinstance(asked, str):
        word = asked.strip().lower()
        explicit = word != "auto"
        try:
            count = nbnd_buffer_rule(nbnd) if word == "auto" else int(word)
        except ValueError as error:
            raise ValueError(
                f"nbnd_buffer = {asked!r}: give a whole number of bands, or "
                "'auto' for max(8, nbnd // 4)") from error
    else:
        explicit = True
        count = int(asked)
    if count < 0:
        raise ValueError(f"nbnd_buffer = {count}: a buffer cannot be negative")
    if count == 0:
        return 0
    david = DAVID_NDIM if david is None else int(david)
    clamped = _clamp_buffer(count, nbnd, space, david)
    if explicit and clamped != count and not quiet:
        warnings.warn(
            f"nbnd_buffer = {count} with nbnd = {nbnd} does not fit a space of "
            f"{space} at diago_david_ndim = {david}: david (nbnd + nbnd_buffer) "
            f"must stay within it, so {clamped} buffer bands are used"
            + (" (fewer than 4 is no buffer)" if clamped == 0 else ""),
            stacklevel=3,
        )
    return clamped


def _solve_space(calculation) -> int:
    """``npol min_k npw`` of ``calculation``, the space its Hamiltonians will hold."""
    npw = calculation.hamiltonian_npw
    npol = calculation.system.npol
    if npw is None:
        return npol * int(calculation.basis.planewaves.mask.shape[-1])
    return npol * int(npw)


def exit_check_regime(calculation, hamiltonians=()) -> str | None:
    """Which of :data:`TESTED_EXIT_REGIMES` ``calculation`` is, or ``None``.

    A norm-conserving or ultrasoft scalar Hamiltonian at ``nspin = 1``, or a
    spinor one that carries no magnetization (``nspin = 4`` with ``domag``
    false, spin-orbit or not), in double precision, on the whole sphere, with
    no DFT+U, no meta-GGA, no PAW and no applied field, and an operator of the
    two plain classes (not one with its own preconditioner, the orbital-field
    route). Everything else is ``None``: half-sphere storage, a spiral, single
    or mixed band precision, ``nspin = 2``, a magnetic noncollinear run, PAW,
    DFT+U, a meta-GGA and the fields are not measured against a dense
    reference, so the check is off there.
    """
    from defuqumat.hamiltonian.noncollinear import SpinorHamiltonian
    from defuqumat.hamiltonian.operator import Hamiltonian

    system = calculation.system
    if (calculation.gamma_only or system.spiral
            or calculation.band_precision.name != "double"
            or calculation.is_paw or calculation.is_hubbard
            or calculation.functional.is_meta
            or getattr(calculation, "magnetic_field", None) is not None
            or getattr(calculation, "berry_field", None) is not None
            or getattr(calculation, "sawtooth", None) is not None
            or any(type(h) not in (Hamiltonian, SpinorHamiltonian)
                   for h in hamiltonians)):
        return None
    if system.nspin == 4:
        return None if system.domag else "spinor"
    if system.nspin != 1:
        return None
    return "ultrasoft scalar" if calculation.is_ultrasoft else "norm-conserving scalar"


def exit_residual_for(calculation, ethr, hamiltonians=()) -> float | None:
    """The residual bound at the exit of ``calculation``'s fixed-density solve, or ``None``.

    :func:`~defuqumat.solvers.davidson.exit_residual_threshold` of ``ethr`` in
    the regimes of :data:`TESTED_EXIT_REGIMES`, ``None`` elsewhere
    (:func:`exit_check_regime`). The SCF never calls this.
    """
    if exit_check_regime(calculation, hamiltonians) is None:
        return None
    return exit_residual_threshold(ethr)


@dataclass
class FixedDensitySolve:
    """What a fixed-density solve returns, with what it measured.

    ``eigenvalues`` is ``(nspin, nk, nbnd)`` and ``states`` the matching
    wavefunctions (a device array, a host store, or ``None`` when they were not
    kept). The per-k arrays are ``(nspin, nk)``: ``steps``, the Davidson steps
    each k-point took, both passes added; ``unsettled``, the returned bands
    still unsettled after them; ``edge_gap``, the first buffer eigenvalue minus
    the last returned one in Ry, a Ritz upper bound (``None`` without a buffer);
    ``residual``, the largest residual norm of the returned bands (``None``
    without the check); ``second_pass``, which k-points were solved again
    (``None`` without a buffer).

    ``edge_gap`` is not :attr:`~defuqumat.scf.driver.SCFResult.cut_gap`: that is
    a gap at the filling, this one at the edge of the solved block, and as an
    upper bound it proves a multiplet cut by the returned set when it is small
    and proves nothing when it is large.
    """

    calculation: Calculation
    system: System | None
    eigenvalues: np.ndarray
    states: object
    steps: np.ndarray
    unsettled: np.ndarray
    edge_gap: np.ndarray | None = None
    residual: np.ndarray | None = None
    second_pass: np.ndarray | None = None
    nbnd_buffer: int = 0
    ethr: float | None = None
    conv_thr: float | None = None
    nbnd: int | None = None

    @property
    def converged(self) -> bool:
        """Whether every returned band of every k-point settled."""
        return not bool(np.any(np.asarray(self.unsettled) > 0))

    def warn(self, stacklevel: int = 3) -> None:
        """The one warning of an unsettled solve (:func:`_say_what_did_not_converge`)."""
        _say_what_did_not_converge(
            self.steps, self.unsettled, self.ethr, self.conv_thr, self.nbnd,
            residual=self.residual, nbnd_buffer=self.nbnd_buffer,
            second_pass=self.second_pass, stacklevel=stacklevel + 1)


def solve_hamiltonians(calculation, hamiltonians, nbnd: int, ethr, *,
                       nbuffer: int = 0, exit_residual=None,
                       keep_states: bool = True, stream: bool | None = None,
                       rows=None, progress=None,
                       second_pass: bool = True) -> FixedDensitySolve:
    """Solve ``hamiltonians`` at a fixed density: the route, then the second pass.

    ``nbnd`` is the caller's band count and ``nbuffer`` the buffer bands solved
    above it. The route is :func:`~defuqumat.scf.streaming.stream_eigenvalues`
    or :func:`~defuqumat.scf.streaming.stream_states` with ``stream`` (always
    when the states are not kept), and the stacked
    :meth:`~defuqumat.scf.driver.Calculation.diagonalize` otherwise, which is
    also the route of the topology sources. ``rows`` solves a k-point pool's
    share. With ``nbuffer = 0`` and no ``exit_residual`` every route calls the
    eigensolver exactly as before and there is no second pass.

    The second pass is here, after whichever route ran, so the callers that
    keep the states on the stacked route get it as the streamed ones do.
    """
    stream = (not keep_states) if stream is None else (stream or not keep_states)
    total = nbnd + int(nbuffer)
    report = {}
    if nbuffer:
        report["nbuffer"] = int(nbuffer)
    if exit_residual is not None:
        report["exit_residual"] = exit_residual
    edge = residual = None
    if stream:
        from defuqumat.scf.streaming import stream_eigenvalues, stream_states

        if keep_states:
            eigenvalues, states, steps, unsettled, edge, residual = stream_states(
                calculation, hamiltonians, total, ethr, progress=progress,
                with_report=True, **report)
        else:
            eigenvalues, steps, unsettled, edge, residual = stream_eigenvalues(
                calculation, hamiltonians, total, ethr, rows=rows,
                progress=progress, with_report=True, **report)
            states = None
    else:
        out = calculation.diagonalize(hamiltonians, total, None, ethr,
                                      return_steps=True, **report)
        eigenvalues, states, steps, unsettled = out[:4]
        if len(out) > 4:
            edge, residual = np.asarray(out[4]), np.asarray(out[5])
    solved = FixedDensitySolve(
        calculation=calculation, system=calculation.system,
        eigenvalues=np.array(eigenvalues), states=states,
        steps=np.array(steps), unsettled=np.array(unsettled),
        edge_gap=None if not nbuffer else np.array(edge),
        residual=None if exit_residual is None else np.array(residual),
        second_pass=np.zeros(np.shape(steps), bool) if nbuffer else None,
        nbnd_buffer=int(nbuffer), ethr=float(ethr), nbnd=int(nbnd))
    if second_pass and nbuffer:
        _second_pass(solved, hamiltonians, exit_residual,
                     np.arange(hamiltonians[0].nk) if rows is None else np.asarray(rows),
                     progress)
    return solved


@partial(jax.jit, donate_argnums=0)
def _splice_states(store, spin, where, rows):
    """``store[spin, where] = rows`` on a device store, written into its buffer."""
    return store.at[spin, where].set(rows)


def _second_pass(solved: FixedDensitySolve, hamiltonians, exit_residual, rows,
                 progress) -> None:
    """Solve each k-point still unsettled once more, with a larger buffer, in place.

    The count is ``max(2 B, B + 8)``, clamped as :func:`resolve_nbnd_buffer`
    clamps; where the clamp leaves it no larger than ``B`` there is no pass,
    since the start vectors are drawn from a fixed key and the second pass
    would be the first one again, bit for bit (review of the plan, finding 2).
    The start is fresh random vectors, which with a larger block are not the
    first pass's. The steps are added to the k-point's count, the eigenvalues,
    states, edge gap and residual replaced.
    """
    calculation = solved.calculation
    nbnd, nbuffer = solved.nbnd, solved.nbnd_buffer
    david = DAVID_NDIM if calculation.david is None else int(calculation.david)
    space = min(h.space for h in hamiltonians)
    bigger = _clamp_buffer(max(2 * nbuffer, nbuffer + 8), nbnd, space, david)
    if bigger <= nbuffer:
        return
    extra = {} if calculation.david is None else {"david": calculation.david}
    if exit_residual is not None:
        extra["exit_residual"] = exit_residual
    calculation = calculation.for_bands(nbnd + bigger)
    for spin, hamiltonian in enumerate(hamiltonians):
        local = np.flatnonzero(solved.unsettled[spin] > 0)
        if not local.size:
            continue
        again = calculation.eigensolver(
            hamiltonian, nbnd + bigger, None, solved.ethr,
            k_batch=calculation.k_batch, return_steps=True,
            indices=jnp.asarray(rows[local]), nbuffer=bigger, **extra)
        energies, states, taken, stuck = again[:4]
        solved.eigenvalues[spin, local] = np.asarray(energies)
        solved.steps[spin, local] += np.asarray(taken)
        solved.unsettled[spin, local] = np.asarray(stuck)
        solved.edge_gap[spin, local] = np.asarray(again[4])
        if solved.residual is not None:
            solved.residual[spin, local] = np.asarray(again[5])
        solved.second_pass[spin, local] = True
        if isinstance(solved.states, np.ndarray):
            solved.states[spin, local] = np.asarray(states)
        elif solved.states is not None:
            solved.states = _splice_states(solved.states, spin, jnp.asarray(local),
                                           states)
        del states
        if isinstance(progress, ProgressLine):
            progress.second(local.size, bigger, np.asarray(taken), np.asarray(stuck))


class ProgressLine:
    """``pw.x``'s "Computing kpt #" line, one per chunk of a streamed solve.

    Called with ``(spin, rows, steps, unsettled)`` after each chunk; ``total``
    is the number of k-points over every channel. :meth:`summary` prints
    ``pw.x``'s closing line, ``ethr`` and the mean step count.
    """

    def __init__(self, total: int, stream=None):
        import time

        self.total = int(total)
        self.done = 0
        self.stream = stream
        self._clock = time.perf_counter
        self.start = self._clock()

    def _print(self, text: str) -> None:
        print(text, file=self.stream, flush=True)

    def __call__(self, spin, rows, steps, unsettled) -> None:
        steps = np.asarray(steps)
        if not steps.size:
            return
        self.done += steps.size
        stuck = int(np.sum(np.asarray(unsettled) > 0))
        self._print(
            f"     Computing kpt #: {self.done:5d} of {self.total:5d}  total time "
            f"{self._clock() - self.start:9.1f} s  avg # of iterations = "
            f"{steps.mean():.1f}, max {int(steps.max())}"
            + (f", {stuck} with bands unsettled" if stuck else ""))

    def second(self, count, nbuffer, steps, unsettled) -> None:
        stuck = int(np.sum(np.asarray(unsettled) > 0))
        self._print(
            f"     second pass at {count} k-points with {nbuffer} buffer bands: "
            f"avg # of iterations = {np.mean(steps):.1f}, max {int(np.max(steps))}, "
            f"{stuck} still with bands unsettled")

    def summary(self, ethr, steps) -> None:
        self._print(f"     ethr = {float(ethr):9.2E},  avg # of iterations = "
                    f"{float(np.mean(steps)):5.1f}")


def fixed_density_states(
    system: System,
    pseudos: tuple[Pseudopotential, ...],
    density: jnp.ndarray,
    kpoints: KPoints | None = None,
    nbnd: int | None = None,
    conv_thr: float = 1.0e-6,
    k_batch: int | None | str = "default",
    ns: jnp.ndarray | None = None,
    tau: jnp.ndarray | None = None,
    becsum: tuple = (),
    field=None,
    field_scale: float | None = None,
    david: int | None = None,
    kcart: np.ndarray | None = None,
    calculation: Calculation | None = None,
    keep_states: bool = True,
    wfc_store: str | None = "default",
    memory_check: str | None = None,
    nbnd_buffer: int | str | None = None,
):
    """Diagonalise once at every k-point of ``system`` with ``density`` fixed.

    Returns ``(calculation, system, eigenvalues, wavefunctions)``: the caller
    usually needs the :class:`~defuqumat.scf.driver.Calculation` too, because the
    electron count and the symmetry group live on it and both are needed to turn
    eigenvalues into occupations. :func:`fixed_density_bands` is this without the
    wavefunctions, which is all a band structure or a density of states wants;
    a projection onto atomic orbitals is what needs them kept.

    The potential is built once from the given density and never updated -- that
    is the whole content of "non self-consistent".

    ``ns`` is the converged Hubbard occupation matrix (``SCFResult.ns``), needed
    for the same reason PAW's ``becsum`` is below: it is a property of the
    *wavefunctions*, so it cannot be rebuilt from the density this is handed,
    and the Hubbard potential is built from it.

    ``david`` is ``diago_david_ndim``, the Davidson subspace multiple
    ``nvecx/nbnd``. It is forwarded because ``nvecx`` is not capped against the
    size of the space: a run asking for many empty bands -- an ultracell basis
    (``PLAN.md`` P88) is the case that found this -- can reach
    ``4 nbnd > npw``, where the subspace is larger than the space it lives in.

    ``kcart`` moves the k-points *after* the plane-wave spheres have been built,
    ``(nk, 3)`` in 1/bohr, through
    :meth:`~defuqumat.scf.driver.Calculation.at_kcart`. It is how a caller asks
    for **one basis shared by the whole k-set** rather than one sphere per
    k-point: build at ``kpoints`` and diagonalise at ``kcart``. Which plane
    waves satisfy ``|k+G|^2 <= ecutwfc`` is a step function of ``k``, so two
    k-points a stencil apart can hold different numbers of them and their
    eigenvalues then carry different basis-set offsets; a difference over such a
    set inherits that step divided by the step size. The effective mass's
    eigenvalue route is the caller (:mod:`defuqumat.response.effmass`), and the
    eigenvalues that come back are those of the frozen basis, which is the
    variational statement the difference needs rather than the best energy at
    each point separately. **The calculation that comes back then has a
    ``system.kpoints`` that is not where its arrays are**, exactly as
    :meth:`~defuqumat.scf.driver.Calculation.at_kcart` warns: occupying from those
    weights, or reading those coordinates, gives the k-points the basis was
    *built* at rather than the ones it was diagonalised at. Where the arrays are
    is ``calculation._kcart``.

    ``field`` and ``field_scale`` are the pair ``SCFResult.magnetic_field`` and
    ``SCFResult.field_scale``, and they are state rather than input for the same
    reason. A fresh :class:`~defuqumat.scf.driver.Calculation` rebuilds the field
    from the *input*'s ``B_field`` / ``constrained_magnetization``, and two
    schemes make that the wrong field: Elk's ``reducebf`` (manual 5.104) exists
    so a symmetry-breaking field can drive the SCF off the unpolarized solution
    and then be multiplied down towards zero -- after ~25 iterations at 0.9 it
    is 7% of its input value and the converged state is very nearly a field-free
    one -- and the fixed-spin-moment scheme drives its field from the moment's
    error, so its converged value is not in any input at all. Re-applying the
    input field to a band structure or a DOS afterwards shifts every eigenvalue
    by a Zeeman term the ground state does not have. **This has no ``pw.x``
    counterpart**: ``reducebf`` is Elk's, and QE's ``i_cons = 3`` field is
    likewise a converged quantity rather than a namelist variable.

    ``calculation`` is a :class:`~defuqumat.scf.driver.Calculation` the caller
    has already built from exactly this ``system`` and ``pseudos``, used in
    place of the one this function would otherwise build. It exists for the
    sum-over-states workflows (``OPEN.md`` Part III, H3), which built one to
    check their refusals *before* paying for the empty states and then threw
    it away while this built the same object again: the whole
    constructor a second time, both G sets, both FFT grids, the symmetry
    search, the local potential and the projector core. One constructor is
    1.53 s, 87 per cent of the call, on P69's one-atom Pt PAW cell. The
    object threaded through is the one this function would have built, so
    nothing downstream of it moves. Because it is already built, the three
    arguments that shape a build have nothing left to decide, and a
    disagreement with it is refused rather than settled one way in silence:
    ``kpoints`` at all (it would move ``system`` to another k-set than the
    calculation's arrays are on), a ``david`` other than the calculation's
    own, and a ``k_batch`` that resolves to a different chunk size from the
    calculation's.

    ``keep_states = False`` says the caller wants the eigenvalues only, and the
    fourth element comes back ``None`` when that lets the solve stream: where
    ``wfc_store`` resolves to ``stream`` through the calculation's memory mode
    (a card in memory mode), each chunk of k-points is solved from scratch and
    its states dropped, so the set is never stacked on the device.
    :func:`fixed_density_bands` passes it.

    ``memory_check`` is :func:`~defuqumat.scf.driver.run_scf`'s: the solve's
    working set is compared with what this process has left before the first
    eigensolver call (:func:`defuqumat.memory.check_step`), warned about by
    default and refused under ``'refuse'``. On a CPU the stacked
    ``(nspin, nk, nbnd, npwx)`` set is the line that decides it when the states
    are kept; a caller that keeps none is always streamed, so its line is one
    chunk.

    ``nbnd_buffer`` asks for **buffer bands**: the solve is of ``nbnd +
    nbnd_buffer`` bands and returns the first ``nbnd``
    (:func:`resolve_nbnd_buffer` has the rule and the clamp, and
    :func:`fixed_density_solve` what is done with it). ``None`` takes
    ``DEFUQUMAT_NBND_BUFFER``, else :data:`NBND_BUFFER_DEFAULT`, which is 0,
    the solve of before, until the 3x3 NbSe2 sweep sets the rule
    (``plans/bands-robustness.md``).

    This is :func:`fixed_density_solve` returning the tuple it always
    returned; the step counts, the edge gap and the residuals are on that
    function's result.
    """
    solved = fixed_density_solve(
        system, pseudos, density, kpoints, nbnd, conv_thr, k_batch, ns, tau,
        becsum, field, field_scale, david, kcart, calculation, keep_states,
        wfc_store, nbnd_buffer=nbnd_buffer, memory_check=memory_check, stacklevel=4)
    return solved.calculation, solved.system, solved.eigenvalues, solved.states


def fixed_density_solve(
    system: System,
    pseudos: tuple[Pseudopotential, ...],
    density: jnp.ndarray,
    kpoints: KPoints | None = None,
    nbnd: int | None = None,
    conv_thr: float = 1.0e-6,
    k_batch: int | None | str = "default",
    ns: jnp.ndarray | None = None,
    tau: jnp.ndarray | None = None,
    becsum: tuple = (),
    field=None,
    field_scale: float | None = None,
    david: int | None = None,
    kcart: np.ndarray | None = None,
    calculation: Calculation | None = None,
    keep_states: bool = True,
    wfc_store: str | None = "default",
    nbnd_buffer: int | str | None = None,
    *,
    second_pass: bool = True,
    progress=None,
    warn: bool = True,
    stacklevel: int = 3,
    memory_check: str | None = None,
) -> "FixedDensitySolve":
    """:func:`fixed_density_states`, with what the solve measured on the result.

    The arguments are :func:`fixed_density_states`'s, and three more:

    * ``second_pass``: a k-point that ends the budget with returned bands
      unsettled is solved again once, with ``max(2 B, B + 8)`` buffers (clamped
      as :func:`resolve_nbnd_buffer` clamps), its steps added to that k-point's
      count. Only with buffer bands in force; ``False`` keeps the first pass
      alone, which is what a sweep over the buffer count reads.
    * ``progress``: a :class:`ProgressLine`, or any callable of ``(spin, rows,
      steps, unsettled)``, called after each chunk of the streamed walk.
    * ``memory_check``: :func:`fixed_density_states`' check of the working set.
    * ``warn``: whether a k-point still unsettled is warned about here, once;
      :func:`~defuqumat.workflows.bands.run_bands` warns once for all its
      blocks instead.

    **With buffer bands the exit is also checked on the residual** where the
    regime has a test against a dense reference (:func:`exit_residual_for`),
    and with none in force the solve is the one of before, line for line: no
    buffer, no residual check, no second pass. The buffer, the check and the
    second pass are one opt-in until the sweep of the 3x3 cell sets the
    default.
    """
    if calculation is not None:
        _require_a_matching_calculation(calculation, kpoints, k_batch, david)
    if kpoints is not None:
        # **``for_spin`` at the boundary, and this is the one that gets missed.**
        # Every ``KPoints`` constructor applies the unpolarized spin degeneracy
        # unconditionally, because a k-set can be built long before it is known
        # which regime will use it; a spinor band holds *one* electron rather
        # than two. So a mesh a caller built with ``KPoints.automatic`` and
        # handed in here carries weights summing to 2 where a ``nspin = 2`` or
        # ``nspin = 4`` run needs 1, and nothing about that looks like an error
        # -- the electron count is still met and the Fermi level simply lands
        # somewhere else. ``denser_grid`` below has always done this for the
        # density of states; doing it here covers every caller that builds its
        # own set (:mod:`defuqumat.response.conductivity`,
        # :func:`~defuqumat.response.velocity.band_velocities`,
        # :mod:`defuqumat.response.effmass`). It is idempotent, so a set that
        # has already been normalised passes through untouched.
        system = eqx.tree_at(
            lambda s: s.kpoints, system, kpoints_for_spin(kpoints, system.nspin)
        )

    if calculation is None:
        calculation = Calculation(system, pseudos, k_batch=k_batch, david=david)
    _warn_if_the_sign_axis_cuts_the_texture(calculation, density)
    if kcart is not None:
        calculation = calculation.at_kcart(jnp.asarray(kcart))
    nbnd = calculation.band_count(nbnd)
    # The buffer goes in here, after the caller's band count is known and
    # before the dials are sized, so the pooled, streamed and whole-set routes
    # all see it. The space is the calculation's whole-set floor, which on a
    # block of a longer path is the whole path's, so every block gets the same
    # count and shares one compilation.
    david = DAVID_NDIM if calculation.david is None else int(calculation.david)
    nbuffer = resolve_nbnd_buffer(nbnd_buffer, nbnd, _solve_space(calculation), david)
    # The dials were sized for the SCF's band count; a solve at more bands is
    # re-checked against the card, and whatever it resolves to is the
    # calculation handed back, so the consumer of the states runs at it too.
    calculation = calculation.for_bands(nbnd + nbuffer)

    # **The memory check, before the potential and the solve** (Phase 2 of
    # ``plans/memory-management.md``), at the route the branches below take: the
    # pooled walk and the stream keep one chunk in flight, and a caller that
    # keeps no states is streamed (below), so only a kept set is stacked.
    pools = current_pools()
    pooled = (pools.size > 1 and not keep_states and kcart is None
              and calculation.system.kpoints.nk >= pools.size)
    store = ("stream" if pooled or not keep_states
             else resolve_wfc_store(wfc_store, calculation.memory_mode))
    from defuqumat.memory import check_step

    check_step(
        calculation,
        f"a fixed-density solve of {nbnd} bands"
        + (f" and {nbuffer} buffer bands" if nbuffer else "") + " on "
        f"{calculation.system.kpoints.nk} k-points"
        + (" keeping the states" if keep_states else ""),
        nbnd=nbnd + nbuffer, wfc_store=store, keep_states=keep_states,
        hint=("Fewer bands (nbnd) or k-points lower it"
              + (", and keep_states=False if the states are not needed"
                 if keep_states else "")
              + (", and wfc_store='stream' (DEFUQUMAT_WFC_STORE=stream) walks "
                 "the k-points one chunk at a time"
                 if store != "stream" else "") + "."),
        memory_check=memory_check, pools=pools if pools.size > 1 else None)

    hamiltonians = fixed_density_hamiltonians(
        calculation, density, ns=ns, tau=tau, becsum=becsum, field=field,
        field_scale=field_scale)
    if nbuffer:
        # the operator's own floor, which a spiral or a frozen basis can set
        # below the calculation's
        nbuffer = resolve_nbnd_buffer(
            nbuffer, nbnd, min(h.space for h in hamiltonians), david, quiet=True)

    # There is no SCF here to tighten the threshold over, so ``setup.f90`` picks
    # one up front from the accuracy of the density the bands are computed in.
    ethr = fixed_density_ethr(conv_thr, calculation.nelec)
    exit_residual = (exit_residual_for(calculation, ethr, hamiltonians)
                     if nbuffer else None)
    # **A caller that wants only the energies, where the store streams, never
    # stacks the states** (``notes/GPU-MEMORY-NEXT.md`` item 1): each chunk's solve is
    # discarded as it returns, which is ``c_bands_nscf``, so the device peak
    # stops following the length of the path or the mesh. ``wfc_store`` is
    # resolved through the calculation's memory mode, as the SCF resolves it;
    # on a CPU that is ``device`` and nothing here changes.
    #
    # **A caller that keeps the states gets them in host memory** on the same
    # route: each chunk's states go into a numpy store as its solve returns, the
    # store a streamed SCF keeps, and the consumers walk it a chunk at a time
    # (``Calculation.density``, the projections) rather than stacking it.
    if pooled:
        # **k-point pools, ``c_bands_nscf`` under ``-nk``**: each pool solves its
        # own rows of the whole set (the layout ``run_scf`` uses, longest
        # first) and the eigenvalues are gathered, so every pool returns the
        # whole set and occupies it alike. Nothing is reduced: a fixed-density
        # solve is independent per k-point, and each row is addressed by its
        # global index on the whole set's tables, so the starting vectors, the
        # sphere and the Davidson cap are the one-pool run's. What is not split
        # -- a caller keeping the states, ``kcart`` (the effective mass's frozen
        # basis), a set with fewer k-points than pools -- is solved whole by
        # every pool: the same answer at the one-pool cost, never one pool's
        # share read as the whole.
        from defuqumat.scf.driver import _k_costs

        nk = calculation.system.kpoints.nk
        layout = pools.layout(nk, costs=_k_costs(calculation))
        rows = np.asarray(layout[pools.rank])
        # One pool prints, its own share.
        if progress is not None and pools.rank == 0:
            if isinstance(progress, ProgressLine):
                progress.total = len(hamiltonians) * len(rows)
        else:
            progress = None
        local = solve_hamiltonians(
            calculation, hamiltonians, nbnd, ethr, nbuffer=nbuffer,
            exit_residual=exit_residual, keep_states=False, rows=rows,
            progress=progress, second_pass=second_pass)
        # gloo makes its context at the first collective, and a pool that
        # arrives late makes it fail (``Pools.barrier``).
        pools.barrier("fixed_density_states")
        shape = local.steps.shape
        blank = np.full(shape, np.nan)
        eigenvalues, steps, notcnv, edge, residual, again = pools.gather_k(
            (local.eigenvalues, local.steps, local.unsettled,
             blank if local.edge_gap is None else local.edge_gap,
             blank if local.residual is None else local.residual,
             np.zeros(shape, bool) if local.second_pass is None else local.second_pass),
            nk, axis=1, layout=layout)
        solved = FixedDensitySolve(
            calculation=calculation, system=system,
            eigenvalues=np.asarray(eigenvalues), states=None,
            steps=np.asarray(steps), unsettled=np.asarray(notcnv),
            edge_gap=None if local.edge_gap is None else np.asarray(edge),
            residual=None if local.residual is None else np.asarray(residual),
            second_pass=None if local.second_pass is None else np.asarray(again),
            nbnd_buffer=nbuffer, ethr=ethr, conv_thr=float(conv_thr), nbnd=nbnd)
        if warn:
            solved.warn(stacklevel=stacklevel)
        return solved
    # **A caller that keeps no states is streamed whatever the store says.** The
    # store is where kept states live, and here none are kept, so the platform
    # preset has nothing to decide: on a CPU it says ``device``, and keying the
    # route on it stacked ``(nspin, nk, nbnd, npwx)`` states that the caller then
    # dropped. That is what killed a 181-point path of a 27-atom NbSe2 cell at
    # 32 GB (``notes/HANDOFF-nbse2-3x3-bands.local.md``, MaxRSS 33.5 GB, about
    # 181 x 140 x 88k x 16 B). ``c_bands_nscf`` never holds more than one
    # k-point's states either. With ``k_batch = None`` the walk is one chunk of
    # the whole set, so speed mode solves exactly as before.
    stream = (not keep_states
              or resolve_wfc_store(wfc_store, calculation.memory_mode) == "stream")
    solved = solve_hamiltonians(
        calculation, hamiltonians, nbnd, ethr, nbuffer=nbuffer,
        exit_residual=exit_residual, keep_states=keep_states, stream=stream,
        progress=progress, second_pass=second_pass)
    solved = dataclasses.replace(solved, system=system, conv_thr=float(conv_thr))
    if warn:
        solved.warn(stacklevel=stacklevel)
    return solved


#: When the signed projection of a gradient-corrected noncollinear run is a jump
#: rather than a node: a moment larger than ``SIGN_CUT_MOMENT`` of the density's
#: largest, pointing within ``SIGN_CUT_ANGLE`` (as ``|m . ux| / |m|``) of
#: perpendicular to the fixed axis.
SIGN_CUT_MOMENT, SIGN_CUT_ANGLE = 0.1, 0.1


def fixed_density_hamiltonians(calculation, density, *, ns=None, tau=None,
                               becsum: tuple = (), field=None,
                               field_scale: float | None = None) -> tuple:
    """The Kohn-Sham Hamiltonians of ``calculation`` at a fixed ``density``.

    One per spin channel, as :meth:`~defuqumat.scf.driver.Calculation.hamiltonian`
    returns them. This is the step of :func:`fixed_density_states` before the
    diagonalisation, with its refusals, kept as a function of its own so that a
    consumer which never diagonalises (the kernel polynomial method,
    :mod:`defuqumat.kpm`) builds exactly the operator an NSCF solves.
    """
    if calculation.is_paw and not becsum:
        # A PAW Hamiltonian's nonlocal coefficients are D^(0) + int V Q + ddd_paw,
        # and only the first two can be rebuilt from the density: ddd_paw comes
        # from ``becsum``, which is a property of the *wavefunctions* and is not
        # recoverable from the density this function is handed. Building the
        # Hamiltonian without it converges perfectly well and gives eigenvalues
        # that are wrong by tenths of an eV -- the failure mode this codebase
        # refuses rather than risks. ``SCFResult.becsum`` carries it, so passing
        # it is the fix, and the refusal now only catches *not* passing it.
        raise NotImplementedError(
            "a fixed-density run with a PAW pseudopotential needs the converged "
            "becsum as well as the density: pass becsum = scf_result.becsum. It "
            "cannot be rebuilt from the density, and leaving it out is wrong by "
            "tenths of an eV"
        )

    hubbard_terms = None
    if calculation.is_hubbard:
        if ns is None:
            raise ValueError(
                "a fixed-density run with a Hubbard U needs the converged "
                "occupation matrix as well as the density: pass ns = "
                "scf_result.ns. It cannot be rebuilt from the density, and "
                "leaving the term out gives eigenvalues that look plausible "
                "and are wrong by the whole Hubbard shift"
            )
        _, _, hubbard_terms = calculation.hubbard_terms(jnp.asarray(ns))

    if calculation.functional.is_meta and tau is None:
        # The same argument the PAW branch above makes, for the same kind of
        # quantity. ``tau`` is a property of the *occupied states over the whole
        # Brillouin zone* and this function is handed a k-set that is usually a
        # different one -- a band path has no occupations at all. It cannot be
        # rebuilt here and leaving it out is not an approximation but a
        # different functional.
        raise NotImplementedError(
            f"a fixed-density run under {calculation.functional.name} needs the "
            "converged kinetic energy density as well as the density: pass "
            "tau = scf_result.tau. It is a property of the occupied states over "
            "the whole zone and cannot be rebuilt from a band path"
        )
    if calculation.magnetic_field is not None and field is None:
        # The same argument as ``becsum`` and ``ns``, one field along: what the
        # run converged under is not what the input asked for. It is refused
        # rather than approximated because the difference is a rigid Zeeman
        # shift of every eigenvalue, which looks exactly like a band structure.
        raise ValueError(
            "a fixed-density run of a calculation with a magnetic field or a "
            "constrained moment needs the field the SCF ended with: pass "
            "field = scf_result.magnetic_field and field_scale = "
            "scf_result.field_scale. Rebuilding it from the input re-applies a "
            "field that reducebf or the fixed-spin-moment scheme had already "
            "changed, which shifts every eigenvalue and still looks like a band "
            "structure"
        )
    potential = calculation.potential(
        density,
        1.0 if field_scale is None else float(field_scale),
        field,
        tau=tau,
    )
    _, ddd_paw = (
        calculation.onecenter(becsum, None if tau is None else potential.meta_c)
        if becsum else (None, None)
    )
    hamiltonians = calculation.hamiltonian(potential.v_scf, ddd_paw, hubbard_terms)
    return hamiltonians


def _warn_if_the_sign_axis_cuts_the_texture(calculation, density) -> None:
    """A fixed gradient axis, and a density whose moment turns through it.

    With every starting moment parallel, a gradient-corrected noncollinear run
    resolves the density as ``(n +- s |m|)/2`` with ``s`` the sign of ``m`` along
    that axis (``compute_ux``, :func:`~defuqumat.scf.potential.fixed_quantization_axis`),
    which keeps up as up across the node of a collinear magnet. The same rule on
    a texture that turns -- a commensurate spiral unfolded onto a supercell, a
    rotated helix -- flips ``s`` wherever the moment passes perpendicular to the
    axis while ``|m|`` is large, and the resolved spin density jumps there. The
    run converges and the gradient correction is simply another one: on the
    nickel-iodine chain of ``PLAN.md`` P123 it put the supercell's potential
    0.83 Ry from the spiral's at the same density, and its first-order
    spin-orbit energy a factor of 33 away. Starting the moments along the
    texture removes the axis, and the run takes ``|m|`` as the spiral does.
    Warned rather than refused because it is ``pw.x``'s own rule and a start
    that is parallel and a density that is not can be what was meant.
    """
    axis = getattr(calculation, "quantization_axis", None)
    if axis is None or not calculation.functional.is_gradient:
        return
    density = np.asarray(density)
    if density.ndim != 4 or density.shape[0] != 4:
        return
    moment = density[1:]
    size = np.sqrt(np.sum(moment**2, axis=0))
    largest = float(np.max(size))
    if largest <= 0.0:
        return
    along = np.abs(np.tensordot(np.asarray(axis, dtype=float), moment, axes=(0, 0)))
    cut = (size > SIGN_CUT_MOMENT * largest) & (along < SIGN_CUT_ANGLE * size)
    if np.any(cut):
        warnings.warn(
            "this gradient-corrected noncollinear run takes the sign of the "
            f"magnetization along a fixed axis {tuple(np.round(axis, 6))} "
            "(every starting moment is parallel, pw.x's lsign), and the density "
            f"it is handed turns through perpendicular to that axis at "
            f"{int(np.sum(cut))} grid points where the moment is over "
            f"{SIGN_CUT_MOMENT:g} of its largest: the resolved spin density jumps "
            "there, so the gradient correction is not the one this texture has. "
            "Start the moments along the texture (angle1/angle2 per species, or "
            "a STARTING_MOMENTS card) and the run takes |m| instead",
            stacklevel=3,
        )


def _require_a_matching_calculation(calculation, kpoints, k_batch, david) -> None:
    """Refuse a threaded ``calculation`` that the other arguments contradict.

    Each of the three would have shaped the build this replaces, so each is
    either redundant with the calculation or in conflict with it, and a
    conflict has no right answer to pick silently. ``kpoints`` is refused
    outright rather than compared: the calculation's plane-wave spheres,
    ``|k+G|^2`` and ``vkb(k)`` are already on its own k-set, and moving it is
    :meth:`~defuqumat.scf.driver.Calculation.at_kpoints`'s job, which the caller
    can do before handing it over.
    """
    if kpoints is not None:
        raise ValueError(
            "fixed_density_states was given both a calculation and kpoints: the "
            "calculation's plane-wave spheres and projectors are already built "
            "on its own k-set. Build it on the k-set wanted, or move it there "
            "with Calculation.at_kpoints, and pass kpoints = None"
        )
    # Compared as the eigensolver will read them, so that ``david = 4`` beside a
    # calculation built at ``None`` -- which *is* 4 -- is agreement.
    built_at = DAVID_NDIM if calculation.david is None else int(calculation.david)
    if david is not None and int(david) != built_at:
        raise ValueError(
            f"fixed_density_states was given david = {david} with a calculation "
            f"built at david = {built_at}: the Davidson subspace is "
            "fixed when the calculation is built, so pass david = None or build "
            "the calculation with the value wanted"
        )
    # ``"default"`` defers to the calculation: it says nothing about the chunk,
    # and resolving it through the platform's preset would refuse a speed-mode
    # calculation on a card (built at ``None``) handed over by its own caller.
    explicit = not (isinstance(k_batch, str) and k_batch == "default")
    if explicit and resolve_k_batch(k_batch) != calculation.k_batch:
        raise ValueError(
            f"fixed_density_states was given k_batch = {k_batch!r} with a "
            f"calculation built at k_batch = {calculation.k_batch!r}: the chunk "
            "size is fixed when the calculation is built, so pass the same "
            "k_batch to both"
        )


def _say_what_did_not_converge(steps, notcnv, ethr, conv_thr, nbnd, *,
                               residual=None, nbnd_buffer=None, second_pass=None,
                               stacklevel: int = 3) -> None:
    """Warn when the eigensolver ran out of iterations. Nothing used to.

    **The solver has always counted this and nothing has ever read it.** A
    fixed-density solve has no schedule behind it -- unlike an SCF, where an
    early iteration is *meant* to be loose and ``ethr`` tightens as the density
    settles -- so a k-point that exhausts its budget here is simply not solved,
    and its wavefunctions go into whatever asked for them.

    That is the quiet kind of wrong. Measured on a 1H-NbSe2 monolayer at the
    ``ethr = 4e-9`` that ``conv_thr = 1e-6`` produces: **seven of ten k-points
    hit the 100-step budget** with one to six bands unsettled, one of them
    degraded until its overlap lost positivity, and the tunnelling weight built
    on top of them looked entirely plausible. Loosening ``ethr`` by two decades
    converged every k-point in 15 to 35 steps and was 3.7x faster.

    So the message names the number of k-points, the worst band count, and
    the knobs. **The advice is the buffer, not ``conv_thr``.** It used to say
    to loosen ``conv_thr``, and that makes the test pass sooner without curing
    the stall: against a dense ``eigh`` on the same monolayer at ``ecutwfc =
    40`` a block of 24 bands that ends inside a flat cluster of states stops at
    the budget at K at both ``conv_thr`` 1e-6 and 1e-10, and with 8 buffer
    bands and the residual check it settles at both in 29 to 33 steps
    (``notes/bands-buffer/acceptance.py``). A solve that reports itself
    converged at a loose threshold can still be wrong by 10 ``ethr``: 4e-8 Ry
    at Gamma with 4 buffers and no check, at ``ethr = 4e-9``.

    ``residual``, ``nbnd_buffer`` and ``second_pass`` are the solve's own
    report (:class:`FixedDensitySolve`): the largest residual norm, the buffer
    in force and which k-points were solved again; each is named when given.
    The topology sources' fixed-density solve reports through here too
    (audit 2026-11-20b #23), with ``stacklevel`` pointing past its own frame.
    """
    unsettled = np.asarray(notcnv)
    if not unsettled.size or not (unsettled > 0).any():
        return
    stalled = int((unsettled > 0).sum())
    total = int(unsettled.size)
    worst = int(unsettled.max())
    taken = np.asarray(steps)
    measured = ""
    if residual is not None:
        largest = np.asarray(residual)[unsettled > 0]
        if largest.size and np.isfinite(largest).any():
            measured = (f" The largest residual |(H - eS)psi| of an unsettled "
                        f"k-point is {float(np.nanmax(largest)):.1e} Ry.")
    if nbnd_buffer:
        again = (" after a second pass with a larger buffer"
                 if second_pass is not None and np.asarray(second_pass).any() else "")
        advice = (
            f" {nbnd_buffer} buffer bands were solved above them{again}; a larger "
            "nbnd_buffer moves the edge of the block further from the bands "
            "returned, and is what cures a block that ends inside a dense set "
            "of bands.")
    else:
        advice = (
            " The usual cause is a block that ends inside a dense set of bands, "
            "whose top bands then converge slowly: ask for buffer bands, solved "
            "with the block and dropped (nbnd_buffer = 8, or 'auto' for "
            "max(8, nbnd // 4), or DEFUQUMAT_NBND_BUFFER). Loosening conv_thr "
            "is not the cure: the test on the change of an eigenvalue then "
            "passes sooner, and a band can still be wrong by more than ethr.")
    warnings.warn(
        f"the fixed-density solve did not converge at {stalled} of {total} "
        f"k-points ({_unsettled_points(unsettled)}): up to {worst} of {nbnd} "
        f"bands are unsettled and the worst k-point took {int(taken.max())} "
        f"Davidson steps (the default budget is {MAX_ITERATIONS}), at ethr = "
        f"{ethr:.1e} (from conv_thr = {conv_thr:.1e}). There is no later iteration to fix "
        "this -- the density is fixed -- so these wavefunctions are what every "
        "quantity built on them will use." + measured + advice,
        stacklevel=stacklevel,
    )


def _unsettled_points(unsettled: np.ndarray) -> str:
    """The k-points a solve left bands unsettled at, for a warning.

    ``unsettled`` is the solver's ``notcnv``, ``(nspin, nk)`` or ``(nk,)``; the
    k index is its last axis, and the first eight are named.
    """
    named = np.unique(np.argwhere(np.asarray(unsettled) > 0)[:, -1]).tolist()
    more = " ..." if len(named) > 8 else ""
    return f"k-point indices {named[:8]}{more}"


#: How much of a derived k-set's per-k tables memory mode builds at once,
#: bytes: a band path longer than this is walked a block at a time
#: (:func:`kset_blocks`).
KSET_BLOCK_BYTES = 64 * 2**20


def _per_k_table_bytes(calculation) -> float:
    """What ``calculation`` keeps on the device per k-point, bytes.

    The arrays with a k index that ``at_kpoints`` rebuilds for a new k-set: the
    sphere and its box and stick indices, ``|k+G|^2``, the projector core, and
    where they exist the gamma trick's ``-(k+G)`` index, a meta-GGA's ``k+G``
    and DFT+U's ``wfcU``.
    """
    arrays = [
        calculation.basis.planewaves.indices, calculation.basis.planewaves.mask,
        calculation.kinetic, calculation.fft_index,
        None if calculation.sticks is None else calculation.sticks.columns,
        None if calculation.sticks is None else calculation.sticks.index,
        calculation.projector_core.columns, calculation.projector_core.kg,
        calculation.fft_index_minus, calculation.kplusg,
        getattr(calculation, "wfcU", None) if calculation.is_hubbard else None,
    ]
    total = sum(int(np.prod(a.shape)) * a.dtype.itemsize
                for a in arrays if a is not None)
    return total / max(1, calculation.system.kpoints.nk)


def kset_blocks(calculation, kpoints):
    """``(blocks, widths)`` to walk a derived k-set a block at a time, or ``None``.

    **A long derived k-set is built a block at a time in memory mode**
    (``notes/GPU-MEMORY-NEXT.md`` item 6). A band path moved onto with ``at_kpoints``
    holds every point's per-k tables on the device while its solve walks the
    points in chunks: 1.65 MB per point on the NbSe2 monolayer, 1.4 GB on an
    800-point path. In memory mode, on any platform, where the tables would pass
    :data:`KSET_BLOCK_BYTES`, the set is cut into blocks of
    :func:`~defuqumat.batching.k_chunks` (the last padded with repeats), each is
    its own ``at_kpoints``, and ``widths`` -- ``(npwx, nsticks, npw_min)`` over
    the whole set -- gives every block one shape, so they share one compilation.
    ``None`` walks the set whole: in speed mode, for a spiral (which
    ``at_kpoints`` refuses) and for a set that fits.
    """
    from defuqumat.basis.planewaves import sphere_widths
    from defuqumat.batching import k_chunks

    if calculation is None or kpoints is None or calculation.spiral:
        return None
    # **Keyed on the memory mode, not on the store.** A band path keeps no
    # states, so where kept states would live has nothing to say about it; the
    # store was standing in for the mode, and it is ``device`` on a CPU, which
    # left a CPU in memory mode holding every point's tables: 3 to 5 GB of a
    # 181-point path on the 27-atom NbSe2 cell, beside the solve (second read
    # of ``plans/memory-management.md``, finding 2). On a card the two keys
    # agree, memory mode streams and speed mode does not, so nothing moves there.
    if resolve_memory_mode(calculation.memory_mode) != "memory":
        return None
    batch = max(1, calculation.k_batch or 1)
    per_k = max(1.0, _per_k_table_bytes(calculation))
    block = batch * max(1, int(KSET_BLOCK_BYTES // (per_k * batch)))
    if block >= kpoints.nk:
        return None
    system = calculation.system
    widths = sphere_widths(calculation.basis.smooth, kpoints, system.cell,
                           system.ecutwfc)
    return list(k_chunks(kpoints.nk, block)), widths


def threaded_calculation(calculation, system, kpoints, k_batch):
    """``(calculation, system, kpoints, k_batch)`` for a workflow handed a calculation.

    A workflow that is given the caller's own :class:`~defuqumat.scf.driver.
    Calculation` moves it to the k-set it needs with ``at_kpoints`` -- which
    shares every k-independent array, the augmentation table and the PAW
    tables among them, and follows the caller's memory mode -- instead of
    building a second one beside it (``notes/GPU-MEMORY-NEXT.md`` item 20). What
    comes back is ready for :func:`fixed_density_states`: ``kpoints = None``,
    the moved calculation's own system and chunk size. A spin spiral cannot be
    moved to another k-set that way, and a calculation of ``None`` is left to
    be built as before; both come back unthreaded.
    """
    if calculation is None:
        return None, system, kpoints, k_batch
    if kpoints is not None:
        if calculation.spiral:
            return None, system, kpoints, k_batch
        calculation = calculation.at_kpoints(kpoints_for_spin(kpoints, system.nspin))
    return calculation, calculation.system, None, calculation.k_batch


def spiral_path_calculation(calculation, system, pseudos, kpoints, k_batch, density):
    """The :class:`~defuqumat.scf.driver.Calculation` of a symmetrised spiral on a band path.

    A spin spiral run with symmetry refuses an explicit k-list, since the list
    cannot be checked to be the wedge of the spin space group
    (``_require_a_spiral_wedge``), and a spiral cannot be moved to another
    k-set with ``at_kpoints``. A band path is never reduced and nothing on it
    is group-averaged (the density, ``ns`` and ``becsum`` are the SCF's, held
    fixed), so the path is solved under ``nosym``, where the Hamiltonian at
    the SCF's density is the same operator. The one thing ``nosym`` moves is
    the FFT box: the group's fractional translations set its divisibility
    (``basis/builder.py:_fft_factors``), so a box that changes is refused by
    name, since the SCF's density does not live on it.

    Returns ``None`` where this does not apply: no ``kpoints``, a run that is
    not a spiral or is already ``nosym``, a spiral whose spin space group is
    the identity (nothing is refused there), or an automatic grid (which the
    wedge check reads as it is). With neither ``kpoints`` nor ``calculation``
    an explicit list on ``system`` is the path, which is what a
    ``calculation = 'bands'`` input carries. ``calculation`` is the SCF's, if
    given, and its two boxes are the reference; otherwise the density's shape
    is, for the dense box alone.
    """
    import dataclasses

    if kpoints is None and calculation is None and system.kpoints.grid is None:
        kpoints = system.kpoints
    if (kpoints is None or kpoints.grid is not None or not system.spiral
            or system.nosym):
        return None
    # Only where the spin space group is in use, which is where the wedge check
    # refuses the list: a spiral whose group is the identity is built on the
    # path as it is, with the crystal's box, and ``nosym`` would move a box
    # that the fractional translations of the crystal's own group sized.
    in_use = (calculation.use_symmetry if calculation is not None
              else system.symmetry_group().nsym > 1)
    if not in_use:
        return None
    path = dataclasses.replace(system, nosym=True)
    path = eqx.tree_at(lambda s: s.kpoints, path,
                       kpoints_for_spin(kpoints, system.nspin))
    built = Calculation(path, pseudos, k_batch=k_batch)
    if calculation is not None:
        what = "FFT boxes (dense, smooth)"
        grids = (tuple(built.basis.dense.grid), tuple(built.basis.smooth.grid))
        wanted = (tuple(calculation.basis.dense.grid),
                  tuple(calculation.basis.smooth.grid))
    else:
        what = "dense FFT box"
        grids = tuple(built.basis.dense.grid)
        wanted = tuple(np.shape(density)[-3:])
    if grids != wanted:
        raise NotImplementedError(
            "a band path of a spin spiral run with symmetry is solved under "
            f"nosym, and nosym gives this cell the {what} {grids} against "
            f"the SCF's {wanted}: the fractional translations of the group set "
            "the divisibility of the box, and the SCF's density is not on the "
            "new one. Run the SCF with nosym = .true."
        )
    return built


def fixed_density_bands(*args, **kwargs):
    """:func:`fixed_density_states` without the wavefunctions.

    The wavefunctions are ``(nspin, nk, nbnd, npwx)`` complex -- the largest
    array a run holds -- so the caller that does not need them says so by
    calling this, and the buffer is free as soon as this returns.
    """
    kwargs.setdefault("keep_states", False)
    calculation, system, eigenvalues, _ = fixed_density_states(*args, **kwargs)
    return calculation, system, eigenvalues


def run_nscf(
    system: System,
    pseudos: tuple[Pseudopotential, ...],
    density: jnp.ndarray,
    kpoints: KPoints | None = None,
    nbnd: int | None = None,
    conv_thr: float = 1.0e-6,
    k_batch: int | None | str = "default",
    ns: jnp.ndarray | None = None,
    tau: jnp.ndarray | None = None,
    becsum: tuple = (),
    field=None,
    field_scale: float | None = None,
    calculation: Calculation | None = None,
    memory_check: str | None = None,
    nbnd_buffer: int | str | None = None,
    verbose: bool = False,
) -> NSCFResult:
    """A full NSCF run: diagonalise, then occupy by the system's own scheme.

    ``system.occupations`` decides how -- fixed, smeared or tetrahedron -- so an
    input asking for ``occupations='tetrahedra'`` gets a tetrahedron Fermi level
    here exactly as it would from an SCF run, which is what makes the DOS of a
    metal consistent with the calculation that produced its density.

    ``calculation`` is the SCF's own, moved to ``kpoints`` rather than a second
    one built beside it (:func:`threaded_calculation`). ``memory_check`` is
    :func:`fixed_density_states`'.

    ``nbnd_buffer`` is :func:`fixed_density_states`'s buffer bands, and the
    result carries what the solve measured (``davidson_iterations``,
    ``davidson_unconverged``, ``nbnd_buffer``, ``edge_gap``, ``converged``).
    ``verbose`` prints ``pw.x``'s "Computing kpt #" line per chunk of the
    streamed solve and its closing ``ethr`` line.
    """
    calculation, system, kpoints, k_batch = threaded_calculation(
        calculation, system, kpoints, k_batch)
    nk = (kpoints if kpoints is not None else system.kpoints).nk
    progress = None
    if verbose:
        progress = ProgressLine((2 if system.nspin == 2 else 1) * nk)
    solved = fixed_density_solve(
        system, pseudos, density, kpoints, nbnd, conv_thr, k_batch, ns, tau,
        becsum, field, field_scale, calculation=calculation, keep_states=False,
        nbnd_buffer=nbnd_buffer, progress=progress,
        memory_check=memory_check)
    if progress is not None:
        progress.summary(solved.ethr, solved.steps)
    calculation, system, eigenvalues = (solved.calculation, solved.system,
                                        solved.eigenvalues)
    wg, levels = calculation.occupations(jnp.asarray(eigenvalues))
    nspin = calculation.nspin
    return NSCFResult(
        kpoints=system.kpoints,
        eigenvalues=eigenvalues if nspin == 2 else eigenvalues[0],
        occupations=np.asarray(wg if nspin == 2 else wg[0]),
        fermi_energy=levels.get("fermi_energy"),
        homo=levels.get("homo"),
        lumo=levels.get("lumo"),
        nspin=nspin,
        fermi_energy_up=levels.get("fermi_energy_up"),
        fermi_energy_down=levels.get("fermi_energy_down"),
        ethr=fixed_density_ethr(conv_thr, calculation.nelec),
        **result_report(solved, nspin),
    )


def result_report(solved: FixedDensitySolve, nspin: int) -> dict:
    """The four report fields of a result, the channel axis squeezed unless ``nspin = 2``."""
    def squeeze(a):
        if a is None:
            return None
        a = np.asarray(a)
        return a if nspin == 2 else a[0]

    return dict(davidson_iterations=squeeze(solved.steps),
                davidson_unconverged=squeeze(solved.unsettled),
                nbnd_buffer=int(solved.nbnd_buffer),
                edge_gap=squeeze(solved.edge_gap))


def denser_grid(
    system: System,
    grid: tuple[int, int, int],
    shift: tuple[int, int, int] | None = None,
    cell: Cell | None = None,
    rotations: np.ndarray | None = None,
) -> KPoints:
    """The same crystal's irreducible wedge on a finer Monkhorst-Pack grid.

    Convenience for "SCF on the input's grid, DOS on a denser one": the symmetry
    used to reduce it must be the crystal's, so it is taken from the system
    rather than rediscovered, and the shift defaults to the input's own.

    The weights go through :func:`defuqumat.system.kpoints.for_spin`, because
    every constructor applies the spin degeneracy unconditionally and an LSDA
    run wants it halved. Skipping that step counts every electron twice on the
    denser grid, which does not fail -- it moves the Fermi level and integrates
    to the right electron count at the wrong energy.

    **The symmetry is the run's, not the crystal's**, and that is a different
    thing three ways. This used to call ``find_symmetries`` and reduce with
    whatever the lattice and the basis allow, which reduces a grid the SCF ran
    unreduced:

    * ``nosym`` means ``nsym = 1`` (``setup.f90``), and a **spin spiral
      reduces with its spin space group** (P155), not with the crystal's
      operations, which are not the spiral's: reducing with them would fold
      k-points the run deliberately kept apart;
    * a **magnetic** noncollinear run has the smaller group
      ``magnetic_symmetries`` returns, the magnetization being an axial vector,
      and has no ``-k = k``: ``time_reversal`` is off (``magnetic_sym`` in
      ``setup.f90``);
    * ``noinv`` turns time reversal off on its own.

    These are the four lines of :meth:`defuqumat.system.builder.System.
    _recelled_kpoints`, and they are duplicated rather than shared because that
    method rebuilds *this* system's grid where this builds a denser one. An
    explicit ``rotations`` keeps its own meaning: the caller owns it, and it is
    used as given.
    """
    cell = cell if cell is not None else system.cell
    own_rotations, time_reversal, t_rev = grid_symmetry(system)
    if rotations is None:
        rotations = own_rotations
    else:
        # An explicit ``rotations`` keeps its own meaning: the caller owns it,
        # and it carries no ``t_rev`` of its own.
        t_rev = None
    if shift is None:
        shift = system.kpoints.shift or (0, 0, 0)
    return kpoints_for_spin(
        KPoints.automatic(
            tuple(int(n) for n in grid),
            tuple(int(s) for s in shift),
            cell,
            precision=system.kpoints.precision,
            rotations=rotations,
            time_reversal=time_reversal,
            t_rev=t_rev,
        ),
        system.nspin,
    )


def grid_symmetry(system: System):
    """``(rotations, time_reversal, t_rev)`` a denser grid of *this run* is reduced with.

    The four lines above, factored out for the one caller that needs them
    twice: :func:`~defuqumat.workflows.nesting.run_nesting` reduces a grid with
    :func:`denser_grid` and then has to **unfold** it again with
    :func:`~defuqumat.system.kpoints.grid_equivalence`, which walks the same
    orbits. If the two disagree about the group, every point of the complete
    grid is mapped to the wrong representative and nothing raises -- the
    eigenvalues are simply somebody else's. That is the P28a family of bug and
    the reason this is one function rather than two copies.

    ``rotations`` is ``None`` for a ``nosym`` run, which is what ``KPoints.
    automatic`` reads as "return the complete grid".

    The rule itself is :meth:`~defuqumat.system.builder.System.grid_symmetry`,
    because the *tetrahedra* need the same triple and are built from
    :class:`~defuqumat.scf.driver.Calculation` as well as from here, which cannot
    import a workflow.
    """
    return system.grid_symmetry()
