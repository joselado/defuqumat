"""One object with bound methods, so that a script is what it computes.

The functional API underneath -- ``run_scf(system, pseudos, ...)``,
``dielectric_tensor(calculation, wavefunctions, eigenvalues, density, becsum)``
-- mirrors ``pw.x``'s own variable structure, and it stays. What it costs the
reader is that the *state* linking one calculation to the next is threaded by
hand:

.. code-block:: python

    pwin = read_pw_input("scf.in")
    system = build_system(pwin)
    pseudos = tuple(read_upf(pseudo_dir / s.pseudo_file)
                    for s in system.structure.species)
    result = run_scf(system, pseudos)
    calculation = Calculation(system, pseudos)
    bands = run_bands(system, pseudos, result.density, kpoints=path,
                      becsum=result.becsum)
    eps = dielectric_tensor(calculation, result.wavefunctions,
                            result.eigenvalues, result.density, result.becsum)

against

.. code-block:: python

    calc = Calculator.from_file("scf.in")
    bands = calc.get_bands(kpoints=path)
    eps = calc.get_dielectric_tensor()

**Brevity is the smaller half of the reason.** The state being threaded is not
one array but four -- ``density``, ``becsum``, ``ns`` and ``tau`` -- and which
of them are *load-bearing* depends on the run: ``ns`` under a Hubbard ``U``,
``tau`` under a meta-GGA, ``becsum`` for a PAW dataset. None can be rebuilt
from the density, so "passed the density, forgot the ``becsum``" is a thing a
hand-threaded call can be.

It is worth being exact about what that costs, because the package is already
careful here: ``fixed_density_bands`` and ``dielectric_tensor`` **refuse** a
PAW run whose ``becsum`` is missing, and ``run_nscf`` refuses a Hubbard run
without ``ns`` and a meta-GGA without ``tau``. So the failure is a stopped run
and a puzzle rather than a wrong number -- the refusals hold, as they are meant
to. What the facade removes is the puzzle: every response entry point takes the
same ``(calculation, wavefunctions, eigenvalues, density, becsum)`` prefix,
which is precisely the tuple :class:`~defuqumat.scf.driver.SCFResult` already
carries, so unpacking the cached result is something no caller should have to
get right twice.

Three rules keep it honest, and they are the design:

* **Nothing mutates.** :meth:`Calculator.with_cell`, :meth:`with_positions` and
  :meth:`with_spin` return a *new* calculator with an empty cache, seeded
  through P23's continuation where that applies. pyqula's ``h.add_swave(...)``
  is safe there because nothing expensive is cached on ``h``; here a mutated
  cell under a cached ``SCFResult`` would hand back the previous geometry's
  dielectric tensor.
* **The implicit SCF says so.** A method that needs a ground state and finds no
  cache runs one and prints a line to stderr first. :meth:`get_scf` is the
  explicit path and is the same code, so there is one behaviour rather than
  two, and :attr:`scf_result` looks at the cache without triggering anything.
* **Refusals pass through untouched.** Nothing here catches an exception. The
  package's contract is that a run which starts is a run whose physics is
  there, and the refusals are what make that promise legible -- a facade that
  swallowed them would be a facade that broke it.

The state lives here rather than on :class:`~defuqumat.system.builder.System`
for two reasons, the second decisive. ``System`` is an ``equinox.Module``
crossing ``jit``/``grad`` boundaries, so a ``pseudos`` field would change the
pytree every compiled path sees and a cached result cannot live on a frozen
module at all. And ``System`` does not *have* the pseudopotentials: a
``system.get_bands()`` would need them as an argument, which is the API this
module exists to shorten. The unit that can compute is ``system + pseudos``,
which is exactly what :class:`~defuqumat.scf.driver.Calculation` already takes.
"""

from __future__ import annotations

import dataclasses
import inspect
import sys
import warnings
from pathlib import Path

import numpy as np

from defuqumat.pseudo.average import datasets_for_run
from defuqumat.pseudo.upf import Pseudopotential, read_upf
from defuqumat.scf.driver import (Calculation, SCF_CHECKPOINT, SCFResult,
                                run_scf)
from defuqumat.system.builder import System, build_system
from defuqumat.system.kpoints import for_spin, labelled_path, resolve_kpoints

__all__ = ["Calculator", "SHARED_OPTIONS", "SCF_ONLY_OPTIONS",
           "UNKEYED_OPTIONS", "electrons_defaults"]


#: Options a :class:`Calculator` accepts once, at construction, and forwards to
#: every method whose entry point names them. They are the knobs that describe
#: *this calculator* rather than one quantity computed with it: how many bands,
#: how tightly to converge, how many k-points in flight, which eigensolver.
#:
#: The filtering is by *named parameter*, never by a ``**kwargs`` catch-all --
#: :func:`~defuqumat.response.electrostriction.electrostriction` has one, and it
#: forwards to the Sternheimer solvers, which have no ``nbnd``.
SHARED_OPTIONS = frozenset({
    "nbnd",
    "conv_thr",
    "k_batch",
    # 'single' or 'mixed' runs the band side of the SCF in float32
    # (``Calculation``'s ``band_precision``); a setup option, as ``k_batch`` is.
    "band_precision",
    # Where the wavefunction store lives between the points that read it, the
    # placement counterpart of ``k_batch``'s flight dial. Only ``run_scf`` names
    # it, so the forwarding reaches that and nothing else -- which is the whole
    # reason the filtering is by named parameter.
    "wfc_store",
    "diagonalization",
    "david",
    "diago_full_acc",
    "mixing_mode",
    "mixing_beta",
    # This code's own knob rather than a `pw.x` variable: a separate step length
    # for the magnetization, VASP's ``AMIX_MAG``. It is SCF-only for the same
    # reason ``mixing_beta`` is, and it is here so that a calculator can reach it
    # at all -- an option `run_scf` takes and `SHARED_OPTIONS` does not name is
    # one the facade silently drops.
    "mixing_beta_mag",
    # The inner product the Anderson fit is taken in, 'rho_ddot' (the default,
    # ``pw.x``'s) or 'flat'; this code's own knob, named here so that a
    # calculator can pin it (``PLAN.md`` P146).
    "mixing_fit",
    # An extra stop condition on the change of ``becsum``, the PAW one-centre
    # half that ``conv_thr`` does not see (``run_scf``); this code's own knob.
    "becsum_conv_thr",
    # The per-atom turn of Stage 6d (``run_scf``'s ``turn_sites`` and its six
    # settings, :mod:`defuqumat.scf.site_turn`); this code's own knobs, off by
    # default, SCF-only for the reason ``becsum_conv_thr`` is.
    "turn_sites",
    "site_torque_conv_thr",
    "site_turn_trust",
    "site_turn_start",
    "site_moment_min",
    "site_turn_width",
    "site_turn_history",
    # The gap in Ry below which two bands are one level, wherever a quantity
    # is built on 1/gap or on which bands form a block (the Kubo curvature,
    # the optical conductivity, the shift current and SHG, the transport
    # channel basis, the ultracell's cut, the SCF's cut-shell warning).
    # ``None`` resolves at each site to the eigensolver's own promise on the
    # states it reads (``PLAN.md`` P149); a number is yours, warned about
    # below that promise and never raised.
    "degeneracy_tol",
    "mixing_ndim",
    "mixing_fixed_ns",
    "max_iterations",
    "scf_solver",
    "scf_solver_options",
    "checkpoint_dir",
    "checkpoint_every",
    "checkpoint_mismatch",
    "checkpoint_requires_fingerprint",
    # The switch of the automatic directory (``run_scf``'s
    # ``auto_checkpoint``). A switch and not a state, so not in
    # :data:`RUN_STATE_OPTIONS`: every run that takes it names its own folder
    # from its own fingerprint, a derived calculator's included. The SCFs
    # inside one workflow call pass it as False; the three scans (spiral,
    # relaxed anisotropy, magnetoelectric) give each SCF a folder of its own.
    "auto_checkpoint",
    "mixing_from",
    # ``pw.x``'s variable for the first SCF's start from atomic orbitals,
    # 'atomic+random' (the default) or 'atomic' (``run_scf``). Not read from an
    # input file's ``&electrons``: it is not in :data:`_ELECTRONS_OPTIONS`.
    "startingwfc",
    "verbose",
    # Whether a step's working set is checked against this process's memory
    # before it starts, 'warn' (the default), 'off' or 'refuse'
    # (:mod:`defuqumat.memory`). Shared because it means the same in the SCF
    # and in every fixed-density solve, and out of the SCF cache key
    # (:data:`UNKEYED_OPTIONS`), since it changes no number.
    "memory_check",
})

#: The options a :class:`Calculator` accepts at construction and adopts from a
#: call, but which are **not** :data:`SHARED_OPTIONS` and are never forwarded to
#: an entry point: they configure the :class:`~defuqumat.scf.driver.Calculation`
#: itself, which :attr:`Calculator.calculation` builds from them.
#:
#: There are two, and the reason ``projectors`` is not simply shared is the
#: same collision :data:`SCF_ONLY_OPTIONS` documents, one step worse. It is this
#: code's **memory** dial -- ``'default'`` keeps the projectors resident,
#: ``'rebuild'`` recomputes them per k-point -- and
#: :func:`~defuqumat.workflows.pdos.run_pdos` has a parameter of the same name
#: meaning the **Hubbard projector scheme**, ``'ortho-atomic'`` against
#: ``'atomic'``. Sharing the name would forward a memory setting into a physics
#: one, so it is accepted, adopted and consumed here, and stops here.
#:
#: ``origin_tangent`` is here for the other reason: it is a **convention**
#: rather than a dial, it is consumed by the projector builder alone, and no
#: entry point takes it. ``False`` reproduces Quantum ESPRESSO's zero for the
#: ``l = 1`` tangent at ``k + G = 0``, which is what a ``ph.x`` comparison on a
#: Gamma-containing mesh is held to; see
#: :func:`~defuqumat.pseudo.projectors.build_projector_core`.
#:
#: ``memory_mode`` -- ``'memory'`` or ``'speed'``, :data:`~defuqumat.batching.MEMORY_MODES`
#: -- is here for ``projectors``'s reason and one of its own. It is the preset
#: the ``'default'`` dials of the ``Calculation`` resolve from, so it decides
#: *which* setup exists; and ``speed`` on an accelerator is checked against the
#: card when that setup is built, which only happens once.
#:
#: ``band_batch`` is here because the ``Calculation`` resolves it once --
#: from the card, in memory mode -- and every Hamiltonian it builds carries the
#: answer, so it too decides which setup exists.
SETUP_ONLY_OPTIONS = frozenset({"projectors", "origin_tangent", "memory_mode",
                                "band_batch"})

#: The subset of :data:`SHARED_OPTIONS` that describes the **SCF loop** and
#: nothing else, and is therefore *not* forwarded past it.
#:
#: The name is the whole problem: ``max_iterations`` is the SCF's iteration
#: count in :func:`~defuqumat.scf.driver.run_scf`, the **self-consistent
#: response's** in :func:`~defuqumat.response.efield.dielectric_tensor`
#: (whose default is that module's own ``MAX_ITERATIONS = 40``; what comes from
#: :mod:`defuqumat.response.mixing` is the ``mixing_mode`` two lines below it in
#: the same signature, which is how the misattribution read as checked) and the
#: **Dyson fixed point's** in
#: :func:`~defuqumat.workflows.run_absorption` (``tddft/dyson.py``'s 500). Three
#: loops, one word. ``mixing_mode``/``mixing_beta`` collide the same way between
#: the density mixer and the response mixer.
#:
#: So this was wrong in both directions at once. Nine response methods dropped
#: the shared options entirely -- a calculator built with ``verbose=True`` got a
#: silent dielectric solve, against a docstring promising otherwise -- and the
#: one method that did forward, ``get_absorption``, was silently capping a Dyson
#: iteration with a number chosen for the SCF. Forwarding *everything* would
#: have spread the second bug to the other nine rather than fixing the first.
#:
#: What stays shared is what means the same thing wherever it is named: how many
#: bands, how tightly to diagonalise, how many k-points in flight, which
#: eigensolver, and whether to print. An SCF-only option is still reachable per
#: call -- ``get_absorption(max_iterations=...)`` is unambiguous *at the call
#: site*, which is exactly what a constructor default is not.
SCF_ONLY_OPTIONS = frozenset({
    # ``diago_full_acc`` is SCF-only because the thing it switches -- the
    # looser threshold on an empty band -- exists only where there are
    # occupations to call a band empty. A band-structure or response run
    # diagonalises every band at ``ethr`` regardless, so forwarding the flag
    # past ``run_scf`` would name an option that does nothing.
    "diago_full_acc",
    "mixing_mode",
    "mixing_beta",
    "mixing_beta_mag",
    "mixing_fit",
    "becsum_conv_thr",
    "turn_sites",
    "site_torque_conv_thr",
    "site_turn_trust",
    "site_turn_start",
    "site_moment_min",
    "site_turn_width",
    "site_turn_history",
    "mixing_ndim",
    "mixing_fixed_ns",
    "max_iterations",
    "scf_solver",
    "scf_solver_options",
    # The SCF's own iteration state reaches disk on a cadence and comes back
    # through it. A response's inner loop is not restartable and has no such
    # directory, so forwarding these past ``run_scf`` would name an option that
    # does nothing -- which is the failure the comment above this set describes.
    "checkpoint_dir",
    "checkpoint_every",
    "checkpoint_mismatch",
    "checkpoint_requires_fingerprint",
    # The switch of the automatic directory (``run_scf``'s
    # ``auto_checkpoint``). A switch and not a state, so not in
    # :data:`RUN_STATE_OPTIONS`: every run that takes it names its own folder
    # from its own fingerprint, a derived calculator's included. The SCFs
    # inside one workflow call pass it as False; the three scans (spiral,
    # relaxed anisotropy, magnetoelectric) give each SCF a folder of its own.
    "auto_checkpoint",
    "mixing_from",
    # The start of the SCF's own states. A response or a band structure has no
    # such start to perturb (``nscf.py`` starts from random vectors).
    "startingwfc",
})


#: The shared options that are forwarded to ``run_scf`` but are **not part of
#: the SCF cache key**, because they decide whether a run is checked and not
#: what it computes. ``memory_check`` set on the constructor and then passed as
#: ``get_scf(memory_check='off')`` would otherwise rerun a converged SCF to
#: silence a warning about a run that has already happened.
UNKEYED_OPTIONS = frozenset({"memory_check"})


#: The shared options that name **one run's state on disk**, and so belong to
#: one run and to no other: **a checkpoint is read only by the run that wrote
#: it** (audit 2026-11-20c #24).
#:
#: Given to the constructor they are this calculator's own
#: :meth:`Calculator.get_scf`, and its own :meth:`Calculator.get_relax`, whose
#: ``checkpoint_dir`` is the relaxation's restart directory with file names of
#: its own. They are **not** handed to a derived calculator
#: (:meth:`Calculator._derived`), which is another system, and not to the
#: ground states a workflow runs inside one call
#: (:meth:`Calculator._shared_scf_options`,
#: :meth:`Calculator._inner_scf_options`), which are several runs. The
#: fingerprint :func:`~defuqumat.scf.checkpoint.load_state` checks is shapes and
#: counts, with no moments, positions, field or spiral wavevector in it, so
#: where the shapes agreed the other run's state was resumed in silence: a
#: ``with_moments`` child came back with the texture it was made to leave, and
#: the second direction of a relaxed anisotropy with the first one's moment.
#: Since 2026-12-01 the resume also compares a run fingerprint
#: (:func:`~defuqumat.scf.checkpoint.run_fingerprint`), which catches that
#: case on a directory named by hand; the drops here stay, since a workflow's
#: several runs would otherwise overwrite one another's file.
#:
#: ``checkpoint_every`` is not here. It is a cadence and names no state, so it
#: crosses like any other default. Nor is ``auto_checkpoint``, the switch of the
#: automatic directory (step 3b of ``plans/memory-management.md``): the folder
#: it opens is named by the run fingerprint of the run that takes it, so a
#: derived calculator that inherits the switch writes and resumes its own
#: folder, never this calculator's. A run that starts from another run's state
#: (an inherited seed is a ``starting_from``) takes no automatic folder at all
#: (:data:`~defuqumat.scf.checkpoint.AUTO_REFUSING_SEEDS`), and neither do the
#: SCFs inside one workflow call (the steps of a relaxation, the rungs of a
#: ladder, ...), which pass ``auto_checkpoint=False``. The three scans (the
#: spiral wavevectors, the directions of a relaxed anisotropy, the fields of a
#: magnetoelectric tensor) give each of their SCFs a folder of its own under one
#: scan folder, from a ``checkpoint_dir`` named in the call or from the
#: automatic root (:func:`~defuqumat.scf.checkpoint.scan_directories`, step 3c).
RUN_STATE_OPTIONS = frozenset({"checkpoint_dir", "mixing_from"})


def _without_run_state(options: dict, who: str, cure: str, stacklevel: int,
                       named=()) -> dict:
    """``options`` without :data:`RUN_STATE_OPTIONS`, saying so if any was set.

    A warning and not a silent drop, because what is lost is a restart: a job
    whose script names ``checkpoint_dir`` at the constructor and is killed at
    its wall clock inside the other run would otherwise start that run over at
    every submission with nothing in its log saying why. ``stacklevel`` is the
    caller's distance to the user's line, so Python shows the warning once per
    line of the script and a loop over ``with_positions`` does not repeat it.
    ``named`` is what the caller wrote at the call site: an option given there
    replaces the calculator's, so there is nothing to say about it.
    """
    dropped = sorted(name for name in RUN_STATE_OPTIONS
                     if options.get(name) is not None and name not in named)
    kept = {name: value for name, value in options.items()
            if name not in RUN_STATE_OPTIONS}
    if dropped:
        names = " and ".join(dropped)
        warnings.warn(
            f"{who} not given {names} of this calculator: a checkpoint is read "
            f"only by the run that wrote it, and the directory named at the "
            f"constructor is the one of this calculator's own get_scf. {cure}",
            stacklevel=stacklevel + 1,
        )
    return kept


#: The shared options that belong to the **second** system a method runs on,
#: and so must not cross into it from this calculator's defaults.
#:
#: The force theorem is two calculators: ``self`` is the scalar-relativistic
#: collinear leg and ``spinor`` is the fully-relativistic noncollinear one,
#: built from a different input file and a different set of pseudopotentials.
#: A band count is a property of the system whose bands are being counted, and
#: the two systems disagree about it, because a spinor band holds one electron
#: where a collinear one holds two. Forwarding it put the collinear leg's
#: number into the spinor run, where :func:`~defuqumat.workflows.nscf.run_nscf`'s
#: ``nbnd or system.nbnd or default_nbnd(...)`` lets a stated value win over
#: the spinor input's own, so the second leg ran with roughly half the bands it
#: needs. Withholding it is what lets the spinor input's ``&system nbnd`` reach
#: the run, which is the chain :meth:`Calculator.get_anisotropy` describes, and
#: :func:`_spinor_leg` carries the spinor calculator's own value across in its
#: place so that setting it there is not silently lost either.
_SPINOR_LEG_OPTIONS = frozenset({"nbnd"})


#: The shared options that are a **bound on an error**, where the two values in
#: play are ordered and one of them is strictly better.
#:
#: There is one, and it is what keeps :func:`_callee_chose` from being wrong in
#: the other direction. A threshold is a bound, so asking for a smaller one is
#: always honourable and asking for a larger one silently defeats a choice the
#: workflow made: a calculator default may therefore **tighten** a value the
#: callee chose and never loosen it. Without the distinction an input stating
#: ``conv_thr = 1e-10`` would have been withheld from
#: :func:`~defuqumat.ultracell.driver.run_ultracell`, whose own 1e-8 is a second
#: driver's default for the *same* quantity rather than a tightening -- that
#: module says so outright, "``conv_thr`` means the same thing in an ultracell
#: run as in every other run in this package" -- and the run would have come
#: back looser than the file asked for. Nothing else here is ordered:
#: ``max_iterations`` of 40 against 100 and ``k_batch`` of 1 against the whole
#: axis are not better or worse, they are what the workflow wants.
_TOLERANCE_OPTIONS = frozenset({"conv_thr"})


#: :func:`~defuqumat.scf.driver.run_scf`'s own defaults, the reference an entry
#: point's are read against in :func:`_callee_chose`.
_RUN_SCF_DEFAULTS = {name: parameter.default for name, parameter
                     in inspect.signature(run_scf).parameters.items()}


def _callee_chose(parameters, name) -> bool:
    """Has this entry point stated a value of its own for ``name``?

    A shared option means the same thing everywhere it is named -- that is what
    put it in :data:`SHARED_OPTIONS` -- but meaning the same thing is not
    wanting the same value. **Twenty** entry points declare a ``conv_thr``
    between 1e-8 and 1e-12 and say in their own docstrings why: an anisotropy
    is a difference of band-energy sums in the fifth decimal of an eV, an
    effective mass is a second difference of eigenvalues, a Berry phase is a
    product of overlaps around a closed loop. A calculator built by
    :meth:`Calculator.from_file` carries the input's ``&electrons conv_thr``,
    and ``pw.x``'s own 1e-6 is the usual value there, so the calculator's
    *default* was silently replacing every one of those choices with a
    threshold four orders looser -- on both legs of a force theorem at once,
    which is why the workflow's own ``drifts`` could not see it. Six more state
    a ``max_iterations`` and one a ``k_batch``, twenty-seven pairs in all.

    The rule is therefore that a calculator default yields to a value the
    callee chose, and ``run_scf``'s signature is what "chose" is measured
    against: an entry point repeating 1e-6 is repeating the SCF's default and
    has no opinion, one that writes 1e-10 does. ``None`` is not a stated value
    either -- :func:`~defuqumat.workflows.spiral.relax_spiral_q` writes it for
    ``max_iterations`` precisely so the SCF's own number comes through -- and
    neither is a parameter with no default at all, which the calculator must
    supply or the call fails.

    Nor is it symmetric, and :data:`_TOLERANCE_OPTIONS` is where that is
    written down: a calculator ``conv_thr`` *tighter* than the callee's still
    goes through, because a threshold is a bound on an error and a smaller one
    is never the wrong thing to hand a workflow. What is withheld is a looser
    one.

    What this is not is a refusal either. Naming the option at the call site
    still reaches it, ``get_anisotropy(soc, conv_thr=1e-6)`` included, which is
    the difference between a default and a refusal and is the same line
    :meth:`_shared_scf_options` draws with ``withheld``.

    It does **not** replace that ``withheld``, and the two are not
    interchangeable. ``withheld`` guards the ``**kwargs`` route, where there is
    no signature to read: :func:`~defuqumat.workflows.anisotropy
    .run_relaxed_anisotropy` has no ``conv_thr`` parameter at all and the
    tightening happens inside it, so nothing here can see the choice and
    :meth:`get_relaxed_anisotropy` must keep naming it. This guards the
    named-parameter route, which is where the twenty-seven are. The second
    guard written by hand, :meth:`get_magnetoelectric_tensor`'s
    ``exclude={"conv_thr"}``, is vestigial for a better reason: that signature
    now spells the two thresholds apart as ``scf_conv_thr`` and
    ``polarization_conv_thr``, which is the repair rather than the guard -- and
    its ``max_iterations = 120`` is one of the twenty-seven and was reached.
    """
    default = parameters[name].default
    if default is inspect.Parameter.empty or default is None:
        return False
    return name in _RUN_SCF_DEFAULTS and default != _RUN_SCF_DEFAULTS[name]


def _yields_to_callee(parameters, name, value) -> bool:
    """Should this calculator default stand aside for the entry point's own?

    :func:`_callee_chose` says whether there is a choice to stand aside for;
    this says whether standing aside is the right thing to do with *this*
    value. For a :data:`_TOLERANCE_OPTIONS` member it is not, when the value is
    the stricter of the two: a bound on an error can always be made smaller.
    """
    if not _callee_chose(parameters, name):
        return False
    if name in _TOLERANCE_OPTIONS and isinstance(value, (int, float)):
        return not value < parameters[name].default
    return True


#: Parameter name -> the :class:`~defuqumat.scf.driver.SCFResult` attribute that
#: fills it. All five are properties of the converged *state* that cannot be
#: rebuilt from the density, so an entry point that names one is supplied it
#: rather than left to refuse. ``field``/``field_scale`` are the pair the SCF
#: ended with, which is not the input's whenever ``reducebf`` or the
#: fixed-spin-moment scheme was in use -- hence the mapping rather than a plain
#: attribute lookup.
_STATE_ARGUMENTS = {
    "ns": "ns",
    "tau": "tau",
    "becsum": "becsum",
    "field": "magnetic_field",
    "field_scale": "field_scale",
}


#: ``&electrons`` variable -> the :data:`SHARED_OPTIONS` name it fills.
#:
#: ``pw.x`` states how to converge a run in the input file; nothing here read
#: that namelist, though ``system/builder.py`` has always read ``&control``'s
#: ``etot_conv_thr``, ``forc_conv_thr`` and ``nstep``. The asymmetry was worth
#: real boilerplate: 28 of the 29 notebooks passed a ``conv_thr`` by hand, and
#: eleven defined a local ``load()`` helper, four of which existed only to
#: re-parse the input and hand these values straight back (P49).
#:
#: ``electron_maxstep`` is renamed on the way in because ``max_iterations``
#: means three different loops here -- see :data:`SCF_ONLY_OPTIONS` -- and the
#: input file's number is unambiguously the SCF's.
_ELECTRONS_OPTIONS = {
    "conv_thr": "conv_thr",
    "mixing_beta": "mixing_beta",
    "mixing_mode": "mixing_mode",
    # ``mixing_ndim``: how many previous iterations the extrapolation spans.
    # Raising it is the first thing a pw.x user does to a magnetic cell that
    # will not converge, and it was parsed and dropped on the floor until P78.
    # 8 is pw.x's own default and this code's, so an input that does not set it
    # behaves exactly as it did.
    "mixing_ndim": "mixing_ndim",
    "mixing_fixed_ns": "mixing_fixed_ns",
    "electron_maxstep": "max_iterations",
    # ``diago_david_ndim``: adopted where ``diagonalization`` beside it is not,
    # and the difference is that this one cannot fail. It is an integer that
    # always means the same thing to the one solver here, where a solver *name*
    # this package does not have would turn a valid pw.x input into a
    # ValueError. It is a setup option all the same -- it belongs to the
    # Calculation rather than to a run -- so it is in SETUP_OPTIONS too.
    "diago_david_ndim": "david",
    # ``diago_full_acc``: adopted for the same reason ``diago_david_ndim`` is.
    # It is a logical that means exactly what it means in ``pw.x`` -- hold the
    # empty states to ``ethr`` as well -- and it changes no shape and no
    # ``Calculation``, so it is a run default rather than a setup option.
    "diago_full_acc": "diago_full_acc",
}

#: Read but deliberately **not** adopted: ``diagonalization``.
#:
#: It is a :data:`Calculator.SETUP_OPTIONS` member rather than a run default, so
#: it decides which ``Calculation`` exists; and this package offers one
#: eigensolver, so an input saying ``diagonalization = 'cg'`` -- valid ``pw.x``
#: input, and common -- would stop being a run that works and start being a
#: ``ValueError`` from ``get_eigensolver``. Silently mapping it onto Davidson is
#: the other half of that trade and is worse: it is exactly the substitution
#: this package refuses elsewhere. So the variable is left alone, and a caller
#: who wants a solver names it at construction.
_ELECTRONS_NOT_ADOPTED = ("diagonalization",)


def electrons_defaults(pwin) -> dict:
    """The ``&electrons`` namelist as :data:`SHARED_OPTIONS` keyword arguments.

    Absent variables are absent from the result rather than given a default, so
    that whatever :func:`~defuqumat.scf.driver.run_scf` already defaults to keeps
    deciding. See :data:`_ELECTRONS_OPTIONS` for what is mapped and
    :data:`_ELECTRONS_NOT_ADOPTED` for the one that is not.
    """
    adopted = {}
    for name, option in _ELECTRONS_OPTIONS.items():
        value = pwin.get("electrons", name)
        if value is None:
            continue
        if option in ("conv_thr", "mixing_beta"):
            value = float(value)
        elif option in ("mixing_fixed_ns", "max_iterations", "david",
                        "mixing_ndim"):
            value = int(value)
        elif option == "diago_full_acc":
            # A Fortran logical, which ``_convert`` has already turned into a
            # Python ``bool``. Without this arm it would fall through to the
            # string branch below and arrive as ``"True"`` -- truthy either
            # way, and the wrong type. Read by the parser's rule rather than
            # by ``bool()``, which took any string left over, ``'.false'``
            # among them before the parser knew it, as true (audit
            # 2026-11-20b #16).
            from defuqumat.io.pwin import fortran_logical

            value = fortran_logical(value) is True
        else:
            value = str(value).strip().strip("'\"")
        adopted[option] = value
    return adopted



def _ultracell_kgrid(system, supercell) -> tuple[int, int, int]:
    """The ultracell ``kgrid`` that folds back onto the reference's own grid.

    ``supercell * kgrid`` has to be the grid the unit cell was converged on
    (:func:`~defuqumat.ultracell.driver.require_the_folded_grid`), so where the
    reference is an automatic grid divisible by ``supercell`` there is one
    answer. Anywhere else ``(1, 1, 1)`` is returned and the refusal speaks.
    """
    grid = getattr(system.kpoints, "grid", None)
    cells = tuple(int(n) for n in supercell)
    if grid is None or any(int(g) % n for g, n in zip(grid, cells)):
        return (1, 1, 1)
    return tuple(int(g) // n for g, n in zip(grid, cells))

class Calculator:
    """A system, its pseudopotentials, and every calculation they support.

    Args:
        system: the :class:`~defuqumat.system.builder.System` to compute on.
        pseudos: its pseudopotentials, in species order. ``None`` -- the usual
            case -- loads them from the names the input file gave, resolved
            against ``pseudo_dir``.
        pseudo_dir: where to find those files. Defaults to the directory the
            input file came from, matching what the CLI already does.
        basis: a prebuilt :class:`~defuqumat.basis.builder.Basis`, for the rare
            caller that has one. Normally left alone; the basis is built on
            first use, so constructing a ``Calculator`` compiles nothing.
        announce: print a line to stderr when a method runs an SCF that the
            caller did not ask for by name.
        **defaults: any of :data:`SHARED_OPTIONS`, applied to every method that
            names them -- **except** :data:`SCF_ONLY_OPTIONS`, which stop at the
            SCF, because past it the same spelling means a different loop
            (``max_iterations`` is the SCF's, the self-consistent response's and
            the Dyson fixed point's, in three different callees). A per-call
            keyword overrides both for that call, and is the way to reach an
            SCF-only option elsewhere -- at the call site the name is
            unambiguous. The exception to *that* is :data:`SETUP_OPTIONS`
            (``diagonalization``, ``k_batch``, ``david``), which do not
            describe a *run*
            but the ``Calculation`` every run goes through, so giving one per
            call rebuilds it and it stays.

    **The options are only what is passed here.** :meth:`from_file` and
    :meth:`from_text` read the input's ``&electrons`` (``conv_thr``, the
    mixing) into ``defaults``, but a ``System`` does not carry them, so
    ``Calculator(calc.system, ...)`` runs at the library's defaults. To
    rebuild a run on a changed ``System``, use :meth:`with_system` (or
    :meth:`with_positions`, :meth:`with_cell`), which keep the options.

    A minimal script::

        from defuqumat import Calculator

        calc = Calculator.from_file("scf.in")
        print(calc.get_scf().total_energy)
        calc.get_bands(kpoints=path).plot()
    """

    def __init__(
        self,
        system: System,
        pseudos=None,
        *,
        pseudo_dir=None,
        basis=None,
        announce: bool = True,
        **defaults,
    ):
        unknown = set(defaults) - SHARED_OPTIONS - SETUP_ONLY_OPTIONS
        if unknown:
            raise TypeError(
                f"unknown calculator option(s) {sorted(unknown)}. A keyword given "
                "here applies to every method that takes it, so only the run-wide "
                f"ones are accepted: {sorted(SHARED_OPTIONS | SETUP_ONLY_OPTIONS)}. "
                "Anything else belongs on the method it configures"
            )

        self.system = system
        #: The datasets this run uses, which are the files' except where
        #: ``pw.x``'s ``average_pp`` step applies: without ``lspinorb`` a
        #: fully-relativistic norm-conserving dataset is its ``j``-averaged form
        #: (:func:`~defuqumat.pseudo.average.datasets_for_run`), so every entry
        #: point handed ``self.pseudos`` reads the same object the
        #: ``Calculation`` does. A derived calculator in another spin regime
        #: gets the files' back from the same function. A pair ``pw.x`` refuses
        #: is left as read here and refused by the ``Calculation``.
        self.pseudos = datasets_for_run(
            system, _resolve_pseudos(system, pseudos, pseudo_dir), refuse=False)
        self.defaults = dict(defaults)
        self.announce = bool(announce)

        self._basis = basis
        self._calculation: Calculation | None = None
        self._scf: SCFResult | None = None
        self._scf_options: dict | None = None
        self._relax = None
        self._relax_options = None
        #: The ``ns`` step 1 of the cached relaxation started from, or ``None``.
        self._relax_start_ns = None
        self._relax_variable_cell = False
        #: The last ultracell, and the options that filled it. One slot, for
        #: :meth:`get_scf`'s reason: what it holds is the frozen states.
        self._ultracell = None
        self._ultracell_options: dict | None = None
        self._strain_response = None
        self._strain_response_options = None
        #: The field response, one slot keyed by its options as the strain's:
        #: ``get_born_charges`` after ``get_dielectric_tensor`` solved the
        #: three field perturbations again (audit 2026-11-15, ``opt-repeat`` F1).
        self._dielectric = None
        self._dielectric_options: dict | None = None
        #: A converged state from another calculator, handed to the first SCF
        #: as ``starting_from``. Not a cache -- a starting point (P23).
        self._seed = None
        #: How :attr:`_seed`'s magnetization crosses, ``run_scf``'s own
        #: ``magnetization``. It belongs to the seed rather than to the
        #: calculator, which is why it is not a shared option: a default set on
        #: the constructor would reach runs that have no seed for it to act on,
        #: and ``run_scf`` refuses that combination by name.
        self._seed_magnetization = "auto"
        #: The NSCF states the last :meth:`get_dos` or :meth:`get_pdos` ran on.
        #: Those entry points return a pair; the second half is kept here so
        #: that the method can return the quantity that was asked for.
        self.dos_states = None
        self.pdos_states = None
        #: The parsed input this calculator was read from, or ``None`` for one
        #: built from a ``System`` or derived by a ``with_*`` method. Only
        #: :meth:`get_hubbard_u` reads it: it writes the input of a supercell,
        #: which needs the input rather than the built system.
        self.source_input = None

    # ------------------------------------------------------------------
    # construction
    # ------------------------------------------------------------------

    def estimate(self, **options):
        """What this run will cost, without allocating anything on the device.

        A :class:`~defuqumat.sizing.SizeEstimate`: the exact ``ngm``, ``npwx``,
        ``nbnd`` and ``nkb`` the setup would build, the two FFT grids, and a
        floor on the bytes. Unlike every other method here it does **not** touch
        :attr:`calculation`, which is the whole point -- it answers "will this
        fit" for an input too large to build.

        ``options`` are :func:`~defuqumat.sizing.estimate_size`'s: ``nbnd``,
        ``k_batch``, ``davidson_basis``, ``band_batch`` and, for the host
        line, ``mixing_mode``, ``mixing_ndim`` and ``mixing_space``.

        **What is not given is taken from this calculator's own defaults**, not
        from the library's, because the question this answers is "will *this
        run* fit" and any other reading makes the answer describe a run that
        does not happen. An input saying ``diago_david_ndim = 2`` is sized at 2,
        and ``k_batch`` is resolved the way the SCF would resolve it -- which is
        QE's one-k-point loop on a CPU, not the whole axis. Sizing the first of
        those at the library default was worth 35 GB on the cell this was
        written for; it is the same mistake as sizing ``K_POINTS gamma`` as the
        request rather than as the substitution, one option along.
        """
        from defuqumat.batching import resolve_projectors, resolve_scf_wfc_store
        from defuqumat.scf.driver import resolve_band_batch_for, resolve_k_batch_for
        from defuqumat.sizing import estimate_size

        options.setdefault("davidson_basis", self.defaults.get("david"))
        options.setdefault("nbnd", self.defaults.get("nbnd"))
        # The mixer's history is a host line (``OPEN.md`` S2), sized at the
        # depth and mode this run's SCF would build its mixer with.
        options.setdefault("mixing_mode", self.defaults.get("mixing_mode"))
        options.setdefault("mixing_ndim", self.defaults.get("mixing_ndim"))
        # The dials below are resolved through this calculator's memory mode,
        # which is the preset the run's own ``"default"`` dials come from: the
        # answer describes *this run*, not the library's defaults.
        mode = self.defaults.get("memory_mode", "default")
        # The band dial has no input-file variable. It is resolved by the
        # **same function** ``Calculation.__init__`` uses -- which in memory
        # mode on a card chooses it from the card -- so the report and the run
        # cannot disagree about the largest per-k-point line in the table.
        # "not given", not "given as None": None is a real value of both
        # dials, the whole axis and every band at once (audit 2026-11-15,
        # ``calculator`` F2)
        if "band_batch" not in options:
            options["band_batch"] = resolve_band_batch_for(
                self.defaults.get("band_batch", "default"), mode, self.system,
                self.pseudos, self.defaults.get("k_batch", "default"),
                self.defaults.get("projectors", "default"),
                options.get("davidson_basis"),
            )
        options.setdefault("projectors", resolve_projectors(
            self.defaults.get("projectors", "default"), mode))
        if "k_batch" not in options:
            # ``'fit'`` included: the same resolver the run uses, at the band
            # batch just resolved, so the report sizes the chunk it will take.
            options["k_batch"] = resolve_k_batch_for(
                self.defaults.get("k_batch", "default"), mode, self.system,
                self.pseudos, self.defaults.get("projectors", "default"),
                options.get("davidson_basis"), options["band_batch"],
            )
        # ... and the store after it, by the SCF's own rule, which streams only
        # where that chunk is smaller than the mesh.
        options.setdefault("wfc_store", resolve_scf_wfc_store(
            self.defaults.get("wfc_store", "default"), mode, options["k_batch"],
            self.system.kpoints.nk))
        return estimate_size(self.system, self.pseudos, **options)

    @classmethod
    def from_file(cls, path, pseudo_dir=None, **defaults) -> "Calculator":
        """Read a ``pw.x`` input file and load the pseudopotentials it names.

        The one line that replaces four. ``pseudo_dir`` defaults to the input
        file's own directory.

        The input's ``&electrons`` namelist is adopted as this calculator's
        defaults -- ``conv_thr``, ``mixing_beta``, ``mixing_mode``,
        ``mixing_fixed_ns`` and ``electron_maxstep`` -- so a ``pw.x`` input that
        states how to converge itself converges the same way here. A keyword
        argument given to this call still wins over the file. See
        :func:`electrons_defaults`.
        """
        from defuqumat.io.pwin import read_pw_input

        path = Path(path)
        pwin = read_pw_input(path)
        if pseudo_dir is None:
            # The input's own ``&control pseudo_dir`` first, resolved relative
            # to the input file as ``pw.x`` resolves a relative one, and this
            # code's own default -- the input file's directory -- behind it.
            # An explicit argument still wins over both.
            named = pwin.get("control", "pseudo_dir")
            pseudo_dir = (
                (path.parent / str(named).strip(), path.parent)
                if named else path.parent
            )
        calculator = cls(build_system(pwin),
                         pseudo_dir=pseudo_dir,
                         **{**electrons_defaults(pwin), **defaults})
        calculator.source_input = pwin
        return calculator

    @classmethod
    def from_text(cls, text: str, pseudo_dir, **defaults) -> "Calculator":
        """The same, from the text of an input file rather than a path.

        ``pseudo_dir`` is required here: there is no file to take it from.
        ``&electrons`` is adopted exactly as in :meth:`from_file`.
        """
        from defuqumat.io.pwin import parse_pw_input

        pwin = parse_pw_input(text)
        calculator = cls(build_system(pwin), pseudo_dir=pseudo_dir,
                         **{**electrons_defaults(pwin), **defaults})
        calculator.source_input = pwin
        return calculator

    @classmethod
    def from_keywords(cls, pseudo_dir=".", **keywords) -> "Calculator":
        """A crystal stated as keywords, in angstrom and eV, with no input file.

        The keywords are :func:`defuqumat.io.keywords.pw_input_text`'s
        (``lattice``, ``a``, ``atoms``, ``pseudos``, ``ecut``, ``kmesh``, ...),
        which writes the ``pw.x`` input they describe; that text then goes
        through :meth:`from_text`, so every default and every refusal is the
        file route's. Any other keyword is a calculator option, exactly as in
        :meth:`from_file`. ``pseudo_dir`` defaults to the working directory.

        ::

            calc = Calculator.from_keywords(
                lattice="fcc", a=5.43,
                atoms=[("Si", (0, 0, 0)), ("Si", (0.25, 0.25, 0.25))],
                pseudos={"Si": "Si.pz-vbc.UPF"}, pseudo_dir="tests/data/pseudo",
                ecut=163.3, kmesh=(4, 4, 4),
            )
        """
        from defuqumat.io.keywords import KEYWORDS, pw_input_text

        options = {k: v for k, v in keywords.items() if k not in KEYWORDS}
        unknown = (set(options) - SHARED_OPTIONS - SETUP_ONLY_OPTIONS
                   - {"announce", "basis"})
        if unknown:
            # Most often a misspelt input keyword, so name both sets.
            raise TypeError(
                f"unknown keyword(s) {sorted(unknown)}. The input keywords are "
                f"{sorted(KEYWORDS)}, and the calculator options "
                f"{sorted(SHARED_OPTIONS | SETUP_ONLY_OPTIONS)}"
            )
        text = pw_input_text(**{k: v for k, v in keywords.items() if k in KEYWORDS})
        return cls.from_text(text, pseudo_dir=pseudo_dir, **options)

    # ------------------------------------------------------------------
    # the fixed setup, built once and on demand
    # ------------------------------------------------------------------

    @property
    def calculation(self) -> Calculation:
        """The :class:`~defuqumat.scf.driver.Calculation` this calculator uses.

        Built on first use rather than in ``__init__``, so that constructing a
        calculator is free and a refusal (gamma-only storage, a relativistic
        dataset without ``lspinorb``) is raised when a run starts rather than
        when the object is named.
        """
        if self._calculation is None:
            self._calculation = Calculation(
                self.system,
                self.pseudos,
                basis=self._basis,
                **{name: self._setup_option(name) for name in self.SETUP_OPTIONS},
            )
        return self._calculation

    #: The options that define a :class:`~defuqumat.scf.driver.Calculation`
    #: rather than one run over it. Given per call, they have to rebuild it.
    SETUP_OPTIONS = ("diagonalization", "k_batch", "david", "projectors",
                     "origin_tangent", "memory_mode", "band_batch", "band_precision")

    #: What the ``Calculation`` is built with when ``defaults`` does not name an
    #: option; an option missing here falls back to ``None``. :meth:`_adopt`
    #: compares against the same values, so a call that passes the value the
    #: setup was built with is not a change. It compared ``origin_tangent``
    #: against ``None`` while the build used ``True``, so
    #: ``get_scf(origin_tangent=True)`` rebuilt the ``Calculation`` and dropped
    #: the dielectric and strain slots on a cache hit (audit 2026-11-20 #20).
    SETUP_FALLBACKS = {"k_batch": "default", "projectors": "default",
                       "origin_tangent": True, "memory_mode": "default",
                       "band_batch": "default", "band_precision": "default"}

    def _setup_option(self, name: str):
        """The value of a :data:`SETUP_OPTIONS` member the ``Calculation`` is built with."""
        return self.defaults.get(name, self.SETUP_FALLBACKS.get(name))

    def _adopt(self, options) -> None:
        """Take a per-call setup option as this calculator's own.

        Rebuilding is the correct semantics rather than a workaround: these two
        decide *which* ``Calculation`` exists, so a call that changes one is
        asking for a different setup, and everything cached under the old one
        is about to be replaced anyway.
        """
        changed = {name: options[name] for name in self.SETUP_OPTIONS
                   if name in options and options[name] != self._setup_option(name)}
        if changed:
            self.defaults.update(changed)
            self._calculation = None
            self._strain_response = self._strain_response_options = None
            self._dielectric = self._dielectric_options = None

    # ------------------------------------------------------------------
    # the ground state, and the cache in front of it
    # ------------------------------------------------------------------

    @property
    def scf_result(self) -> SCFResult | None:
        """The cached ground state, or ``None`` -- **without** computing one.

        The property to test against. ``calc.get_scf()`` in an ``if`` would run
        the SCF in order to answer the question.
        """
        return self._scf

    @property
    def converged(self) -> bool:
        """Whether a converged ground state is cached. Computes nothing."""
        return self._scf is not None and bool(self._scf.converged)

    @property
    def starting_state(self):
        """A converged state from another calculator, or ``None``.

        **Not a cache and not an answer** -- a starting point. A calculator
        derived by :meth:`with_positions` or :meth:`with_spin` inherits the
        parent's converged state here rather than in :attr:`scf_result`, and
        the first SCF is handed it as ``starting_from`` (P23): the density of
        the previous geometry is a far better guess than the atomic one, and a
        spin promotion whose magnetization only has to be rotated converges in
        one iteration instead of twenty-five.
        """
        return self._seed

    def get_scf(self, **options) -> SCFResult:
        """Run the self-consistent field loop, or return the cached result.

        Called again with the same options this returns the cache; called with
        different ones it reruns and *replaces* the cache. The cache is a single
        slot rather than a dictionary keyed by option sets, because what it
        holds is the wavefunctions -- the largest arrays in the process -- and a
        keyed cache would quietly hold several sets of them.

        Every SCF keyword lives here or on the constructor, never on
        ``get_bands`` and its relatives: ``conv_thr`` means the SCF's own
        threshold in this method and "the accuracy the density was converged
        to" in those, and a shared passthrough would silently conflate them.

        **The old state is dropped before the new run starts, not after.**
        Rebinding a name does not release what it pointed at until the
        right-hand side has returned, so ``self._scf = run_scf(...)`` keeps the
        previous run's wavefunctions resident for the whole of the new SCF,
        Davidson peak included -- and a strain response built on them is six
        ``(nk, nocc, npwx)`` blocks more. The price is that a run which raises
        leaves no cache behind, which is the honest state anyway: what was
        cached is no longer what this calculator is set up for.

        **A start named at the call replaces the whole inherited state.** A
        derived calculator crosses its parent's converged density, ``becsum``,
        ``ns`` and wavefunctions as ``starting_from``. A ``starting_ns`` (or
        density, ``becsum``, wavefunctions) passed here drops all of it, and the
        run starts from the atomic density with what was named, with a
        ``RuntimeWarning`` that says so (``run_scf`` refuses the two together).

        **A checkpoint in ``checkpoint_dir`` beats the inherited seed**, which
        is the same rule :func:`~defuqumat.scf.driver.run_scf` states for a seed
        the caller passed and for the same reason: the checkpoint is strictly
        later state, and the recovery a checkpoint advertises is "resubmit the
        same command line". A derived calculator inserts its parent's state as
        ``starting_from`` on the caller's behalf, and ``run_scf`` reads its
        directory only when nothing was passed, so a
        ``calc.with_spin(4).get_scf(checkpoint_dir=...)`` killed at its wall
        clock and resubmitted used to start from the seed every time and never
        read the checkpoint it had been writing. The seed and the
        ``magnetization`` beside it are withheld **together**, since a resume
        refuses a ``magnetization`` argument -- there is nothing left for it to
        decide -- and ``with_moments`` sets one by default.

        **A checkpoint is read only by the run that wrote it**
        (:data:`RUN_STATE_OPTIONS`). ``checkpoint_dir`` and ``mixing_from``
        given to the constructor are this calculator's own, and a derived
        calculator does not inherit them: its SCF is another run, and the state
        file the parent left in that directory is not later state of it. So
        the rule above speaks of a directory named at the derived calculator's
        own call, ``child.get_scf(checkpoint_dir=...)``, which is where its
        checkpoint goes and comes back from. The workflows that run several
        ground states in one call (:meth:`get_spiral_scan`,
        :meth:`get_relaxed_anisotropy`, :meth:`get_magnetoelectric_tensor`) do
        not take the two from the constructor either. Each of these drops is
        warned about. One directory named by hand at two different runs is
        checked since 2026-12-01: the checkpoint carries the run fingerprint
        (:func:`~defuqumat.scf.checkpoint.run_fingerprint`), so
        ``calc.get_scf(checkpoint_dir='ck')`` followed by
        ``calc.with_moments(m).get_scf(checkpoint_dir='ck')`` does not resume the
        first run's state: under ``checkpoint_mismatch = 'fresh'`` (the
        default) the child warns, starts from its inherited seed and overwrites
        the file; under ``'raise'`` it stops naming the keys.
        """
        # A :data:`SETUP_ONLY_OPTIONS` member is **not part of the key**, and
        # leaving it in made a plain ``get_scf()`` after a
        # ``get_scf(projectors='rebuild')`` miss its own cache and run the
        # whole SCF a second time -- the first call's ``options`` carried it
        # and the second's did not, while ``_defaults_for`` no longer supplies
        # it from ``defaults``. It belongs out rather than back in: it says
        # which ``Calculation`` exists, not which run was made over it, and
        # :meth:`_adopt` below already drops the cache when one changes.
        # A setup-only option is adopted on a hit too: the ground state does not
        # depend on it, so the SCF stays, but the calculation the responses are
        # built on does. It was dropped there, and origin_tangent=False after a
        # plain get_scf() left every response on the old convention (audit
        # 2026-11-15, ``calculator`` F4). On a miss, ``diagonalization`` and
        # ``k_batch`` are adopted as well: they are what a ``Calculation`` is
        # built with, and ``run_scf`` ignores them when handed one, so passing
        # them per call would otherwise be a silent no-op that still counted as
        # a cache miss. The states are dropped before the call rather than after
        # it -- see the docstring -- and the key is the options without the seed
        # (``_seeded``).
        merged = {name: value for name, value in
                  {**self._defaults_for(run_scf), **options}.items()
                  if name not in SETUP_ONLY_OPTIONS}
        # :data:`UNKEYED_OPTIONS` reach ``run_scf`` and stay out of the key.
        key = {name: value for name, value in merged.items()
               if name not in UNKEYED_OPTIONS}
        self._adopt({name: options[name] for name in SETUP_ONLY_OPTIONS if name in options})
        if self._scf is not None and _same_options(key, self._scf_options):
            return self._scf
        self._adopt(options)
        self._drop_states()
        self._scf = run_scf(self.system, self.pseudos,
                            calculation=self.calculation, **self._seeded(merged))
        self._scf_options = key
        return self._scf

    def _drop_states(self) -> None:
        """Empty the SCF slot and every response slot built on it."""
        self._scf = self._strain_response = self._strain_response_options = None
        self._dielectric = self._dielectric_options = None
        self._ultracell = self._ultracell_options = None

    def _seeded(self, merged: dict) -> dict:
        """``merged`` with the inherited seed in it, unless a checkpoint wins.

        Both keys go in or neither does. Dropping only ``starting_from`` would
        let the ``magnetization`` beside it reach a resume, which refuses one
        by name -- so a ``with_moments`` calculator, whose default is
        ``'seed'``, would go from restarting silently to raising.

        **This is why the cache key is the options and not what is passed.** The
        seed is a property of the calculator rather than of the call, so keying
        on it would add nothing -- except that whether it goes in depends on a
        file on disk, and a converged run does not delete its last checkpoint.
        The second ``get_scf`` would then miss its own cache and rerun the whole
        SCF, from a mid-run state at that.
        """
        # An explicit ``starting_from`` is never resumed over by the driver, so
        # the directory is not this method's question then: asking it warned
        # or raised about a file the run would never read (review of
        # ``ea0feef1``).
        if self._seed is None or merged.get("starting_from") is not None:
            return merged
        # **A start named at the call wins over the inherited one.** The
        # parent's converged state is a default; a ``starting_ns`` (or density,
        # becsum, wavefunctions) passed here is a choice, and ``run_scf`` refuses
        # the two together as two states at once. A walk along a target of
        # ``with_orbital_constraint`` takes the parent's state, and a seeded
        # held run passes its own ``starting_ns`` (Stage 2 of
        # ``plans/spin-orbital-model.md``).
        named = [name for name in ("starting_density", "starting_becsum", "starting_ns",
                                   "starting_wavefunctions")
                 if merged.get(name) is not None]
        # With a named seed the driver reads the directory itself and says what
        # it decides, so this asks quietly, only to know whether the warning
        # below is true; without one, the inherited seed goes in as
        # ``starting_from`` and the driver never reads the directory, so the
        # warning or the refusal is given here.
        # Without a named seed the inherited one goes in as ``starting_from``,
        # which takes no automatic directory (``inherited``), so only a
        # directory named by hand can withhold it, as before.
        if _has_checkpoint(merged.get("checkpoint_dir"), self.calculation, merged,
                           quiet=bool(named), inherited=not named):
            return merged
        if named:
            warnings.warn(
                f"get_scf was given {', '.join(named)}, so the converged state this "
                "calculator inherited from the one it was derived from (its density, "
                "becsum, ns and wavefunctions, and the magnetization mode) is not "
                "used: the run starts from the atomic density with what was named. "
                "Drop the argument to continue from the inherited state",
                RuntimeWarning, stacklevel=3)
            return merged
        seeded = dict(merged)
        seeded.setdefault("starting_from", self._seed)
        seeded.setdefault("magnetization", self._seed_magnetization)
        return seeded

    def get_elk_seed(self, directory, renormalise: bool = True, report=None):
        """Elk's converged density on this run's grid, as a starting guess.

        Hand the result to :meth:`get_scf` as ``starting_density`` to continue
        an Elk ground state here:

        .. code-block:: python

            seed = calc.get_elk_seed("elk_run/")
            result = calc.get_scf(starting_density=seed)

        ``directory`` is an Elk *run directory* -- ``STATE.OUT`` beside
        ``GEOMETRY.OUT``, because ``STATE.OUT`` carries neither the cell nor the
        atomic positions.

        **It is a seed, not an answer.** Elk is all-electron and this is a
        pseudopotential code, so the two converged densities are different
        functions wherever there is a core; defuqumat's own SCF still runs on top.
        Passing an Elk density as a *fixed* density is refused
        (:func:`defuqumat.io.elk_density.density_on`). A collinear spin-polarized
        Elk state seeds an ``nspin = 2`` run, charge and magnetization; a
        noncollinear one, and a spiral with it (``STATE.OUT`` does not mark
        ``spinsprl``), a fixed spin moment state, a fixed tensor moment and a
        spin-polarized DFT+U state are refused. An unpolarized DFT+U state seeds
        with its density alone and a warning: ``STATE.OUT`` carries no occupation
        matrix, so the Hubbard occupations start from this run's own
        ``starting_ns``.
        """
        from defuqumat.io.elk import ElkState

        return ElkState.read(directory).density_on(
            self.calculation, renormalise=renormalise, report=report
        )

    def get_qe_seed(self, directory) -> dict:
        """A converged ``pw.x`` state on this run's grid, to continue here.

        ``directory`` is the ``<outdir>/<prefix>.save`` directory of a ``pw.x``
        SCF. The result is a dictionary of :meth:`get_scf` keywords:

        .. code-block:: python

            seed = calc.get_qe_seed("tmp/pwscf.save")
            result = calc.get_scf(**seed)

        It holds the density, the PAW ``becsum``, the Hubbard ``ns`` and the
        meta-GGA ``tau`` when the run has them, and ``diago_thr_init = 1e-5``,
        which is what ``pw.x`` itself starts from a density with. Both codes hold the same pseudo valence density, so for
        the same input this is a continuation, not a guess: the SCF here
        converges in one or two iterations to the ``pw.x`` energy.

        Read for every spin regime, with and without spin-orbit coupling,
        norm-conserving, ultrasoft and PAW, DFT+U (``occup.txt`` becomes
        ``starting_ns``) and a meta-GGA (``ekin-density`` becomes
        ``starting_tau``). Refused by name: a different cell, geometry, electron
        count, ``ecutrho`` or spin regime, a Hubbard term on one side only or
        with other projectors or another ``lda_plus_u_kind``, and what
        defuqumat has no counterpart for (a background Hubbard manifold,
        ``Hubbard_V``, the orbital-resolved form).
        See :mod:`defuqumat.io.qe_density`.
        """
        from defuqumat.io.qe_density import QESave

        return QESave.read(directory).seed_for(self.calculation)

    def write_qe_save(self, directory, result: SCFResult | None = None,
                      gamma_only: bool | None = None):
        """Write the converged state as a ``pw.x`` save directory.

        ``directory`` is the ``<outdir>/<prefix>.save`` of the ``pw.x`` run
        that will continue it with ``startingpot = 'file'``:

        .. code-block:: python

            calc.write_qe_save("tmp/pwscf.save")
            # pw.x with outdir = 'tmp', prefix = 'pwscf', startingpot = 'file'

        It holds ``charge-density.dat`` in ``pw.x``'s own G order, ``paw.txt``
        for PAW, ``occup.txt`` for DFT+U and ``ekin-density.dat`` for a
        meta-GGA, in the layouts ``pw.x`` writes them, so for the same input
        ``pw.x`` converges in one or two iterations, as it does from its own
        file. ``result`` is the cached ground state if not given. The XML beside
        them is only what :meth:`get_qe_seed` reads back: ``pp.x`` and an
        ``nscf`` run need ``pw.x``'s own save, which the restart then writes.
        See :func:`defuqumat.io.qe_density.write_qe_save`.
        """
        from defuqumat.io.qe_density import write_qe_save

        result = self._ground_state("write_qe_save") if result is None else result
        return write_qe_save(directory, result, self.calculation, gamma_only=gamma_only)

    def write_elk_state(self, directory, template, result: SCFResult | None = None):
        """Write the converged PAW state as an Elk ``STATE.OUT`` Elk can continue.

        ``template`` is an Elk run directory of the same crystal (its
        ``STATE.OUT``, ``GEOMETRY.OUT`` and ``INFO.OUT``, any state of that run,
        for its meshes and parameters, and its ``elk.in`` for ``symtype``,
        ``msmgmt`` and ``nosource``); ``directory/STATE.OUT`` is written, and
        Elk then runs ``task = 1`` there:

        .. code-block:: python

            calc.write_elk_state("elk_run/", template="elk_run/")

        The density is the all-electron one PAW holds, rebuilt from the
        partial waves on Elk's meshes, and the potential beside it is Elk's own
        ``potks`` of it, transcribed (LDA and Elk's PBE family, unpolarized and
        collinear). On Si2 Elk starts 17 times closer under LDA (16 loops
        against 19); under PBE the first loop is set by the relaxation of the
        core, which no frozen-core start carries, and the gain is gone.
        PAW only; see :mod:`defuqumat.io.elk_allelectron`.
        """
        from defuqumat.io.elk_allelectron import write_elk_state_from

        result = self._ground_state("write_elk_state") if result is None else result
        return write_elk_state_from(directory, result, self.calculation, template)

    def _ground_state(self, quantity: str) -> SCFResult:
        """The cached ground state, running one first if there is none."""
        if self._scf is None:
            if self.announce:
                conv = self.defaults.get("conv_thr", 1.0e-6)
                print(
                    f"[defuqumat] {quantity}: no ground state cached, running the "
                    f"SCF first (conv_thr = {conv:g}). Call get_scf() to do this "
                    "explicitly.",
                    file=sys.stderr,
                )
            self.get_scf()
        # One implementation, on the result rather than here, so that a caller
        # who takes ``scf.density`` to a functional entry point can make the
        # same refusal: see :meth:`~defuqumat.scf.driver.SCFResult.require_converged`.
        return self._scf.require_converged(quantity)

    # ------------------------------------------------------------------
    # band structure, densities of states
    # ------------------------------------------------------------------

    def kpath(self, path: str, npoints: int = 100):
        """A band path from point names, ``calc.kpath("L-G-X|U-K-G", 200)``.

        :func:`~defuqumat.system.kpoints.labelled_path` on this crystal's cell.
        A string given straight to :meth:`get_bands` is the same path at 100
        points; this is the way to choose the density.
        """
        return labelled_path(path, self.system.cell, npoints=npoints)

    def get_bands(self, kpoints=None, **options):
        """Diagonalise on a k-path at the converged density.

        ``kpoints`` is a :class:`~defuqumat.system.kpoints.KPoints` or a path
        of point names, ``"L-G-X|U-K-G"`` (:meth:`kpath`).

        The Fermi level and the HOMO come from the cached ground state unless
        given, so the band plot has its zero without being told.
        """
        from defuqumat.workflows.bands import run_bands

        result = self._ground_state("a band structure")
        kw = self._call_options(run_bands, result, options)
        kw.setdefault("fermi_energy", result.fermi_energy)
        kw.setdefault("homo", result.homo)
        return run_bands(self.system, self.pseudos, result.density,
                         kpoints=resolve_kpoints(kpoints, self.system.cell),
                         calculation=self.calculation, **kw)

    def get_nscf(self, kpoints=None, **options):
        """Diagonalise on a k-grid at the converged density, and occupy it."""
        from defuqumat.workflows.nscf import run_nscf

        result = self._ground_state("an NSCF run")
        return run_nscf(self.system, self.pseudos, result.density,
                        kpoints=resolve_kpoints(kpoints, self.system.cell),
                        calculation=self.calculation,
                        **self._call_options(run_nscf, result, options))

    def get_dos(self, grid=None, **options):
        """The density of states, on a denser grid than the SCF's if asked.

        Returns the :class:`~defuqumat.workflows.dos.DensityOfStates`; the NSCF
        states it was integrated from are left on :attr:`dos_states`.
        """
        from defuqumat.workflows.dos import run_dos

        result = self._ground_state("a density of states")
        dos, states = run_dos(self.system, self.pseudos, result.density,
                              grid=grid, calculation=self.calculation,
                              **self._call_options(run_dos, result, options))
        self.dos_states = states
        return dos

    def get_kpm_dos(self, **options):
        """The density of states by the kernel polynomial method, with no bands computed.

        Chebyshev moments of ``H(k)`` from a few random vectors per k-point,
        so the cost does not depend on how many bands the window holds.
        Returns the :class:`~defuqumat.kpm.dos.KPMDensityOfStates`, which keeps
        the moments, so another broadening or kernel is ``.reconstructed()``.
        """
        from defuqumat.kpm.dos import run_kpm_dos

        result = self._ground_state("a KPM density of states")
        # an insulator with fixed occupations has no Fermi level, only its top band
        options.setdefault("fermi_energy", result.fermi_energy
                           if result.fermi_energy is not None else result.homo)
        options.setdefault("result", result)  # lelfield's H_E, from the SCF's states
        return run_kpm_dos(self.system, self.pseudos, result.density,
                           calculation=self.calculation,
                           **self._call_options(run_kpm_dos, result, options,
                                                exclude=SCF_ONLY_OPTIONS))

    def get_kpm_pdos(self, **options):
        """The projected density of states by the kernel polynomial method.

        One Chebyshev recursion per atomic orbital, no bands and no random
        vectors, with the empty states up to the cutoff included. Returns the
        :class:`~defuqumat.kpm.traces.KPMProjectedDOS`.
        """
        from defuqumat.kpm.traces import run_kpm_pdos

        result = self._ground_state("a KPM projected density of states")
        options.setdefault("fermi_energy", result.fermi_energy
                           if result.fermi_energy is not None else result.homo)
        # a spiral's local axes and lelfield's H_E, from the SCF's own states
        options.setdefault("result", result)
        return run_kpm_pdos(self.system, self.pseudos, result.density,
                            calculation=self.calculation,
                            **self._call_options(run_kpm_pdos, result, options,
                                                 exclude=SCF_ONLY_OPTIONS))

    def get_kpm_ldos(self, points, **options):
        """The local density of states at ``points`` (crystal coordinates) by the kernel polynomial method.

        One Chebyshev recursion per point. Returns the
        :class:`~defuqumat.kpm.traces.KPMLocalDOS`.
        """
        from defuqumat.kpm.traces import run_kpm_ldos

        result = self._ground_state("a KPM local density of states")
        options.setdefault("fermi_energy", result.fermi_energy
                           if result.fermi_energy is not None else result.homo)
        options.setdefault("result", result)  # lelfield's H_E, from the SCF's states
        return run_kpm_ldos(self.system, self.pseudos, result.density, points,
                            calculation=self.calculation,
                            **self._call_options(run_kpm_ldos, result, options,
                                                 exclude=SCF_ONLY_OPTIONS))

    def get_kpm_unfolded(self, primitive_lattice, kpoints, **options):
        """The spectral function of this supercell unfolded to primitive ``kpoints``, by KPM.

        ``primitive_lattice`` is ``(3, 3)``, rows in bohr; ``kpoints`` is in crystal
        coordinates of the primitive reciprocal lattice. No supercell band is
        computed. Returns the :class:`~defuqumat.kpm.traces.KPMUnfoldedSpectrum`.
        """
        from defuqumat.kpm.traces import run_kpm_unfolded

        result = self._ground_state("a KPM unfolded spectral function")
        options.setdefault("fermi_energy", result.fermi_energy
                           if result.fermi_energy is not None else result.homo)
        return run_kpm_unfolded(self.system, self.pseudos, result.density, primitive_lattice,
                                kpoints, calculation=self.calculation,
                                **self._call_options(run_kpm_unfolded, result, options,
                                                     exclude=SCF_ONLY_OPTIONS))

    def get_kpm_conductivity(self, **options):
        """The absorptive optical conductivity by the kernel polynomial method.

        Kubo-Greenwood from two-index Chebyshev moments of ``H(k)`` and the
        velocity ``dH/dk``, with no bands computed. Returns the
        :class:`~defuqumat.kpm.conductivity.KPMConductivity`, in Hartree atomic
        units, which keeps the moments.
        """
        from defuqumat.kpm.conductivity import run_kpm_conductivity

        result = self._ground_state("a KPM optical conductivity")
        # The SCF's level, a pair under a constrained moment; with fixed
        # occupations N is set at the HOMO and the level put mid-gap by the entry
        # point (a constrained fixed run is left to its error)
        if self.calculation.two_fermi_energies:
            if result.fermi_energy is not None:
                options.setdefault("fermi_energy",
                                   (result.fermi_energy_up, result.fermi_energy_down))
        elif result.fermi_energy is not None:
            options.setdefault("fermi_energy", result.fermi_energy)
        else:
            options.setdefault("reference_energy", result.homo)
        return run_kpm_conductivity(self.system, self.pseudos, result.density,
                                    calculation=self.calculation,
                                    **self._call_options(run_kpm_conductivity, result,
                                                         options, exclude=SCF_ONLY_OPTIONS))

    def get_pdos(self, grid=None, **options):
        """The projected density of states, with Löwdin charges and spilling.

        Returns the :class:`~defuqumat.workflows.pdos.ProjectedDOS`; its NSCF
        states are left on :attr:`pdos_states`.
        """
        from defuqumat.workflows.pdos import run_pdos

        result = self._ground_state("a projected density of states")
        pdos, states = run_pdos(self.system, self.pseudos, result, grid=grid,
                                calculation=self.calculation,
                                **self._defaults_for(run_pdos, options))
        self.pdos_states = states
        return pdos

    def get_band_projections(self, kpoints=None, **options):
        """The orbital weight of every band along a k-path ("fat bands").

        ``kpoints`` is a path as :meth:`get_bands` takes it. Returns the
        :class:`~defuqumat.workflows.pdos.BandProjections`, whose ``select``
        sums the weights of an atom, a shell or an orbital, ``(nspin, nk,
        nbnd)``. ``spin_axis`` is :meth:`get_pdos`' (``"local"`` by default on
        a spin spiral, its axes taken from the ground state).
        """
        from defuqumat.workflows.pdos import run_band_projections

        result = self._ground_state("the projections along a band path")
        return run_band_projections(
            self.system, self.pseudos, result,
            kpoints=resolve_kpoints(kpoints, self.system.cell),
            calculation=self.calculation,
            **self._defaults_for(run_band_projections, options))

    # ------------------------------------------------------------------
    # derivatives of the energy
    # ------------------------------------------------------------------

    def get_forces(self, method=None):
        """The forces on the atoms, by ``jax.grad`` of the energy by default."""
        from defuqumat.forces import compute_forces

        result = self._ground_state("the forces")
        return compute_forces(self.calculation, result, method=method)

    def get_stress(self, method=None, terms: bool = False):
        """The stress tensor.

        An SCF run with ``tstress`` has already computed it, and that result is
        returned rather than differentiated a second time.
        """
        from defuqumat.stress import compute_stress

        result = self._ground_state("the stress")
        if result.stress is not None and method is None and not terms:
            return result.stress
        return compute_stress(self.calculation, result, method=method,
                              terms=terms)

    def get_relax(self, variable_cell: bool = False, **options):
        """Relax the geometry, and return the whole optimisation.

        ``variable_cell`` relaxes the cell with the atoms at an applied
        pressure -- QE's ``vc-relax``, whose result carries the Pulay error of
        the frozen basis beside the relaxed structure.

        This does **not** move *this* calculator: its cached ground state still
        belongs to the geometry it was built for. :meth:`relaxed` gives the
        calculator at the endpoint.

        The previous relaxation is dropped before the new one starts, for the
        reason :meth:`get_scf` gives: it holds every ionic step's converged
        wavefunctions, and a rebind releases nothing until the call returns.

        **Under a Hubbard U the first step starts from the cached ground
        state's** ``ns`` when the call names no ``starting_ns``: a seeded state
        (``get_scf(starting_ns=...)``) is the solution the relaxation should
        follow, and the first step otherwise restarts from ``init_ns``. Every
        later step starts from the step before (``PLAN.md`` P214).
        ``starting_ns=None`` asks for the cold start of ``pw.x`` (``init_ns``).
        """
        run = _relax_entry_point(variable_cell)
        merged = self._defaults_for(run, options)
        start = self._relax_start(merged)
        self._relax = self._relax_options = None
        self._relax = run(self.system, self.pseudos,
                          calculation=self.calculation, **merged, **start)
        self._relax_variable_cell = variable_cell
        # The key, for :meth:`relaxed`'s cache test. ``get_relax`` itself always
        # reruns, so this is the only thing that reads it. The start is in it,
        # since a later ``get_scf(starting_ns=...)`` changes what step 1 starts
        # from (``REVIEW.md`` of Stage 8, finding 5).
        self._relax_options = merged
        self._relax_start_ns = start.get("starting_ns")
        return self._relax

    def _relax_start(self, merged: dict) -> dict:
        """``{"starting_ns": ns}`` of a cached converged DFT+U state, unless the call names one."""
        ns = getattr(self._scf, "ns", None)
        if ("starting_ns" not in merged and ns is not None
                and getattr(self._scf, "converged", False)):
            return {"starting_ns": ns}
        return {}

    def relaxed(self, variable_cell: bool = False, **options) -> "Calculator":
        """A new calculator at the relaxed geometry, with its SCF cached.

        The endpoint of :meth:`get_relax` as an object one can go on computing
        with::

            phonons = calc.relaxed().get_phonons()

        A relaxation already converged an SCF at its final geometry, so that
        result is carried across rather than recomputed -- **when it is a
        result in the relaxed geometry's own basis**, which is not the same
        thing and was not checked.

        A variable-cell relaxation with ``final_scf=False`` and the default
        ``treinit_gvectors=False`` leaves ``VCRelaxResult.scf`` as the last SCF
        *of the relaxation*, and that ran through ``Calculation.at_cell``,
        which freezes the FFT grid and the sphere's Miller indices at the
        starting cell, ``scale_h.f90`` fashion. Carrying it here put those
        wavefunctions in front of a ``Calculation`` enumerated on the relaxed
        cell: a shape error where ``npwx`` differs, and a silently wrong force,
        stress, phonon or dielectric tensor where the two counts happen to
        coincide, since the Miller indices still differ. With
        ``treinit_gvectors=True`` there is no such gap -- every ionic step
        built its own ``Calculation`` at its own cell -- which is why the test
        is :attr:`~defuqumat.workflows.vc_relax.VCRelaxResult.scf_in_relaxed_basis`
        and not ``final_scf`` alone.

        Where it does not hold the derived calculator simply starts with an
        empty cache and converges its own SCF, which is what it would have done
        had the relaxation never run. Nothing is lost but the reuse, and the
        alternative was a wrong number.
        """
        # **Keyed by the options, like every other slot on this facade.** A
        # second ``relaxed(forc_conv_thr=1e-5, nstep=100)`` after a plain
        # ``relaxed()`` used to return the calculator built on the *loose*
        # relaxation and never pass either option to ``run_relax``, with nothing
        # on the result saying which relaxation it came from -- and what is
        # computed next, a dynamical matrix above all, then sits at a geometry
        # carrying the default relaxation's residual forces, where the acoustic
        # sum rule is an atom-sum identity and blind to exactly that.
        merged = self._defaults_for(_relax_entry_point(variable_cell), options)
        start = self._relax_start(merged).get("starting_ns")
        if (self._relax is None
                or self._relax_variable_cell != variable_cell
                or not _same_options(merged, self._relax_options)
                or not _same_start(start, self._relax_start_ns)):
            self.get_relax(variable_cell=variable_cell, **options)
        result = self._relax
        if not result.converged:
            raise ValueError(
                "the relaxation did not converge, so there is no relaxed "
                "geometry to build a calculator on. Read get_relax()'s own "
                "result to see how far it got"
            )
        in_basis = getattr(result, "scf_in_relaxed_basis", True)
        return self._derived(result.system,
                             scf=result.scf if in_basis else None)

    # ------------------------------------------------------------------
    # linear response
    # ------------------------------------------------------------------

    def get_band_velocities(self, kpoints=None, **options):
        """``d(eps)/dk`` for every band, from one ``jvp`` of ``H(k)``.

        The velocity operator is P24's first layer and the thing a Fermi
        velocity or an effective mass is read off. ``kpoints`` computes them
        somewhere other than the ground state's own grid -- a band path,
        typically -- which is an NSCF diagonalisation followed by the same
        operator.

        The overlap carries a velocity too, so what is returned is
        ``<psi|dH/dk - eps dS/dk|psi>`` and not the bare ``dH/dk``.
        """
        from defuqumat.response.velocity import band_velocities

        result = self._ground_state("the band velocities")
        return band_velocities(
            self.calculation, result,
            kpoints=resolve_kpoints(kpoints, self.system.cell),
            **self._defaults_for(band_velocities, options,
                                 exclude=SCF_ONLY_OPTIONS),
        )

    def get_effective_mass(self, kpoint, **options):
        """``(1/m*)_ab = (1/2) d^2 eps_n/dk_a dk_b`` at one k-point, in 1/m_e.

        ``kpoint`` is in crystal coordinates and the tensor that comes back is
        cartesian. The first derivative is the velocity operator's ``jvp`` and
        the second is one central difference of it, so this costs an NSCF over
        a thirteen-point stencil and nothing else. Bands inside a degenerate
        multiplet are refused individually and reported as the multiplet's
        invariant sum.
        """
        from defuqumat.response.effmass import effective_mass

        result = self._ground_state("the effective mass")
        return effective_mass(
            self.calculation, result, kpoint,
            **self._defaults_for(effective_mass, options,
                                 exclude=SCF_ONLY_OPTIONS),
        )

    def get_angular_momenta(self, **options):
        """``<L>``, ``<S>`` and ``<J>`` on every atom, in units of ``hbar``.

        The site decomposition ``pw.x`` has no counterpart for -- ``lorbm``
        gives the *cell's* orbital magnetization and nothing per atom. ``<L>``
        is quenched to zero without spin-orbit coupling, so a nonzero one is a
        statement about the coupling rather than about the projector set.
        """
        from defuqumat.projwfc.angular_momentum import angular_momenta

        result = self._ground_state("the site angular momenta")
        return angular_momenta(
            self.calculation, result,
            **self._defaults_for(angular_momenta, options,
                                 exclude=SCF_ONLY_OPTIONS),
        )

    def get_dielectric_tensor(self, **options):
        """``epsilon_infinity`` by the Sternheimer route -- no empty states."""
        from defuqumat.response.efield import dielectric_tensor

        result = self._ground_state("the dielectric tensor")
        merged = self._defaults_for(dielectric_tensor, options, exclude=SCF_ONLY_OPTIONS)
        # the callee's own default, written out so that get_born_charges'
        # explicit born_charges=True keys the same slot
        merged.setdefault("born_charges", True)
        keep = not merged.get("keep_internals", False)
        if keep and self._dielectric is not None and _same_options(
                merged, self._dielectric_options):
            return self._dielectric
        self._dielectric = self._dielectric_options = None
        tensor = dielectric_tensor(
            self.calculation, result.wavefunctions, result.eigenvalues,
            result.density, result.becsum, **merged,
        )
        if keep:
            self._dielectric, self._dielectric_options = tensor, merged
        return tensor

    def get_born_charges(self, **options):
        """The Born effective charges ``Z* = dF/dE``, as a ``(nat, 3, 3)``.

        They come with the dielectric tensor -- both are the response to the
        same field -- so this solves once and returns the charges.
        """
        options.setdefault("born_charges", True)
        tensor = self.get_dielectric_tensor(**options)
        if tensor.born_charges is None:
            raise ValueError(
                "the dielectric solve was asked for no Born charges "
                "(born_charges=False), so there are none to return"
            )
        return tensor.born_charges

    def get_phonons(self, method=None, **options):
        """The dynamical matrix at ``Gamma``, and the modes it diagonalises to.

        ``method=None`` (or ``'linear'``) is the linear response,
        :func:`~defuqumat.response.phonon.dynamical_matrix`. ``'finite'`` takes
        the force constants by central differences of the forces of displaced
        ground states, :func:`~defuqumat.workflows.finite_phonons.
        run_finite_phonons`: one SCF per displacement, so it runs wherever the
        forces run (DFT+U included), and gives the analytic part only. Its
        displaced runs are made on this crystal's grid under ``nosym``, a
        calculator derived with this one's options, and take the input's SCF
        settings except ``conv_thr``, whose default is the route's own
        (:data:`~defuqumat.workflows.finite_phonons.CONV_THR`).
        """
        if method == "finite":
            return self._finite_phonons(options)
        if method not in (None, "linear"):
            raise ValueError(f"unknown phonon method {method!r}; expected None, "
                             "'linear' or 'finite'")
        from defuqumat.response.phonon import dynamical_matrix

        result = self._ground_state("the dynamical matrix")
        return dynamical_matrix(
            self.calculation, result.wavefunctions, result.eigenvalues,
            result.density, result.becsum,
            **self._defaults_for(dynamical_matrix, options,
                                 exclude=SCF_ONLY_OPTIONS),
        )

    def _finite_phonons(self, options: dict):
        """:func:`~defuqumat.workflows.finite_phonons.run_finite_phonons` on the cache.

        The displaced runs use a calculator derived on ``system.without_symmetry()``
        (this one's options), or this calculator's own ``Calculation`` when it
        uses no symmetry, and the input's SCF settings but ``conv_thr``.
        """
        from defuqumat.workflows.finite_phonons import CONV_THR, run_finite_phonons

        result = self._ground_state("the finite-displacement phonons")
        displaced = (self.calculation if not self.calculation.use_symmetry
                     else self._derived(self.system.without_symmetry()).calculation)
        shared = self._shared_scf_options(
            withheld=("conv_thr",), workflow="get_phonons(method='finite')",
            named=options)
        # The route's threshold, or the input's where that is tighter.
        if "conv_thr" not in options and "conv_thr" in self.defaults:
            shared["conv_thr"] = min(float(self.defaults["conv_thr"]), CONV_THR)
        return run_finite_phonons(
            self.system, self.pseudos, result, calculation=self.calculation,
            displaced_calculation=displaced, **{**shared, **options})

    def get_phonons_at_q(self, q=(0.0, 0.0, 0.0), **options):
        """The dynamical matrix at one wavevector ``q``, and its frequencies.

        ``q`` is in crystal coordinates of the reciprocal lattice unless
        ``q_cartesian = True``, which reads it in the ``2 pi / alat`` units
        ``ph.x`` prints. ``q = 0`` is the same physics as :meth:`get_phonons`
        through a second plane-wave sphere, so it is a regression rather than a
        second way of asking **at one ``tr2``**; away from the zone centre it is
        the only route. The defaults differ: this route converges its loop at
        ``tr2 = 1e-16`` with the CG threshold capped, :meth:`get_phonons` at
        ``tr2 = 1e-18`` under the bare schedule (since 2026-10-15), and on
        silicon that is 4.37 against 4.33 cm^-1 in the acoustic residue, where
        a finite difference of the energy gives 4.33 (``OPEN.md`` Part XXVII
        item 1). :meth:`get_phonons` with ``tr2 = 1e-14`` is ``ph.x``'s stop,
        ``tr2_ph``, and gives 5.68 there.
        """
        from defuqumat.response.phononq import dynamical_matrix_at_q

        result = self._ground_state("the dynamical matrix at q")
        return dynamical_matrix_at_q(
            self.calculation, result.wavefunctions, result.eigenvalues,
            result.density, result.becsum, q=q,
            **self._defaults_for(dynamical_matrix_at_q, options,
                                 exclude=SCF_ONLY_OPTIONS),
        )

    def get_electron_phonon(self, q=(0.0, 0.0, 0.0), **options):
        """The coupling of the phonons at ``q`` to the Fermi surface.

        ``ph.x``'s ``electron_phonon = 'simple'``: the matrix elements
        ``<psi_(k+q)| dV_q |psi_k>``, the linewidth ``gamma_(q nu)`` and the
        dimensionless ``lambda_(q nu)`` at each broadening of the double delta.
        ``q`` as :meth:`get_phonons_at_q` reads it. A metal only.
        """
        from defuqumat.response.elph import electron_phonon_at_q

        result = self._ground_state("the electron-phonon coupling")
        return electron_phonon_at_q(
            self.calculation, result.wavefunctions, result.eigenvalues,
            result.density, result.becsum, q=q,
            **self._defaults_for(electron_phonon_at_q, options,
                                 exclude=SCF_ONLY_OPTIONS),
        )

    def get_raman_tensors(self, **options):
        """``d(epsilon)/d(tau)``: the Raman tensor of each atom."""
        from defuqumat.response.nonlinear import raman_tensors

        result = self._ground_state("the Raman tensors")
        return raman_tensors(
            self.calculation, result,
            **self._defaults_for(raman_tensors, options,
                                 exclude=SCF_ONLY_OPTIONS),
        )

    def get_vibrational_spectrum(self, **options):
        """Per-mode Raman and infrared activities -- what a spectrum plots."""
        from defuqumat.response.spectra import vibrational_spectrum

        result = self._ground_state("a vibrational spectrum")
        return vibrational_spectrum(
            self.calculation, result,
            **self._defaults_for(vibrational_spectrum, options,
                                 exclude=SCF_ONLY_OPTIONS),
        )

    def get_strain_response(self, **options):
        """The first-order response to a homogeneous strain.

        Cached, because both the elastic constants and the electrostriction are
        built from it, and it is the expensive half of either.

        ``options`` recomputes, and the old response is released first: it is
        six distinct ``(nk, nocc, npwx)`` blocks -- the ``(3, 3)`` array of
        ``dpsi`` after symmetrisation -- so holding it while its replacement is
        built doubles the largest thing this calculator owns.

        **The slot is keyed by the options that filled it**, which is the
        facade's rule for its one cache and what ``_scf`` and ``_ultracell``
        already do. Testing ``or options`` instead let a *later* call with no
        options reuse whatever an earlier call with them had produced: a slot
        filled at ``tr2 = 1e-6`` came straight back out of
        :meth:`get_elastic_constants`, which asks for the response with no
        options at all, and nothing on the result said which tolerance it had
        been built at.

        The multiplets of ``deigenvalues`` are grouped at the SCF states'
        tolerance with the empty-band floor, as the band velocities are. Not at
        ``max(5 ethr, 1e-10)``: a symmetry pair's split on a ``nosym`` SCF is
        set by the SCF residual, since the density is symmetric only to
        ``conv_thr``, and read 5.3e-7 Ry at ``conv_thr = 1e-9`` and 8.8e-8 at
        1e-14, where the per-band shifts moved by 0.4 to 0.7 under a rotation
        inside the pair (``PLAN.md`` P151).
        """
        from defuqumat.response.strain import strain_response

        from defuqumat.solvers.davidson import resolve_degeneracy_tol

        result = self._ground_state("the strain response")
        merged = self._defaults_for(strain_response, options,
                                    exclude=SCF_ONLY_OPTIONS)
        merged.setdefault("degeneracy_tol", resolve_degeneracy_tol(
            0.0, getattr(result, "ethr", None), empty_floor=True))
        if self._strain_response is not None and _same_options(
            merged, self._strain_response_options
        ):
            return self._strain_response
        self._strain_response = self._strain_response_options = None
        self._strain_response = strain_response(
            self.calculation, result.wavefunctions, result.eigenvalues,
            result.density, result.becsum, **merged,
        )
        self._strain_response_options = merged
        return self._strain_response

    def get_elastic_constants(self, **options):
        """``C_ijkl``, the stress differentiated along the strain response."""
        from defuqumat.response.elastic import elastic_constants, strain_route

        result = self._ground_state("the elastic constants")
        response = self.get_strain_response(
            **strain_route(self.calculation, result.wavefunctions))
        # The stop of the cached state, off the state itself: it may have been
        # converged by an explicit ``get_scf(conv_thr=...)`` or by a relaxation,
        # neither of which this calculator's ``conv_thr`` describes.
        return elastic_constants(
            self.calculation, result.wavefunctions, result.eigenvalues,
            result.density, response,
            **{"ground_state_conv_thr": getattr(result, "conv_thr", None),
               **self._defaults_for(elastic_constants, options,
                                    exclude=SCF_ONLY_OPTIONS)},
        )

    def get_piezoelectric_tensor(self, **options):
        """``e_(k)ij``: the clamped-ion piezoelectric tensor, in C/m^2."""
        from defuqumat.response.piezo import (
            piezoelectric_tensor,
            require_a_piezoelectric_tensor,
        )

        merged = self._defaults_for(piezoelectric_tensor, options,
                                    exclude=SCF_ONLY_OPTIONS)
        # Refused on the input, before the implicit SCF rather than after it,
        # with the same drift and exemption the entry point is about to get.
        require_a_piezoelectric_tensor(
            self.system, merged.get("kmesh_drift"),
            allow_a_coarse_mesh=bool(merged.get("allow_a_coarse_mesh", False)),
            pseudos=self.pseudos,
        )
        result = self._ground_state("the piezoelectric tensor")
        return piezoelectric_tensor(self.calculation, result, **merged)

    def get_piezoelectric_kmesh_ladder(self, **options):
        """``e_(k)ij`` at a ladder of k-meshes, which is the check it has none of.

        Every statement the piezoelectric tensor makes about itself is blind to
        the Brillouin-zone sum -- the routes share one field response and the
        ``Z*`` anchor is the same assembly in another coordinate -- so a
        committed-quality mesh returned a number thirteen per cent out and said
        nothing. This runs a fresh ground state and response per mesh and
        reports what the last step moved. It is the whole calculation over again
        per rung, so reach for ``method='zstar_eu'`` on an augmented dataset.
        """
        from defuqumat.workflows.piezo_ladder import piezoelectric_kmesh_ladder

        # ``startingwfc`` is the one SCF-only option let through: its spelling
        # collides with nothing in the response the ``**options`` reach, and the
        # ladder names it for its rungs' ``run_scf``.
        return piezoelectric_kmesh_ladder(
            self.system, self.pseudos,
            **self._defaults_for(piezoelectric_kmesh_ladder, options,
                                 exclude=SCF_ONLY_OPTIONS - {"startingwfc"}),
        )

    def get_electrostriction(self, **options):
        """``d(chi)/d(strain)`` and the four electrostriction tensors.

        The strain response cached by :meth:`get_strain_response` is **not**
        handed on: it is solved on the SCF states, and ``electrostriction``
        takes its primal states from a refinement of them, so the pair would
        belong to two different bases, which inside a degenerate occupied
        multiplet is an arbitrary rotation (audit 2026-11-15, ``strain`` F1).
        It solves its own on the refined states, one strain response more.
        A ``strain=`` the caller passes is still used as given.
        """
        from defuqumat.response.electrostriction import electrostriction

        result = self._ground_state("the electrostriction tensors")
        return electrostriction(
            self.calculation, result,
            **self._defaults_for(electrostriction, options,
                                 exclude=SCF_ONLY_OPTIONS),
        )

    def get_absorption(self, frequencies, **options):
        """An optical absorption spectrum, by a sum over states plus a Dyson
        solve with an exchange-correlation kernel from the registry."""
        from defuqumat.workflows.tddft import run_absorption

        result = self._ground_state("an absorption spectrum")
        return run_absorption(
            self.system, self.pseudos, result.density, frequencies,
            calculation=self.calculation,
            **self._call_options(run_absorption, result, options,
                                 exclude=SCF_ONLY_OPTIONS)
        )

    def get_optical_conductivity(self, **options):
        """``sigma_ab(omega)``, the Kerr angle and the anomalous Hall conductivity.

        The whole complex tensor, interband plus Drude. Its **antisymmetric**
        part is what needs magnetism and spin-orbit coupling at the same time,
        and is what a magneto-optical Kerr measurement reads; the result
        carries ``.kerr`` in degrees and ``.hall_conductivity`` in S/cm.
        """
        from defuqumat.workflows.conductivity import run_conductivity

        result = self._ground_state("the optical conductivity")
        return run_conductivity(
            self.system, self.pseudos, result.density,
            calculation=self.calculation,
            **self._call_options(run_conductivity, result, options,
                                 exclude=SCF_ONLY_OPTIONS)
        )

    def get_hubbard_u(self, supercell=(1, 1, 1), alphas=None,
                      background: str = "neutral", **options):
        """The Hubbard ``U`` of this run's projectors, by linear response.

        Cococcioni and de Gironcoli's method in a ``supercell`` of this cell: the
        bare and the screened response of every shell's occupation to a shift
        ``alpha`` (eV) of one shell (``None`` is ``DEFAULT_ALPHAS``, -0.1, -0.05,
        0.05 and 0.1 eV), and ``U = (chi0^-1 - chi^-1)_II``, with the
        neutral background of the paper by default -- see
        :func:`defuqumat.workflows.hubbard_u.hubbard_u_response`, which returns
        the :class:`~defuqumat.workflows.hubbard_u.HubbardResponse` with the
        slopes, their linearity, the matrices and ``.U``. The ``HUBBARD`` card of
        the input names the shells and the projectors; its values of ``U`` are
        not used, since the response is measured on the ground state without
        ``U``. Needs a calculator read from an input (``from_file``,
        ``from_text``, ``from_keywords``).
        """
        from defuqumat.workflows.hubbard_u import DEFAULT_ALPHAS, hubbard_u_response

        if self.source_input is None:
            raise ValueError(
                "get_hubbard_u writes the input of a supercell, so it needs a "
                "calculator read from an input (from_file, from_text or "
                "from_keywords); this one was built from a System or derived by a "
                "with_* method")
        conv_thr = options.pop("conv_thr", min(1.0e-10, self.defaults.get("conv_thr", 1.0)))
        diago_thr_init = options.pop("diago_thr_init", 1.0e-10)
        verbose = options.pop("verbose", False)
        shared = self._shared_scf_options(
            withheld=("nbnd", "conv_thr"), workflow="get_hubbard_u", named=options,
            cure="Every perturbed run starts from the supercell's ground state")
        return hubbard_u_response(
            self.system, self.source_input, self.pseudos, supercell,
            DEFAULT_ALPHAS if alphas is None else alphas, background=background,
            conv_thr=conv_thr, diago_thr_init=diago_thr_init, verbose=verbose,
            scf_options={**shared, **options})

    def get_quantum_metric(self, **options):
        """The quantum metric ``g_ab(k)`` and the localization tensor of an insulator.

        The real part of the quantum geometric tensor of the occupied bands, in
        bohr^2, on the k-set; its zone average per electron is
        ``.localization_tensor``, Resta's ``<r_a r_b>_c``, and
        ``.spread_invariant`` is Marzari and Vanderbilt's ``Omega_I``.
        ``method="overlap"`` takes it from neighbour overlaps on a uniform
        mesh, with no sum over empty states.
        """
        from defuqumat.workflows.geometry import run_quantum_metric

        result = self._ground_state("the quantum metric")
        return run_quantum_metric(
            self.system, self.pseudos, result.density,
            calculation=self.calculation,
            **self._call_options(run_quantum_metric, result, options,
                                 exclude=SCF_ONLY_OPTIONS)
        )

    def get_wannier(self, num_wann: int | None = None, projections="auto", **options):
        """Maximally localized Wannier functions, ``pw2wannier90.x`` and ``wannier90.x``.

        ``projections`` are Wannier90 projection lines (``["Si:sp3"]``);
        ``num_bands`` above ``num_wann`` disentangles, with the windows
        ``dis_win`` and ``dis_froz`` in eV. ``projections="auto"`` (the
        default) takes the pseudo-atomic orbitals of every atom instead and
        chooses the frozen and the dropped states by their projectability onto
        them (Qiao, Pizzi and Marzari's PDWF), with ``num_wann`` the number of
        orbitals. ``projections="scdm"`` takes the selected columns of the
        density matrix at Gamma (``pw2wannier90``'s ``scdm_proj``), with
        ``scdm_mu`` and ``scdm_sigma`` from the erfc fit of the projectability
        when they are not given. The result carries the centres and spreads, the hoppings
        ``H_mn(R)`` and the interpolated bands (``.bands(kpoints)``), the
        onsite block of one atom (``.onsite(atom)``, and ``.rotated(frame)`` on
        it for local axes), and writes the matrices for ``wannier90.x``
        (``.write_w90(prefix)``) and ``H(R)`` as ``_hr.dat`` (``.write_hr(path)``).
        At ``nspin = 2`` each call is one channel, ``spin = 0`` or ``1``.
        The space group of the run is imposed (Wannier90's ``site_symmetry``)
        whenever the input allows it, and ``.write_w90`` then also writes the
        ``.dmn`` file: ``symmetry=None``, the default, otherwise runs without it
        and warns with the reason (``.symmetry_fallback``), ``symmetry=True``
        gives that reason as an error, and ``symmetry=False`` turns it off.
        """
        from defuqumat.workflows.wannier import run_wannier

        result = self._ground_state("Wannier functions")
        if isinstance(projections, str) and "fermi_energy" not in options:
            # The edge of the energy-frozen part: the Fermi level of a smeared
            # run (the channel's own under a fixed moment), none for an insulator.
            spin = options.get("spin")
            level = result.fermi_energy
            if level is None and spin is not None:
                level = (result.fermi_energy_up, result.fermi_energy_down)[int(spin)]
            options = dict(options, fermi_energy=level)
        return run_wannier(
            self.system, self.pseudos, result.density,
            num_wann=num_wann, projections=projections,
            calculation=self.calculation,
            **self._call_options(run_wannier, result, options,
                                 exclude=SCF_ONLY_OPTIONS)
        )

    def get_exchange(self, num_wann, projections, **options):
        """The exchange ``J_ij`` of a collinear state, by the magnetic force theorem.

        The two spin channels are wannierised on the same ``projections``
        (projection only by default), and ``J`` is the second derivative of the
        band energy when the exchange fields of two atoms turn: by default each
        atom's onsite block of ``H_up - H_dn``, its elements to the ligands and
        half of those to other sites (``vertex="bond"``; ``"onsite"`` turns the
        block alone). The convention is ``E = E_0 - sum_pairs J e_i.e_j``
        with unit vectors and each pair once, so a positive ``J`` is
        ferromagnetic. The result has the bonds (``.bonds()``, ``.shells()``),
        ``J(q)`` (``.jq(points)``, ``.along(path)``), the Luttinger-Tisza bound
        and the orbital tables, and the numbers that accept the basis. The
        windows are in eV as for :meth:`get_wannier`. The refusals
        (:func:`~defuqumat.workflows.exchange.require_an_exchange_regime`, a
        held orbital order and ``num_iter > 0`` among them) fire before the SCF.
        """
        from defuqumat.workflows.exchange import require_an_exchange_regime, run_exchange

        # every refusal that needs only the arguments, before the SCF
        require_an_exchange_regime(self.calculation, projections,
                                   options.get("engine_options"),
                                   bool(options.get("accept_minimisation", False)),
                                   options.get("exclude_bands"),
                                   options.get("num_bands") or num_wann)
        result = self._ground_state("the exchange")
        return run_exchange(
            self.system, self.pseudos, result.density,
            num_wann=num_wann, projections=projections,
            fermi_energy=result.fermi_energy, calculation=self.calculation,
            **self._call_options(run_exchange, result, options,
                                 exclude=SCF_ONLY_OPTIONS)
        )

    def get_landau_levels(self, B=None, flux=None, route="peierls", wannier=None,
                          geometry="torus", width=None, nlevels=None, kappa=((0.0, 0.0),),
                          dirac=None, zeeman=False, nbnd=None, N1=None, **options):
        """Landau levels in a uniform orbital magnetic field along ``a3``.

        ``route="peierls"`` (the default) puts the field on the Wannier
        hoppings by Peierls substitution (:func:`~defuqumat.workflows.landau.
        run_landau_levels`), on a magnetic torus or a ``ribbon``: ``B`` in tesla
        is rounded to the nearest flux ``p/q`` per cell, or ``flux = (p, q)`` is
        given, and the flux and the field used are on the result. ``wannier``
        is a :meth:`get_wannier` result; without one, ``get_wannier(**options)``
        is run first. ``dirac=True`` compares the ladder with the Dirac formula
        at the velocity read from the zero-field bands. A set with no ``edge``
        (explicit projections) is centred from the ground state's Fermi level.
        On a ribbon, ``kappa2`` places the orbit: its centre is about
        ``q (K2 - kappa2)`` cells from the first one, so a ribbon narrower
        than ``q`` cells holds bulk levels only for ``kappa2`` near the
        valley's ``K2``.

        ``route="ultracell"`` is the magnetic ultracell of Wang and Vafek
        (:func:`~defuqumat.workflows.landau_ultracell.run_magnetic_ultracell`),
        at ``flux`` only, ``q <= 100`` and a given ``nbnd``. Its default
        refuses: the hybrid basis of an entangled band set is not localized
        and the assembled matrix is not Hermitian to 1e-8, which it says.
        With ``trials=`` and ``N=`` (forwarded by name) in place of ``nbnd`` it
        runs on the projected trial basis (P176, step 3).

        ``nlevels`` is 40 on the Peierls route and the ultracell's own default
        there, and ``dirac`` is ``True`` on the Peierls route when not given.
        ``energy``, ``qmax``, ``cutoff``, ``degeneracy_tol``, ``vectors`` and
        ``bonds`` reach :func:`~defuqumat.workflows.landau.run_landau_levels`
        by name; any other option goes to :meth:`get_wannier`, and with
        ``wannier=`` given it is refused, since nothing would read it.

        Refused by name: ``zeeman=True`` on both routes, spinors, ``nspin = 2``,
        ultrasoft and PAW, DFT+U, spirals, meta-GGA and gamma-only storage, and
        each route's options given to the other.
        """
        from defuqumat.magnetic.conventions import refuse_regime

        refuse_regime(self.system, self.pseudos, "Landau levels")
        return _landau_levels(self, B, flux, route, wannier, geometry, width, nlevels,
                              kappa, dirac, zeeman, nbnd, N1, options)

    def get_magnetic_bands(self, flux=(1, 1), kmesh=(2, 2), nbnd=None, scf=False,
                           chern=False, local_only=False, conv_thr=None, **options):
        """Magnetic Bloch bands of the crystal at a flux ``p/q`` per cell, on plane waves.

        The exact route of Lu et al. (PRL 135, 196401 (2025)): the magnetic
        cell of ``q`` chemical cells along ``a1``, the field along ``a3``, the
        full Hamiltonian with GIPAW-dressed projectors
        (:func:`~defuqumat.workflows.magnetic_bands.run_magnetic_bands`) on
        the zero-field potential. ``kmesh`` is the mesh of the magnetic zone,
        ``nbnd`` the magnetic bands (required), ``chern=True`` gives the Chern
        number of each isolated group. ``scf=True`` runs the self-consistent
        field in the field instead (:func:`~defuqumat.magnetic.fold.
        run_magnetic_scf`, ``N2`` a multiple of ``q``), from the zero-field
        density. The memory of one k-point is estimated before the run, and
        the run is refused above the limit. ``conv_thr`` (1e-8 if not given)
        is the SCF's and is refused without ``scf=True``, where the band
        solve's threshold is ``ethr``; ``chern`` and ``local_only`` are the
        band route's and are refused with ``scf=True``.
        """
        from defuqumat.magnetic.fold import run_magnetic_scf
        from defuqumat.workflows.magnetic_bands import run_magnetic_bands

        _magnetic_bands_door(self, nbnd, scf, chern, local_only, conv_thr)
        state = None if options.get("free") else self._ground_state("magnetic Bloch bands")
        if scf:
            return run_magnetic_scf(self.system, self.pseudos, state, flux=flux, kmesh=kmesh,
                                    nbnd=nbnd, conv_thr=1e-8 if conv_thr is None else conv_thr,
                                    calculation=self.calculation, **options)
        return run_magnetic_bands(self.system, self.pseudos, state, flux=flux, kmesh=kmesh,
                                  nbnd=nbnd, chern=chern, local_only=local_only, **options)

    def get_magnetizability(self, kmesh=(2, 6, 6), nbnd=None, conv_thr=1e-8, **options):
        """The orbital magnetizability of an insulator, by finite differences in the field.

        Lu et al.'s route: three self-consistent runs at ``-1``, ``0`` and
        ``+1`` flux quantum per cell on the same magnetic box, and ``chi =
        -(E+ - 2 E0 + E-)/dB^2`` (:func:`~defuqumat.magnetic.fold.
        run_magnetizability`). Returns the
        :class:`~defuqumat.magnetic.fold.Magnetizability`: ``chi_per_unit`` in
        1e-6 cm^3/mol per ``atoms_per_unit`` atoms (two by default),
        ``chi_per_atom``, the three energies and ``asymmetry = E(+) - E(-)``.
        The cell is the supercell the field is applied to, so the field step
        is one flux quantum through it. The asymmetry sees a defect that breaks
        ``H(-A) = H(A)^*`` and not one even in the flux; on a box even along an
        axis it is not zero either (P177).
        """
        from defuqumat.magnetic.conventions import refuse_regime
        from defuqumat.magnetic.fold import run_magnetizability

        if nbnd is None:
            raise ValueError("get_magnetizability needs nbnd, the bands of the cell (an insulator)")
        # before the zero-field SCF, which a refused regime would pay for (audit docs-holes F3)
        refuse_regime(self.system, self.pseudos, "The magnetizability")
        return run_magnetizability(self.system, self.pseudos,
                                   self._ground_state("a magnetizability"), kmesh=kmesh,
                                   nbnd=nbnd, conv_thr=conv_thr, calculation=self.calculation,
                                   **options)

    def get_structure_factors(self, hmax: float = 6.0, **options):
        """``F(H)``, the X-ray and magnetic structure factors of the density.

        The Fourier coefficients of the converged density and magnetization on
        the reflections a diffraction experiment measures, in electrons and in
        Bohr magnetons per cell. ``hmax`` is the cutoff on ``|H|`` in 1/bohr
        and cannot exceed ``sqrt(ecutrho)``; ``window`` is Elk's ``wsfac``,
        which rebuilds the density from a chosen energy range of states and is
        what makes the quantity a probe of bonding.

        The density is **valence-only**, so these are not the experimental
        structure factors -- except in a forbidden reflection, where the
        spherical part of every atom cancels and what is left is the bonding
        charge the pseudopotential keeps.
        """
        from defuqumat.workflows.sfac import refuse_a_spiral, run_structure_factors

        # before the SCF, which a refused spiral would pay for (audit 2026-11-20c #8)
        refuse_a_spiral(self.system)

        result = self._ground_state("structure factors")
        return run_structure_factors(
            self.system, self.pseudos, result, hmax=hmax,
            calculation=self.calculation,
            **self._call_options(run_structure_factors, result, options,
                                 exclude=SCF_ONLY_OPTIONS)
        )

    def get_stm(self, height=None, **options):
        """A Tersoff-Hamann scanning-tunnelling image of a surface.

        The tunnelling current an s-wave tip draws is the sample's local
        density of states at the tip, so the image is the density rebuilt from
        the states the bias selects -- a delta at the Fermi level with no
        ``bias`` (Elk's task 162) and the window ``[E_F, E_F + V]`` with one
        (``PP/src/stm.f90``). ``height`` is the crystal coordinate of the tip
        plane above the slab; ``mode="constant-current"`` with a ``current``
        set-point and a scan range ``heights`` in bohr returns the corrugation
        in bohr instead.

        A delta at the Fermi level wants a **denser k-grid** than the SCF's,
        which ``grid`` re-solves the bands on.
        """
        from defuqumat.workflows.stm import run_stm

        result = self._ground_state("an STM image")
        self._say_if_an_ultracell_is_waiting("an STM image", "get_ultracell_stm()")
        if height is not None:
            options = {**options, "height": height}
        return run_stm(
            self.system, self.pseudos, result, calculation=self.calculation,
            **self._call_options(run_stm, result, options,
                                 exclude=SCF_ONLY_OPTIONS)
        )

    def get_sts(self, energies=None, **options):
        """``dI/dV(r, V)``: a tunnelling spectrum, the curve beside the image.

        :meth:`get_stm` gives the local density of states at one tip energy,
        which is one picture at one bias; this is the other section of the same
        function, the curve at one place over many biases. It resolves a gap, a
        band edge or a state in the gap, none of which an image at a single
        energy shows.

        ``energies`` is the axis in Ry and has no default -- it *is* the
        measurement. ``tip`` gives the positions explicitly, one point being a
        spectrum and a row of them a line cut; ``height`` gives a whole plane
        and a map at every energy.

        Two things a spectrum treats differently from an image, both because
        ``psi(r)`` is sampled and squared rather than summed into a density: a
        **symmetry-reduced** k-set, whose spectrum is averaged over the images
        of the tip (and, for a spinor with a moment, its spin channels turned
        back; ``notes/incompat/I46.md``, ``magwedge.md``), and a tip inside an
        **augmentation sphere**, refused, where the pseudo-wavefunction is not
        the true one.
        """
        from defuqumat.workflows.stm import run_sts

        result = self._ground_state("a tunnelling spectrum")
        self._say_if_an_ultracell_is_waiting("a tunnelling spectrum",
                                             "get_ultracell_sts()")
        if energies is not None:
            options = {**options, "energies": energies}
        return run_sts(
            self.system, self.pseudos, result, calculation=self.calculation,
            **self._call_options(run_sts, result, options,
                                 exclude=SCF_ONLY_OPTIONS)
        )

    def get_qpi(self, potential, height, **options):
        """Quasiparticle interference around one impurity, by the T-matrix.

        A Gaussian scatterer of strength ``potential`` (Ry) at ``impurity`` (an
        atom index or crystal coordinates) scatters the surface's Bloch states,
        and the standing waves are read at a tip plane at ``height`` over the
        whole supercell the k-grid defines, then Fourier transformed. The
        ``readers`` are ``"ldos"`` (Tersoff-Hamann) and ``"landauer"``, the
        tip-to-``exit_height`` transmission, which weights each scattered
        state by the STM's own tunnelling matrix element.

        The k-set must be the **whole** grid, which ``grid`` builds, with one
        division along the normal; an ultrasoft or PAW dataset and a spinor run
        are refused.
        """
        from defuqumat.workflows.qpi import run_qpi

        result = self._ground_state("a QPI map")
        options = {**options, "potential": potential, "height": height}
        return run_qpi(
            self.system, self.pseudos, result, calculation=self.calculation,
            **self._call_options(run_qpi, result, options,
                                 exclude=SCF_ONLY_OPTIONS)
        )

    def get_qpi_bands(self, **options):
        """The whole-grid states for :meth:`get_qpi`, solved once.

        Pass the result as ``states=`` to :meth:`get_qpi`, so that several
        impurities, strengths or broadenings cost one band solve. ``grid``,
        ``nbnd`` and ``conv_thr`` are the band solve's.
        """
        from defuqumat.workflows.qpi import qpi_bands

        result = self._ground_state("the states of a QPI map")
        return qpi_bands(
            self.system, self.pseudos, result, calculation=self.calculation,
            **self._call_options(qpi_bands, result, options,
                                 exclude=SCF_ONLY_OPTIONS)
        )

    def get_tunnelling_states(self, **options):
        """The whole-grid states of the tunnelling routes and of QPI, solved once.

        Pass the result as ``states=`` to :meth:`get_sts`,
        :meth:`get_vertical_transport`, :meth:`get_momentum_transport` or
        :meth:`get_qpi`, so that a scan of tips, heights, exit planes, energy
        windows or impurities costs one band solve. ``grid``, ``shift``,
        ``kpoints``, ``nbnd`` and ``conv_thr`` are the band solve's, forwarded as
        the routes forward them; without a k-set these are the run's own states,
        and the states record the threshold they were solved to. Not kept on the
        calculator, since they are ``(nk, nbnd, npwx)`` on the whole grid.
        :meth:`get_stm` does not take them: its k-set is the wedge of the denser
        grid. For QPI alone, :meth:`get_qpi_bands` solves to QPI's 1e-8.
        """
        from defuqumat.workflows.transport import whole_grid_states

        result = self._ground_state("the states of a tunnelling map")
        return whole_grid_states(
            self.system, self.pseudos, result, calculation=self.calculation,
            **self._call_options(whole_grid_states, result, options,
                                 exclude=SCF_ONLY_OPTIONS)
        )

    def get_vertical_transport(self, exit_height=None, height=None, **options):
        """Tunnelling *through* a two-dimensional material, tip to substrate.

        An electron enters at a point above the material and leaves into an
        infinite plane below it, so what decides the current is the nonlocal
        Green's function between the two rather than the local density of
        states at the tip. On a material with one band to tunnel through the
        map is the Tersoff-Hamann image of :meth:`get_stm`; on a stack the
        bands interfere on the way through and it is not, which
        :attr:`~defuqumat.transport.green.VerticalTransport.interference`
        reports.

        ``exit_height`` is the substrate plane's crystal coordinate and
        ``height`` the tip plane's, with the material between them. The k-set
        must be the **whole** grid, which ``grid`` builds.

        **Both leads can be magnetic, and the names are asymmetric.** ``spin``
        and ``polarization`` describe the **substrate**, which is the opposite
        of :meth:`get_stm`, where they describe the tip; the tip's own moment is
        ``tip_spin`` / ``tip_polarization``. Given both, the map depends on the
        angle between the two moments, which is a tunnelling-magnetoresistance
        image.

        **The tip can be an orbital** (``PLAN.md`` P179): ``tip_orbital`` takes
        ``"pz"``, ``"pxy"`` (px and py as two incoherent channels, a CO tip), a d
        orbital, a dict of Chen's weights for one coherent tip state, a list of
        channels, or a preset (``"CO"``, ``"W"``, ``"Pb"``); ``match_height``
        continues the states into the vacuum from a plane, which a derivative of
        the plane-wave tail needs far from the material.
        """
        from defuqumat.workflows.transport import run_vertical_transport

        result = self._ground_state("a vertical transmission")
        self._say_if_an_ultracell_is_waiting("a vertical transmission", "get_ultracell_transport()")
        if exit_height is not None:
            options = {**options, "exit_height": exit_height}
        if height is not None:
            options = {**options, "height": height}
        return run_vertical_transport(
            self.system, self.pseudos, result, calculation=self.calculation,
            **self._call_options(run_vertical_transport, result, options,
                                 exclude=SCF_ONLY_OPTIONS)
        )

    def get_momentum_transport(self, exit_height=None, height=None, **options):
        """Which k-points the tunnelling current comes out of.

        The conjugate of :meth:`get_vertical_transport`: a **plane** tip in
        place of a point one, so the real-space map collapses and what is left
        is one weight per k-point -- which pocket of the Fermi surface an
        electron actually leaves through. It is the same object, and
        integrating the map over the tip plane gives the sum over k of this.

        Three columns come back together because they come from the same two
        Gram matrices, and the physics is in their ratio: the transmission, its
        Tersoff-Hamann limit (the substrate made structureless), and the plain
        Fermi surface. The k-set must be the **whole** grid, which ``grid``
        builds.

        A whole grid of a real slab is an hour, most of it in a band solve whose
        k loop is compiled and cannot print from inside itself, so pass
        ``report=print`` on anything that size: it says the shape of the work
        before the silence rather than after it.
        """
        from defuqumat.workflows.transport import run_momentum_transport

        result = self._ground_state("a momentum-resolved transmission")
        self._say_if_an_ultracell_is_waiting("a momentum-resolved transmission", "get_ultracell_transport(), which maps it in real space instead")
        if exit_height is not None:
            options = {**options, "exit_height": exit_height}
        if height is not None:
            options = {**options, "height": height}
        return run_momentum_transport(
            self.system, self.pseudos, result, calculation=self.calculation,
            **self._call_options(run_momentum_transport, result, options,
                                 exclude=SCF_ONLY_OPTIONS)
        )

    def get_ultracell(self, supercell, kgrid=None, **options):
        """A density or potential modulated over many unit cells at once.

        The ultra long-range method (``PLAN.md`` P88, Elk's task 700). A spin
        density wave, a screened impurity or a domain wall is a slow **envelope**
        on a crystal that is still atomically periodic, and a supercell pays the
        same price for the envelope as for the atoms. Here the unit cell's own
        Kohn-Sham states at the ``N`` folded k-points are computed **once** and
        then used as the basis for an ultracell of ``supercell = (n1, n2, n3)``
        cells, so the self-consistency runs on the envelope alone.

        ``kgrid`` samples the *ultracell's* Brillouin zone, which is ``N`` times
        smaller than the unit cell's. Left out, it is the reference's own
        ``K_POINTS`` grid divided by ``supercell``, which is the one choice the
        loop accepts: the folded set ``supercell * kgrid`` must be the grid the
        unit cell was converged on, and anything else is refused by name. ``nbnd`` is the one knob the accuracy
        depends on -- it is the size of the variational basis per folded
        k-point, and the answer converges to the real ``N``-cell supercell as it
        grows -- so pass it. ``external`` is an applied potential in Ry over the
        ultracell and ``magnetic_field`` an applied ``B(r)``. Both spin regimes
        are in: ``nspin = 2`` takes a scalar field and gives a modulation of the
        moment's *length*, and ``nspin = 4`` takes a vector one and gives a
        modulation of its *direction* -- a helix or a cycloid -- with spin-orbit
        coupling along for free, since that lives entirely in the frozen states.

        **A magnetic modulation comes from one of two places and they are
        different quantities**, because nothing in an SCF breaks spin symmetry
        on its own and the tiled state is an exact fixed point. A
        ``magnetic_field`` *drives* one, and what comes back is the Q-resolved
        susceptibility -- a response. ``seed_magnetization`` hands the loop the
        texture as its *initial condition* and the loop keeps it, which is the
        ordered state itself: a factor ``s(r)`` on the converged cell's own
        moment, scalar for ``nspin = 2`` and a vector that turns it for
        ``nspin = 4``, with ``|s| <= 1``. A noncollinear field given with no
        seed is its own seed by default, the field's direction at unit length
        (``seed_from_field``; ``False`` starts from the tiled reference).

        The atoms do not move and the local band structure cannot relax: this
        computes what a modulation does to a fixed crystal, not a different
        crystal.
        """
        from defuqumat.ultracell.driver import run_ultracell

        result = self._ground_state("an ultracell calculation")
        kgrid = _ultracell_kgrid(self.system, supercell) if kgrid is None else kgrid
        merged = self._call_options(run_ultracell, result, options,
                                    exclude=SCF_ONLY_OPTIONS)
        key = {**merged, "supercell": tuple(int(n) for n in supercell),
               "kgrid": tuple(int(m) for m in kgrid)}
        # One slot keyed by the options that filled it, for :meth:`get_scf`'s
        # reason and more so: what it holds is the frozen states at the ``N``
        # folded k-points, which is the largest array the method makes and the
        # one an image or a transmission needs afterwards.
        if self._ultracell is not None and _same_options(key, self._ultracell_options):
            return self._ultracell
        self._ultracell = self._ultracell_options = None
        self._ultracell = run_ultracell(
            self.system, self.pseudos, result, supercell, kgrid, **merged
        )
        self._ultracell_options = key
        return self._ultracell

    def _say_if_an_ultracell_is_waiting(self, quantity: str, instead: str):
        """Say which crystal is about to be imaged, when there are two.

        An ultracell result does not become the calculator's ground state --
        it is an expansion *around* one -- so a ``get_*`` that takes the ground
        state still images the **unmodulated** unit cell, correctly and
        silently. That is the right answer to the question asked and the wrong
        answer to the one usually meant, and the two are indistinguishable in a
        plot, so the alternative is named rather than left to be noticed.
        """
        if self._ultracell is None:
            return
        cells = "x".join(str(n) for n in self._ultracell.ultracell.shape)
        warnings.warn(
            f"{quantity} is of the unmodulated unit cell, and a {cells} "
            f"ultracell is cached: its modulation is not in this. Call "
            f"{instead} for the modulated one",
            stacklevel=3,
        )

    def _ultracell_state(self, quantity: str):
        """The cached ultracell, or the refusal that says how to make one.

        Unlike :meth:`_ground_state` this does **not** run one: an SCF has
        defaults for everything and an ultracell has no default ``supercell``,
        so there is nothing to guess and a guess would be an expensive wrong
        answer rather than a convenience.
        """
        if self._ultracell is None:
            raise ValueError(
                f"{quantity} needs an ultracell and none is cached: call "
                "get_ultracell(supercell, kgrid, nbnd=...) first. There is no "
                "default supercell to run one with -- how many cells the "
                "modulation spans is the question being asked"
            )
        return self._ultracell

    def get_ultracell_stm(self, height=None, **options):
        """A Tersoff-Hamann image of the modulation :meth:`get_ultracell` found.

        What an experiment sees above a charge or spin density wave, a screened
        impurity or a domain wall: the tunnelling density of states of the
        modulated crystal, on a plane spanning the whole ultracell. ``height``
        and the plane are in **unit-cell** crystal coordinates running over
        ``[0, n_i)``, the convention ``external=`` already uses, so the number
        means what it means in a unit-cell run.

        A **magnetic tip** (``spin``, ``polarization``) is what a spin density
        wave needs: it is flat in the charge and modulated in the
        magnetization, so a nonmagnetic tip sees almost nothing of it.
        """
        from defuqumat.workflows.ultracell import run_ultracell_stm

        result = self._ultracell_state("an ultracell STM image")
        if height is not None:
            options = {**options, "height": height}
        return run_ultracell_stm(
            self.system, self.pseudos, result,
            **self._call_options(run_ultracell_stm, result, options,
                                 exclude=SCF_ONLY_OPTIONS)
        )

    def get_ultracell_sts(self, energies=None, **options):
        """``dI/dV`` across the modulation :meth:`get_ultracell` found.

        :meth:`get_ultracell_stm` at every energy of an axis, which is the
        measurement a modulated crystal is actually read with: a charge density
        wave is a gap that opens in antiphase with the charge maxima, a spin
        density wave moves the two channels in opposite directions from cell to
        cell, and a domain wall carries a state that lives nowhere else. None of
        the three shows in an image at one energy.

        The states are sampled at the tip points once and the axis is a matrix
        product after that, so a spectrum costs about what one image costs
        rather than ``nE`` of them. ``tip`` and ``height`` are in **unit-cell**
        crystal coordinates over ``[0, n_i)``, :meth:`get_ultracell_stm`'s
        convention.
        """
        from defuqumat.workflows.ultracell import run_ultracell_sts

        result = self._ultracell_state("an ultracell tunnelling spectrum")
        if energies is not None:
            options = {**options, "energies": energies}
        return run_ultracell_sts(
            self.system, self.pseudos, result,
            **self._call_options(run_ultracell_sts, result, options,
                                 exclude=SCF_ONLY_OPTIONS)
        )

    def get_ultracell_transport(self, exit_height=None, height=None, **options):
        """Vertical tunnelling through the modulation, tip to substrate.

        :meth:`get_vertical_transport` on an ultracell: the electron enters at a
        point above the sheet and leaves into an infinite plane below it, so the
        map is the nonlocal Green's function of the *modulated* material, and
        where several bands are degenerate at the tip energy it departs from
        :meth:`get_ultracell_stm` by their interference.

        The ultracell must be one cell deep along the stacking axis -- a
        modulation there would put the exit plane between two stacked slabs --
        and its ``kgrid`` must have one division along it.
        """
        from defuqumat.workflows.ultracell import run_ultracell_transport

        result = self._ultracell_state("an ultracell transmission")
        if exit_height is not None:
            options = {**options, "exit_height": exit_height}
        if height is not None:
            options = {**options, "height": height}
        return run_ultracell_transport(
            self.system, self.pseudos, result,
            **self._call_options(run_ultracell_transport, result, options,
                                 exclude=SCF_ONLY_OPTIONS)
        )

    def get_nesting(self, grid=None, **options):
        """``N(q)``, the Fermi-surface nesting function, on a dense grid.

        How much of the Fermi surface maps onto itself when translated by
        ``q`` -- the geometric half of a charge- or spin-density-wave
        instability, and what says where a phonon will soften or a spin spiral
        will find its pitch. ``grid`` is the convergence parameter of the whole
        quantity and wants to be much denser than the density needed.

        ``q = 0`` is the maximum on every crystal by Cauchy-Schwarz, so the
        result's ``.peak()`` reports the largest ``N(q)`` away from it.
        """
        from defuqumat.workflows.nesting import run_nesting

        result = self._ground_state("the nesting function")
        if grid is not None:
            options = {**options, "grid": grid}
        return run_nesting(
            self.system, self.pseudos, result.density,
            **self._call_options(run_nesting, result, options,
                                 exclude=SCF_ONLY_OPTIONS)
        )

    def get_spin_susceptibility(self, q, frequencies, **options):
        """``chi^{+-}(q, omega)``, the transverse spin susceptibility.

        Its pole is the **magnon**: a collective precession of the whole
        magnetization, pulled out from under the Stoner continuum of
        independent spin flips by the exchange-correlation kernel
        ``B_xc/m``. ``q`` is in crystal coordinates and must be a difference
        of two k-points of the run's own grid, which is where the states at
        ``k + q`` come from.

        The result carries ``.goldstone`` -- how far ``X_0 B_xc = m`` is from
        holding, which is the calculation's own error bar and is worth reading
        before its magnon energy.
        """
        from defuqumat.workflows.magnons import run_spin_susceptibility

        result = self._ground_state("a spin susceptibility")
        return run_spin_susceptibility(
            self.system, self.pseudos, result.density, q, frequencies,
            calculation=self.calculation,
            **self._call_options(run_spin_susceptibility, result, options,
                                 exclude=SCF_ONLY_OPTIONS)
        )

    def get_magnon_dispersion(self, qpoints, frequencies, **options):
        """``omega(q)`` along a path of wavevectors: the spin-wave dispersion.

        One fixed-density run serves every ``q``, because each is a difference
        of two k-points of the grid. Points where the result's
        ``.enhancements`` exceed one are **instabilities** rather than
        magnons: the collinear state is not a minimum there, and that is where
        a spin spiral would lower the energy.
        """
        from defuqumat.workflows.magnons import run_magnon_dispersion

        result = self._ground_state("a magnon dispersion")
        return run_magnon_dispersion(
            self.system, self.pseudos, result.density, qpoints, frequencies,
            calculation=self.calculation,
            **self._call_options(run_magnon_dispersion, result, options,
                                 exclude=SCF_ONLY_OPTIONS)
        )

    def get_shift_current(self, kpoints=None, nbnd=None, **options):
        """``sigma^abc(0; w, -w)``, the bulk photovoltaic effect, in A/V^2.

        The direct current a non-centrosymmetric crystal carries under
        illumination, with no junction and no built-in field: the photoexcited
        electron is born displaced, and the shift between the valence and
        conduction Wannier centres is what the current counts. Zero by symmetry
        in any crystal with an inversion centre.

        ``nbnd`` is required and is the convergence parameter of the whole
        quantity -- more so than for an absorption spectrum, because the
        intermediate sum of the generalised derivative runs over the same bands.
        Read ``.truncation`` before believing a number.
        """
        from defuqumat.workflows.photocurrent import run_shift_current

        result = self._ground_state("the shift current")
        if kpoints is not None:
            options = {**options,
                       "kpoints": resolve_kpoints(kpoints, self.system.cell)}
        if nbnd is not None:
            options = {**options, "nbnd": nbnd}
        return run_shift_current(
            self.system, self.pseudos, result.density,
            calculation=self.calculation,
            **self._call_options(run_shift_current, result, options,
                                 exclude=SCF_ONLY_OPTIONS)
        )

    def get_shg(self, kpoints=None, nbnd=None, **options):
        """``chi^(2)(-2w; w, w)``, the second-harmonic tensor, in pm/V.

        How much of the light shone on a crystal comes back out at twice the
        frequency. A polar rank-3 tensor, symmetric in its two field labels,
        and identically zero in any crystal with an inversion centre.

        ``nbnd`` is required and is the convergence parameter of the whole
        quantity, for the same reason it is for ``get_shift_current``: the sum
        over the intermediate state is an identity only over a complete basis.
        Read ``.truncation`` before believing a number, and note that the
        literature usually quotes ``d = chi/2`` -- ``.d_coefficient`` gives it.
        """
        from defuqumat.workflows.shg import run_shg

        result = self._ground_state("second-harmonic generation")
        if kpoints is not None:
            options = {**options,
                       "kpoints": resolve_kpoints(kpoints, self.system.cell)}
        if nbnd is not None:
            options = {**options, "nbnd": nbnd}
        return run_shg(
            self.system, self.pseudos, result.density,
            calculation=self.calculation,
            **self._call_options(run_shg, result, options,
                                 exclude=SCF_ONLY_OPTIONS)
        )

    # ------------------------------------------------------------------
    # real-time propagation
    # ------------------------------------------------------------------

    def get_realtime(self, pulse, **options):
        """The current ``J(t)`` of the crystal driven by ``pulse``, at the ground state's potential.

        The occupied states propagated under ``H(k + A(t)/c)`` on the frozen
        sphere; the result carries the field, the current, the band energy and
        the norm drift on the run's time grid (Hartree atomic units).
        """
        from defuqumat.workflows.realtime import run_realtime

        result = self._ground_state("a real-time propagation")
        return run_realtime(
            self.system, self.pseudos, result.density, pulse,
            calculation=self.calculation,
            **self._call_options(run_realtime, result, options,
                                 exclude=SCF_ONLY_OPTIONS)
        )

    def get_realtime_dielectric(self, **options):
        """``sigma(w + i eta)`` and ``eps`` from the current after a kick, Elk's task 481.

        The exact first order in the kick by default, one ``jvp`` through the
        propagation; ``broadening`` and the frequencies are in eV.
        """
        from defuqumat.workflows.realtime import run_realtime_dielectric

        result = self._ground_state("a real-time dielectric function")
        return run_realtime_dielectric(
            self.system, self.pseudos, result.density,
            calculation=self.calculation,
            **self._call_options(run_realtime_dielectric, result, options,
                                 exclude=SCF_ONLY_OPTIONS)
        )

    def get_hhg(self, pulse, **options):
        """The high-harmonic spectrum ``|w J(w)|^2`` of the crystal driven by ``pulse``."""
        from defuqumat.workflows.realtime import run_hhg

        result = self._ground_state("a high-harmonic spectrum")
        return run_hhg(
            self.system, self.pseudos, result.density, pulse,
            calculation=self.calculation,
            **self._call_options(run_hhg, result, options,
                                 exclude=SCF_ONLY_OPTIONS)
        )

    def get_harmonic_orders(self, frequency, **options):
        """``J^(n)(t)``, the perturbative orders of the current, by nested ``jvp`` in the field.

        Under the adiabatic field ``exp(eta t) cos(w t)``, so that each order's
        Fourier components are response functions at complex frequencies;
        ``frequency`` and ``broadening`` in eV.
        """
        from defuqumat.workflows.realtime import run_harmonic_orders

        result = self._ground_state("the perturbative orders of the current")
        return run_harmonic_orders(
            self.system, self.pseudos, result.density, frequency=frequency,
            calculation=self.calculation,
            **self._call_options(run_harmonic_orders, result, options,
                                 exclude=SCF_ONLY_OPTIONS)
        )

    def get_third_harmonic(self, frequency, **options):
        """``chi^(3)(-3w; w, w, w)`` and ``chi^(3)(-w; w, w, -w)`` of a cubic crystal, m^2/V^2.

        By the real-time route at one frequency (eV), from fields along
        ``[100]`` and ``[110]``.
        """
        from defuqumat.workflows.realtime import run_third_harmonic

        result = self._ground_state("the third harmonic")
        return run_third_harmonic(
            self.system, self.pseudos, result.density, frequency=frequency,
            calculation=self.calculation,
            **self._call_options(run_third_harmonic, result, options,
                                 exclude=SCF_ONLY_OPTIONS)
        )

    def get_nonlinear_spectrum(self, frequencies, **options):
        """The orders of the current, ``chi^(2)`` and ``chi^(3)`` over ``frequencies`` (eV).

        The frequency-domain hierarchy at the ground state's potential, nine
        iterative solves per band and k-point a frequency; the real-time route
        (:meth:`get_harmonic_orders`) is its check at one frequency.
        """
        from defuqumat.workflows.realtime import run_nonlinear_spectrum

        result = self._ground_state("a nonlinear spectrum")
        return run_nonlinear_spectrum(
            self.system, self.pseudos, result.density, frequencies=frequencies,
            calculation=self.calculation,
            **self._call_options(run_nonlinear_spectrum, result, options,
                                 exclude=SCF_ONLY_OPTIONS)
        )

    # ------------------------------------------------------------------
    # topology
    # ------------------------------------------------------------------

    def get_berry_curvature(self, **options):
        """The Berry curvature on a plane mesh; its integral is the Chern
        number, which the result carries as ``.chern_number``."""
        from defuqumat.workflows.topology import run_berry_curvature

        result = self._ground_state("the Berry curvature")
        return run_berry_curvature(self.system, self.pseudos, result.density,
                                   calculation=self.calculation,
                                   **self._call_options(run_berry_curvature,
                                                        result, options))

    def get_orbital_magnetization(self, **options):
        """``M_orb`` in Bohr magnetons per cell, by the modern theory.

        The circulating part of a magnet's moment -- what ``pw.x`` reaches with
        ``lorbm`` and what no integral over the cell can give. It needs a
        magnetic spinor calculation with spin-orbit coupling and a gapped
        manifold; ``divisions`` is the uniform grid it is assembled on and
        defaults to the one the k-points came from.
        """
        from defuqumat.workflows.orbital_magnetization import (
            run_orbital_magnetization,
        )

        result = self._ground_state("the orbital magnetization")
        return run_orbital_magnetization(
            self.system, self.pseudos, result.density,
            calculation=self.calculation,
            **self._call_options(run_orbital_magnetization, result, options),
        )

    def get_polarization(self, **options):
        """The Berry-phase polarization along one reciprocal lattice vector.

        ``pw.x``'s ``lberry`` run: strings of k-points along ``gdir``, the
        occupied manifold's Berry phase along each, and the ions' phase on top.
        The value is defined **modulo a quantum**, which the result carries --
        what is physical is a *difference* between two geometries, not the
        number on its own.
        """
        from defuqumat.workflows.polarization import run_polarization

        berry = getattr(self.system, "berry", None)
        if berry is not None:
            # `lberry`, `gdir` and `nppstr` off the input, so that a pw.x
            # polarization run transfers unchanged. An explicit argument still
            # wins, which is what makes a convergence sweep possible without
            # editing the input file.
            options.setdefault("gdir", berry[0])
            options.setdefault("nppstr", berry[1])
        result = self._ground_state("the Berry-phase polarization")
        return run_polarization(self.system, self.pseudos, result.density,
                                **self._call_options(run_polarization,
                                                     result, options))

    def get_magnetoelectric_tensor(self, **options):
        """``alpha_ij = dP_i/dB_j``: the polarization a magnetic field induces.

        Six self-consistent runs and a central difference, which is Elk's task
        390 and the only route available here -- the cheap one needs a
        noncollinear Sternheimer solve. Needs spin-orbit coupling, a gap, a
        crystal without an inversion centre, and time reversal already broken
        (usually by the applied field itself).
        """
        from defuqumat.response.magnetoelectric import magnetoelectric_tensor

        # ``conv_thr`` is excluded deliberately. The input file's number is the
        # *SCF*'s, and this function's ``conv_thr`` would land in the
        # polarization's slot instead -- which leaves the six ground states on
        # their defaults and is worth a factor of 300 in the spin-orbit null.
        # The two thresholds are named apart in the signature for that reason.
        forwarded = self._defaults_for(magnetoelectric_tensor, options,
                                       exclude=frozenset({"conv_thr"}))
        scf_options = self._inner_scf_options(forwarded.pop("scf_options", None))
        return magnetoelectric_tensor(
            self.system, self.pseudos, scf_options=scf_options, **forwarded,
        )

    def _inner_scf_options(self, scf_options) -> dict:
        """The input's SCF settings, for ground states a workflow runs itself.

        **The input's mixing reaches the six ground states** of the
        magnetoelectric difference. They are ``run_scf`` calls made inside the
        workflow with ``scf_options`` and nothing else, so an input's
        ``mixing_beta`` never got there and each ran at the driver's default --
        the defect ``OPEN.md`` A10 fixed for ``get_relax``. On Cr2O3
        (``mixing_beta = 0.3`` in the input) the ground state at
        ``B_z = 0.005`` converges in 30 iterations through ``get_scf`` and did
        not converge in 150 there. Explicit ``scf_options`` from the caller
        still win.

        :data:`RUN_STATE_OPTIONS` do not come from the defaults, and that is
        said: the directory named at the constructor is this calculator's own
        ``get_scf``. A ``checkpoint_dir`` the caller writes in ``scf_options``
        is the root of the six runs' folders, one per field
        (:func:`~defuqumat.response.magnetoelectric.magnetoelectric_tensor`),
        and ``auto_checkpoint`` from the defaults reaches them too.
        """
        # this method, ``get_magnetoelectric_tensor``, its pools guard, the user
        inherited = _without_run_state(
            {name: self.defaults[name]
             for name in SCF_ONLY_OPTIONS - {"max_iterations"}
             if name in self.defaults},
            "The six ground states of get_magnetoelectric_tensor are",
            "To checkpoint them, pass scf_options={'checkpoint_dir': ...}, "
            "which gives each field a folder of its own under that directory, "
            "or turn auto_checkpoint on",
            stacklevel=4, named=scf_options or (),
        )
        return {**inherited, **(scf_options or {})}

    def get_chern(self, **options) -> float:
        """The Chern number of one plane -- an exact integer on any mesh."""
        return self.get_berry_curvature(**options).chern_number

    def get_anisotropy(self, spinor, directions=None, **options):
        """The magnetocrystalline anisotropy, by the force theorem.

        ``self`` is the **scalar-relativistic collinear** leg -- the run whose
        density this is -- and ``spinor`` is the fully-relativistic
        noncollinear one, a second :class:`Calculator` built from the ``nscf``
        input. Two calculators rather than one because the two legs are two
        different *pseudopotential files*, which is how ``pw.x`` does it as
        well: only the density crosses between them.

            sr  = Calculator.from_file("sr.in")
            soc = Calculator.from_file("par.in")
            mae = sr.get_anisotropy(soc, directions="xyz")

        With a Hubbard U the first calculator is not ``sr`` but the same
        fully-relativistic file with ``noncolin`` and ``soc_scale = 0``, and
        ``ns=`` its own ``get_scf().ns`` is the opt-in (I131); see
        :mod:`defuqumat.workflows.anisotropy`.
        """
        from defuqumat.workflows.anisotropy import becsum_for_leg, checked_leg_ns, run_anisotropy

        result = self._ground_state("the magnetic anisotropy")
        if result.nspin == 1:
            raise ValueError(
                "the force theorem's first leg is a spin-polarized run and "
                "this one has nspin = 1: there is no magnetization to rotate, "
                "and every direction would come out equal"
            )
        system, pseudos, leg = _spinor_leg(spinor)
        forwarded = self._defaults_for(run_anisotropy, options,
                                       exclude=_SPINOR_LEG_OPTIONS)
        for name, value in leg.items():
            forwarded.setdefault(name, value)
        forwarded.setdefault("becsum", becsum_for_leg(result.becsum, self.pseudos, pseudos))
        checked_leg_ns(forwarded, self.pseudos, pseudos, self.system)
        return run_anisotropy(
            system, pseudos, result.density, directions=directions, **forwarded,
        )

    def get_relaxed_anisotropy(self, directions=None, **options):
        """The magnetocrystalline anisotropy from **total** energies, relaxed.

        One full self-consistent noncollinear run per direction, differenced.
        ``self`` is the fully-relativistic noncollinear calculator itself and
        there is no second leg, because nothing is handed between two runs --
        which is exactly why this route reaches what the force theorem cannot:

            soc = Calculator.from_file("ni-soc.in")     # PAW is fine here
            mae = soc.get_relaxed_anisotropy(directions="xz")

        Against :meth:`get_anisotropy`, which freezes the density converged
        without spin-orbit coupling and diagonalises once per direction, this
        lets the density respond in each direction and pays for it in two SCF
        runs. The extra energy is variational and the anisotropy is the
        difference of two such gains. **PAW and a Hubbard ``U`` are allowed
        here without conditions.** The theorem takes PAW on the one-file route
        and a U only as an opt-in (``ns=``), and with a U it can differ from
        this route by as much as the anisotropy (``PLAN.md`` P221).

        Read ``.converged`` and ``.drifts`` before the number: nothing holds
        the moment, so a direction that is not stationary by symmetry can end
        up somewhere other than where it was started.
        """
        from defuqumat.workflows.anisotropy import run_relaxed_anisotropy

        shared = self._shared_scf_options(
            withheld=("conv_thr",), workflow="get_relaxed_anisotropy",
            named=options,
            cure="To checkpoint them, name checkpoint_dir in the call, which "
                 "gives each direction a folder of its own under it, or turn "
                 "auto_checkpoint on",
        )
        return run_relaxed_anisotropy(
            self.system, self.pseudos, directions=directions,
            **{**shared,
               **self._defaults_for(run_relaxed_anisotropy, options),
               **options},
        )

    def get_exchange_torque(self):
        """``int m x B_xc``: how far the texture is from stationary.

        Elk's task 160. **It is identically zero unless the run set
        ``nosource`` or runs under ``noncollinear_gga = 'grad_m'``** (a
        gradient or potential-only meta functional, whose field is built from
        ``grad m`` and ``tau`` as well), because a functional of ``|m|`` alone
        builds a field parallel to ``m`` at every point -- the result carries
        ``parallel_fraction`` so that a zero can be told from that silence. See
        :mod:`defuqumat.scf.spin_torque`.
        """
        from defuqumat.scf.spin_torque import torque_of_result

        result = self._ground_state("the exchange-correlation spin torque")
        return torque_of_result(self.calculation, result)

    def get_torque(self, spinor, angle=None, **options):
        """The magnetic torque, and the anisotropy constant from one angle.

        The derivative route to what :meth:`get_anisotropy` takes as a
        difference -- see :func:`defuqumat.workflows.anisotropy.run_torque`.
        """
        from defuqumat.workflows.anisotropy import run_torque

        result = self._ground_state("the magnetic torque")
        system, pseudos, leg = _spinor_leg(spinor)
        merged = self._defaults_for(run_torque, options,
                                    exclude=_SPINOR_LEG_OPTIONS)
        for name, value in leg.items():
            merged.setdefault(name, value)
        if angle is not None:
            merged["angle"] = angle
        return run_torque(system, pseudos, result.density, **merged)

    def get_orientation_torque(self, spinor, rotation=None, **options):
        """The torque on the whole texture for a rigid rotation of every spin.

        Three components where :meth:`get_torque` has one -- see
        :func:`defuqumat.workflows.anisotropy.run_orientation_torque`.
        """
        from defuqumat.workflows.anisotropy import becsum_for_leg, run_orientation_torque

        result = self._ground_state("the orientation torque")
        system, pseudos, leg = _spinor_leg(spinor)
        merged = self._defaults_for(run_orientation_torque, options,
                                    exclude=_SPINOR_LEG_OPTIONS)
        for name, value in leg.items():
            merged.setdefault(name, value)
        if rotation is not None:
            merged["rotation"] = rotation
        # ``becsum`` crosses on the one-file route and not on the two-file one,
        # the rule ``get_anisotropy`` follows (``becsum_for_leg``).
        merged.setdefault(
            "becsum", becsum_for_leg(result.becsum, self.pseudos, pseudos)
        )
        return run_orientation_torque(system, pseudos, result.density, **merged)

    def get_relaxed_orientation(self, spinor, rotation=None, **options):
        """The orientation of the texture at which the torque on it vanishes.

        The easy axis of a magnet, the plane of a spiral: a BFGS relaxation in
        the rotation of every spin together -- see
        :func:`defuqumat.workflows.anisotropy.relax_orientation`.
        """
        from defuqumat.workflows.anisotropy import becsum_for_leg, relax_orientation

        result = self._ground_state("the orientation relaxation")
        system, pseudos, leg = _spinor_leg(spinor)
        merged = self._defaults_for(relax_orientation, options,
                                    exclude=_SPINOR_LEG_OPTIONS)
        for name, value in leg.items():
            merged.setdefault(name, value)
        if rotation is not None:
            merged["rotation"] = rotation
        # ``becsum`` crosses on the one-file route and not on the two-file one,
        # the rule ``get_anisotropy`` follows (``becsum_for_leg``).
        merged.setdefault(
            "becsum", becsum_for_leg(result.becsum, self.pseudos, pseudos)
        )
        return relax_orientation(system, pseudos, result.density, **merged)

    def get_first_order_soc(self, spinor, direction=None, **options):
        """The spin-orbit term's expectation value at coupling-free states.

        The calculation :meth:`get_anisotropy` is often assumed to be, and its
        anisotropy is a fraction of a per cent of the diagonalisation's -- see
        :func:`defuqumat.workflows.anisotropy.frozen_expectation`.
        """
        from defuqumat.workflows.anisotropy import frozen_expectation

        result = self._ground_state("the first-order spin-orbit term")
        system, pseudos, leg = _spinor_leg(spinor)
        merged = self._defaults_for(frozen_expectation, options,
                                    exclude=_SPINOR_LEG_OPTIONS)
        for name, value in leg.items():
            merged.setdefault(name, value)
        return frozen_expectation(
            system, pseudos, result.density, direction=direction, **merged,
        )

    def get_force_theorem(self, spinor, direction=None, **options):
        """One direction of :meth:`get_anisotropy`: its band energy alone."""
        from defuqumat.workflows.anisotropy import checked_leg_ns, run_force_theorem

        result = self._ground_state("a force-theorem band energy")
        system, pseudos, leg = _spinor_leg(spinor)
        merged = self._defaults_for(run_force_theorem, options,
                                    exclude=_SPINOR_LEG_OPTIONS)
        for name, value in leg.items():
            merged.setdefault(name, value)
        checked_leg_ns(merged, self.pseudos, pseudos, self.system)
        return run_force_theorem(
            system, pseudos, result.density, direction=direction, **merged,
        )

    def get_z2(self, **options):
        """The 2D Z2 invariant of one plane, by Wilson loops or Fu-Kane parity."""
        from defuqumat.workflows.topology import run_z2

        result = self._ground_state("the Z2 invariant")
        return run_z2(self.system, self.pseudos, result.density,
                      calculation=self.calculation,
                      **self._call_options(run_z2, result, options))

    def get_z2_3d(self, **options):
        """The four Z2 indices of a three-dimensional crystal."""
        from defuqumat.workflows.topology import run_z2_3d

        result = self._ground_state("the 3D Z2 invariants")
        return run_z2_3d(self.system, self.pseudos, result.density,
                         calculation=self.calculation,
                         **self._call_options(run_z2_3d, result, options))

    # ------------------------------------------------------------------
    # spin spirals
    # ------------------------------------------------------------------

    def get_spiral_scan(self, wavevectors, **options):
        """One SCF per spiral wavevector, sharing what does not depend on ``q``."""
        from defuqumat.workflows.spiral import run_spiral_scan

        shared = self._shared_scf_options(
            workflow="get_spiral_scan", named=options,
            cure="To checkpoint them, name checkpoint_dir in the call, which "
                 "gives each wavevector a folder of its own under it, or turn "
                 "auto_checkpoint on",
        )
        return run_spiral_scan(self.system, self.pseudos, wavevectors,
                               calculation=self.calculation,
                               **{**shared, **options})

    def get_frozen_spiral_landscape(self, wavevectors, **options):
        """``E(q')`` of this ground state carried with rigid moments, one iteration each.

        The cached spiral ground state, carried to each wavevector with every
        atom's turning-frame angle held, and one Harris-Foulkes iteration there
        -- see :func:`defuqumat.workflows.spiral.frozen_spiral_landscape`.
        """
        from defuqumat.workflows.spiral import frozen_spiral_landscape

        result = self._ground_state("the frozen spiral landscape")
        shared = self._shared_scf_options(
            workflow="get_frozen_spiral_landscape", named=options,
            cure="Every wavevector starts from the carried ground state")
        return frozen_spiral_landscape(self.system, self.pseudos, result, wavevectors,
                                       calculation=self.calculation,
                                       **{**shared, **options})

    def get_spiral_relaxation(self, **options):
        """Relax the spiral wavevector itself: ``dE/dq`` downhill by BFGS."""
        from defuqumat.workflows.spiral import relax_spiral_q

        return relax_spiral_q(self.system, self.pseudos,
                              calculation=self.calculation,
                              **self._defaults_for(relax_spiral_q, options))

    def get_relaxed_sublattice_angle(self, rotated, **options):
        """Turn the atoms ``rotated`` until the constraining torque is zero.

        The angle between two magnetic sublattices as a coordinate, held by
        ``'atomic fsm direction'`` and moved by a secant on ``dE/dphi``, the
        torque of the constraining fields -- see
        :func:`defuqumat.workflows.sublattice.relax_sublattice_angle`.
        """
        from defuqumat.workflows.sublattice import relax_sublattice_angle

        return relax_sublattice_angle(
            self.system, self.pseudos, rotated,
            **self._defaults_for(relax_sublattice_angle, options))

    def get_spiral_spin_orbit_energy(self, **options):
        """Spin-orbit coupling to first order on this spiral: ``E1 = n . V(q)``.

        The spiral runs at ``soc_scale = 0`` on its fully-relativistic dataset,
        and the coupling's first-order energy is its Dzyaloshinskii-Moriya
        energy, odd in ``q`` and linear in the spiral's axis -- see
        :func:`defuqumat.workflows.spiral_soc.spiral_spin_orbit_energy`.
        """
        from defuqumat.workflows.spiral_soc import spiral_spin_orbit_energy

        result = self._ground_state("the spiral's first-order spin-orbit energy")
        return spiral_spin_orbit_energy(
            self.system, self.pseudos, result.density,
            calculation=self.calculation,
            **self._defaults_for(spiral_spin_orbit_energy, options))

    # ------------------------------------------------------------------
    # deriving one calculator from another
    # ------------------------------------------------------------------

    def with_positions(self, positions) -> "Calculator":
        """A calculator with the atoms moved, and an empty cache.

        The cached ground state belongs to the geometry it converged for, so it
        does not cross. The density does: it is handed to the new calculator as
        a starting guess, which is what ``update_pot.f90`` does between the
        steps of a relaxation and is worth several SCF iterations.
        """
        system = self.system.with_cell(self.system.cell.at, positions)
        return self._derived(system, seed=True, basis=self._frozen_basis(system))

    def _frozen_basis(self, system: System):
        """This calculator's plane-wave setup, to be reused at a new geometry.

        **The FFT grid is a function of the symmetry, not only of the cutoffs**,
        and moving an atom changes the symmetry. ``symm_base.f90``'s rule that
        the grid dimensions be a multiple of the fractional translations'
        denominators is implemented here as ``fft_factors``, so on the
        canonical silicon cell a displacement of **0.02 bohr** takes ``nsym``
        from 48 to 4, ``fft_factors`` from ``(4, 4, 4)`` to ``(1, 1, 1)``, and
        the dense grid from ``(16, 16, 16)`` to ``(15, 15, 15)``.

        Rebuilding, which is what this used to do, was wrong in both of its
        branches. With a converged parent the seed this method promises to
        carry was then refused by ``_check_grid`` -- *"the source density is on
        a (16, 16, 16) grid and this run uses (15, 15, 15)"*, for a displacement
        that changed neither the cell nor either cutoff. Without one it ran
        silently at the displaced grid, so a finite difference built through the
        front door differenced two different grids.

        Freezing is not a workaround but the same thing the rest of the package
        does: :meth:`~defuqumat.scf.driver.Calculation.at_positions` freezes the
        grid for exactly this reason, ``run_relax`` goes through it, and this
        method's own docstring calls itself the ``update_pot.f90`` step between
        relaxation steps. What it costs is that a *large* displacement keeps a
        grid chosen for the original symmetry, which is denser than the new
        geometry needs rather than sparser -- the safe direction. A genuinely
        fresh setup at a new geometry is ``Calculator.from_file`` with the new
        positions, which is what it always was.

        **Freezing is conditional, and the condition is the rule that made the
        grid move in the first place.** ``symm_base.f90`` requires the grid
        dimensions to be a multiple of the fractional translations'
        denominators, and this package's answer is to choose the grid to fit
        the translations rather than filter the translations to fit the grid.
        So a frozen grid is only usable where the *target's* group is still
        commensurate with it -- and it is not, in the one direction this
        method's own purpose does not cover: moving an atom **onto** a more
        symmetric site. Measured, a calculator built directly on a displaced
        silicon (``nsym = 4``, grid ``(15, 15, 15)``) moved to the ideal site
        (``nsym = 48``, ``fft_factors = (4, 4, 4)``): 15 is not a multiple of 4,
        so freezing there would hand ``sym_rho`` operations whose fractional
        translations the grid cannot represent. That case rebuilds, and the
        seed check then raises honestly, because the grid really did change.

        **A spin spiral rebuilds, always.** Its constructor builds the two
        wavefunction spheres on the shifted list ``k +- q/2`` itself and refuses
        any basis handed to it, so the frozen one made
        ``with_positions(...).get_forces()`` raise before it ran anything. What
        it rebuilds is the same set: the two spheres, the laboratory sphere
        ``|G - q| < G_rho`` and the widened box depend on the cell, ``k``, ``q``
        and the cutoffs, none of which an atom moves. The grid is the one thing
        that can move, and only with symmetry on (``_fft_factors`` reads the
        crystal's group): every ultrasoft, PAW and DFT+U spiral runs under
        ``nosym``, where it cannot, and a norm-conserving spiral with symmetry
        whose move changes the group's ``fft_factors`` gets a new grid, and its
        seed is then refused by the grid check, as above.
        """
        if system.spiral:
            return None
        basis = self.calculation.basis
        grid = basis.dense.grid
        factors = system.symmetry_group(system.nosym).fft_factors()
        if any(n % int(f) for n, f in zip(grid, factors)):
            return None
        return basis

    def with_cell(self, at, positions=None) -> "Calculator":
        """A calculator on a deformed cell, with an empty cache.

        Nothing is carried across as a starting guess here, unlike
        :meth:`with_positions`: the density is on a grid the cell defines, so a
        cell that has moved is a different grid.
        """
        return self._derived(self.system.with_cell(at, positions))

    def with_system(self, system: System, *, basis=None) -> "Calculator":
        """A calculator on another ``System``, with this one's datasets and options.

        **The way to rebuild a run on a ``System`` changed by hand.** A
        ``System`` does not carry the input's ``&electrons`` namelist, so
        ``Calculator(calc.system, pseudo_dir=...)`` starts from the library's
        defaults: its SCF stops at the default ``conv_thr`` while the input
        says 1e-13, and nothing reports it. The stress of the 2D cutoff's 3D
        control (P217, ``notes/incompat/iso-2d-REVIEW.md`` finding 7) moved
        by 7e-7 (xx) and 8e-7 (zz) Ry/bohr^3 that way. This method keeps
        every option but :data:`RUN_STATE_OPTIONS`, as :meth:`with_cell`
        does, and has an empty cache; nothing crosses as a starting guess,
        since the new ``System`` may have another grid.

        ``basis`` is a prebuilt plane-wave set handed to the child, as the
        constructor's ``basis`` is: its Miller indices and FFT grid are kept
        and the kinetic energy is rebuilt on the new cell, which is the fixed
        set of a finite difference in the strain
        (``basis=calc.calculation.basis``). Left ``None``, the child builds its
        own. The species must be this calculator's, name and file, because the
        datasets are shared, and so must the spin regime, because ``nbnd`` is
        inherited unscaled (:meth:`with_spin` rescales it).
        """
        mine = [(s.name, s.pseudo_file) for s in self.system.structure.species]
        theirs = [(s.name, s.pseudo_file) for s in system.structure.species]
        if mine != theirs:
            raise ValueError(
                f"with_system shares this calculator's datasets, so the species "
                f"must be the same: {mine} here, {theirs} given. Build a new "
                "Calculator(system, pseudo_dir=...) and pass the options again"
            )
        if system.nspin != self.system.nspin:
            raise ValueError(
                f"with_system keeps this calculator's options, nbnd among them, "
                f"so it does not change the spin regime (nspin {self.system.nspin} "
                f"here, {system.nspin} given). Use with_spin, which rescales nbnd "
                "and carries the state across the change"
            )
        return self._derived(system, basis=basis)

    def with_kpoints(self, kpoints) -> "Calculator":
        """A calculator on the same crystal, sampled differently.

        A k-set is part of the ``System``, so a different one is a different
        system and gets its own calculator rather than an argument. The density
        crosses as a starting guess -- the crystal has not moved, so the
        previous sampling's density is a good one -- but not as an answer,
        since it is a *different* integral over the zone.

        The unreduced grid beside its irreducible wedge is the usual reason to
        want this, and comparing the two is the check on the symmetry
        reduction: same energy, fewer k-points. A tetrahedron run refuses the
        whole grid on a run with symmetry, as ``pw.x`` does; for that
        comparison set ``nosym``.

        **The weights are normalised on the way in**
        (:func:`defuqumat.system.kpoints.for_spin`), because every ``KPoints``
        constructor applies the spin degeneracy unconditionally and a polarized
        run wants it halved -- ``setup.f90`` applies ``degspin`` only in its LDA
        branch. Substituting a raw ``KPoints.automatic`` here used to skip that
        step, which counts every electron twice and does not fail: the Fermi
        level moves and the run integrates to the right electron count at the
        wrong energy, on exactly the comparison the paragraph above recommends.
        A k-set that has already been normalised -- one from
        :func:`~defuqumat.workflows.nscf.denser_grid`, say -- is left alone, the
        division being idempotent through ``KPoints.spin_normalized``.
        """
        return self._derived(
            dataclasses.replace(
                self.system, kpoints=for_spin(kpoints, self.system.nspin)
            ),
            seed=True,
        )

    def with_spin(self, nspin=None, magnetization="auto", **options) -> "Calculator":
        """A calculator in another spin regime, warm-started from this one.

        The three regimes are three ways of writing the same ``(n, m)``, so a
        converged state promotes into the target's variables rather than being
        thrown away (P23): a collinear result promoted into a noncollinear run
        whose magnetization only has to be rotated converges in one iteration
        instead of twenty-five.

        ``magnetization`` is how that state's moment crosses, and it is
        ``run_scf``'s argument of the same name reaching the front door.
        ``"auto"`` is the default and is what a promotion wants: carry the
        source's moment where it has one, seed this system's
        ``starting_magnetization`` where it does not. Pass ``"seed"`` to keep
        the converged **charge** and take the moment from the seed regardless,
        which is how a *different* magnetic state is reached from the same
        charge, and ``"none"`` to start unpolarized. Into ``nspin = 2`` from an
        unpolarized source with no ``starting_magnetization`` passed, the seed
        is zero and the run converges unpolarized, where ``pw.x`` refuses such
        an input: see :meth:`~defuqumat.system.builder.System.with_spin`.

        ``options`` go to :meth:`~defuqumat.system.builder.System.with_spin`,
        ``tot_magnetization`` among them: a fixed moment carried out of
        ``nspin = 2`` is dropped with a warning, and one is needed to enter
        ``nspin = 2`` under ``occupations = 'fixed'``.
        """
        system = self.system.with_spin(nspin, **options)
        defaults = None
        if self.defaults.get("nbnd") is not None and options.get("nbnd") is not None:
            defaults = {**self.defaults, "nbnd": int(options["nbnd"])}
        elif self.defaults.get("nbnd") is not None:
            # The calculator's own nbnd wins over ``system.nbnd`` at every entry
            # point, so it has to be rescaled as ``System.with_spin`` rescales the
            # system's: a spinor band holds one electron, a collinear band two.
            # Carried unchanged it gave the spinor run half the bands it needs,
            # silently for a metal (audit 2026-11-15, ``calculator`` F1).
            factor = (2 if system.nspin == 4 else 1) / (2 if self.system.nspin == 4 else 1)
            defaults = {**self.defaults,
                        "nbnd": int(round(self.defaults["nbnd"] * factor))}
        return self._derived(system, seed=True, magnetization=magnetization,
                             defaults=defaults)

    def with_moments(self, per_atom, magnetization="seed") -> "Calculator":
        """A calculator with a different moment on each atom, warm-started.

        The Python route to a ``STARTING_MOMENTS`` card: ``(nat, 3)`` Bohr
        magnetons in ``ATOMIC_POSITIONS`` order, or ``None`` to drop the card.
        It is what a sweep over magnetic configurations needs -- a 120-degree
        Neel state against a collinear one, a cone at five angles -- and the
        alternative was writing an input file per configuration.

        The k-points are rebuilt with the new moments' magnetic group, which is
        the whole reason this is a method: see
        :meth:`~defuqumat.system.builder.System.with_moments` for what
        ``dataclasses.replace`` gets silently wrong.

        The converged state comes across as a seed, not as an answer, exactly
        as it does through :meth:`with_spin` -- a different texture is a
        different calculation, so the cache is empty and the next ``get_scf``
        reruns from this density.

        **``magnetization`` defaults to ``"seed"`` here where
        :meth:`with_spin` leaves it at ``"auto"``, and the difference is the
        whole method.** A new texture is a new ``STARTING_MOMENTS`` card, and
        ``"auto"`` on a source that already has a moment resolves to *carry* --
        which for a noncollinear source is the old texture copied over with no
        rotation, so the card this method exists to set is never read and the
        run starts, and very often finishes, on the configuration it was meant
        to move away from. Seeding keeps the converged charge, which is what the
        iterations went into, and takes the moments from the new card. Pass
        ``magnetization="carry"`` to override, which is what a sweep wants when
        the texture is being nudged rather than replaced.
        """
        return self._derived(self.system.with_moments(per_atom), seed=True,
                             magnetization=magnetization)

    def with_turning_moments(self, turning: bool = True) -> "Calculator":
        """A calculator whose group and k-set survive ``get_scf(rotate_moments=True)``.

        See :meth:`~defuqumat.system.builder.System.with_turning_moments`: the
        identity and the inversion are kept, with their translations, and the
        k-points are rebuilt with them. The converged state crosses as a seed,
        as it does through :meth:`with_kpoints`, since the crystal has not moved
        and only the sampling has.
        """
        return self._derived(self.system.with_turning_moments(turning), seed=True)

    def with_seed_group(self, ns, threshold: float = 1e-6) -> "Calculator":
        """A calculator whose group keeps the starting occupation matrix ``ns``.

        The group of a run is fixed when the ``System`` is built, before any
        seed exists, and an orbital order the group does not keep is averaged
        away at the first iteration (``run_scf`` warns about that). This keeps
        the operations ``g`` of the parent group with ``||g ns - ns|| <=
        threshold`` (:func:`~defuqumat.hubbard.orbitals.seed_operations`) and
        rebuilds the k-points with them
        (:meth:`~defuqumat.system.builder.System.with_kept_operations`). Build
        the seed again on the new calculator (``seed_occupations(new.calculation,
        ...)``) and pass it as ``starting_ns``. Nothing crosses as a seed from
        this calculator's converged state, since the run starts from ``ns``.

        A seed on a symmetric line stays on it under the group that keeps it, so
        a seeded run can end at a saddle; compare with ``nosym`` and read the
        residual of that run's ``ns`` under the kept group.
        """
        from defuqumat.hubbard.orbitals import seed_operations

        keys = seed_operations(self.calculation, ns, threshold)
        return self._derived(self.system.with_kept_operations(keys))

    def with_orbital_constraint(self, basis, targets, penalty=1.0,
                                channel="minority", length=None) -> "Calculator":
        """A calculator that holds the orbital order of a doublet on chosen atoms.

        A collinear ``nspin = 2`` DFT+U run converges under the penalty
        ``(lambda/2) tau_perp^2`` on the pseudospin ``tau`` of a doublet of
        ``basis`` (an :class:`~defuqumat.hubbard.orbitals.OrbitalBasis`), which
        holds the direction ``theta`` of ``tau`` and leaves ``|tau|`` free.
        ``targets`` maps an atom to ``(doublet, theta)``, ``theta`` in radians;
        ``penalty`` is ``lambda`` in Ry; ``channel`` is ``'minority'``,
        ``'majority'``, ``'sum'`` or a spin index; ``length`` (a number or a map
        per atom) adds a second row that holds ``|tau|`` too. A second call adds
        atoms, and a repeated atom and doublet replaces its target.

        The reported ``total_energy`` is ``E`` without the penalty;
        ``SCFResult.ns_penalty_energy`` is the penalty and
        ``SCFResult.orbital_constraints`` the measured ``tau``, the slope and the
        verdict of each doublet. The converged state of this calculator crosses
        as the starting point, which is what a walk along ``theta`` wants; a
        ``starting_ns`` passed to ``get_scf`` wins over it. Build it on a
        calculator whose group keeps the target (``with_seed_group``) or under
        ``nosym``: another group is refused. The forces, the stress, the Newton
        solver, ``mixing_mode = 'robust'`` and the real-time propagation refuse
        a held state. See ``notes/spin-orbital/stage2/DESIGN.md``.

        The slope of the record was measured on FeO for ``penalty`` from 0.25 to 4
        Ry. Between 0.25 and 1 Ry it gives the energy step to 1.4e-4 of it; between
        1 and 4 Ry a residual of 0.23 per cent remains that tightening ``conv_thr``
        to 1e-13 does not remove and that is not explained
        (``notes/spin-orbital/stage2/RECORD.md``). Use 0.25 to 1 Ry where the slope
        matters.
        """
        from defuqumat.hubbard.ftm import orbital_constraint_entries

        hubbard = self.system.hubbard
        entries = orbital_constraint_entries(
            self.calculation, basis, targets, penalty=penalty, channel=channel,
            length=length,
            existing=() if hubbard is None else hubbard.orbital_constraints)
        return self._derived(self.system.with_orbital_constraints(entries), seed=True)

    def without_orbital_constraints(self) -> "Calculator":
        """The same calculator with every orbital constraint released.

        The held state crosses as the starting point, so the run says whether
        the order survives without the penalty (``ns_distance_from_start``); the
        continuation warns that the ``ns`` it carries is the penalty's.
        """
        return self._derived(self.system.with_orbital_constraints(()), seed=True)

    def _derived(self, system: System, *, seed: bool = False, scf=None,
                 magnetization: str = "auto", basis=None,
                 defaults: dict | None = None) -> "Calculator":
        """A calculator on ``system``, sharing this one's pseudos and options.

        ``basis`` freezes the plane-wave setup at the parent's rather than
        letting the child enumerate its own. Only :meth:`with_positions` passes
        it, and :meth:`_frozen_basis` is where the reason is. ``defaults``
        replaces this calculator's options, which only :meth:`with_spin` does,
        to rescale ``nbnd``.

        **All the options but :data:`RUN_STATE_OPTIONS`.** A child is another
        run, and ``checkpoint_dir`` at the constructor names the directory of
        this one's. Inherited, it made the child's first SCF resume from the
        state file the parent left there, and ``_seeded`` withheld the
        converged seed for it: the old texture after ``with_moments`` on an
        unchanged k-set, a fingerprint error after ``with_spin`` and
        ``with_kpoints``, the old geometry's mid-run state after
        ``with_positions``. The drop is said once, with the cure, which is a
        directory of the child's own at its call; that flow is unchanged
        (:meth:`get_scf`). Every caller is a public method called by the
        user, so the warning's ``stacklevel`` is theirs.
        """
        inherited = _without_run_state(
            dict(self.defaults if defaults is None else defaults),
            "The derived calculator is",
            "Its SCF is not checkpointed. To checkpoint it, name a directory of "
            "its own at its call: child.get_scf(checkpoint_dir=...)",
            stacklevel=3,
        )
        derived = Calculator(system, self.pseudos, announce=self.announce,
                             basis=basis, **inherited)
        if scf is not None:
            derived._scf = scf
            # **Deliberately no options**, so that any explicit ``get_scf``
            # reruns. This state came out of the relaxation's own loop, at
            # whatever settings *it* used; claiming the parent's options
            # produced it would let a later ``get_scf(conv_thr=...)`` cache-hit
            # on a state converged to something else.
            derived._scf_options = None
        elif seed and self._scf is not None and self._scf.converged:
            # Not a cache: a starting point. ``run_scf`` promotes it into the
            # target's variables, seeding the magnetization where the source has
            # none, and converges from there.
            derived._seed = self._scf
            derived._seed_magnetization = magnetization
        return derived

    # ------------------------------------------------------------------
    # plumbing
    # ------------------------------------------------------------------

    def _shared_scf_options(self, withheld: tuple[str, ...] = (),
                            workflow: str = "this workflow",
                            cure: str = "They are not checkpointed",
                            named=()) -> dict:
        """The shared options, for an entry point that hides them in ``**kwargs``.

        :meth:`_defaults_for` matches against a signature, and a ``**kwargs``
        is deliberately not read as permission to forward everything. Two
        workflows nonetheless take their SCF options that way and pass them
        straight to :func:`~defuqumat.scf.driver.run_scf`, so for those the match
        is against ``run_scf``'s own signature instead:
        :meth:`get_spiral_scan` and :meth:`get_relaxed_anisotropy`. Without it
        the forwarding was not strict but empty -- an input whose
        ``&electrons`` sets ``mixing_beta = 0.2`` because the magnetic cell
        diverges at 0.7 ran its noncollinear SCFs at the library default, and a
        ``k_batch = 1`` set to keep a slab inside RAM was dropped the same way.

        ``withheld`` is for an option the workflow sets deliberately:
        ``run_relaxed_direction`` tightens ``conv_thr`` to 1e-10 because an
        anisotropy is a difference of total energies at the micro-Rydberg
        level, so a calculator's 1e-6 must not undo it. Naming it in the call
        still reaches it, which is the difference between a default and a
        refusal.

        :data:`RUN_STATE_OPTIONS` are withheld always, and said: the
        directory named at the constructor is this calculator's own
        ``get_scf``. Named in the call, ``checkpoint_dir`` is the root under
        which a scan gives each wavevector or direction a folder of its own
        (:func:`~defuqumat.scf.checkpoint.scan_directories`). ``workflow`` and
        ``cure`` are the two halves of that sentence the caller knows, and
        ``named`` is the call's own options, about which nothing is said.
        """
        shared = {name: value
                  for name, value in self._defaults_for(run_scf).items()
                  if name not in withheld}
        # this method, the ``get_*`` that called it, its pools guard, the user
        return _without_run_state(
            shared, f"The ground states of {workflow} are", cure, stacklevel=4,
            named=named)

    def _defaults_for(self, func, options=None, exclude=frozenset()) -> dict:
        """This calculator's shared options that ``func`` actually names.

        Filtering is strictly by named parameter. A ``**kwargs`` in the
        signature is *not* taken as permission to pass everything: several
        entry points forward theirs to the Sternheimer solvers, which have no
        ``nbnd`` and would raise on one.

        ``exclude`` drops names whose *meaning* differs in the callee even
        though the spelling matches -- :data:`SCF_ONLY_OPTIONS`, which is where
        the reasoning lives. It applies to the calculator's defaults only:
        anything the caller passed in ``options`` was written at the call site
        and is honoured.

        A name whose meaning is the same and whose *value* the callee chose for
        itself is dropped too, and :func:`_callee_chose` is where that reasoning
        lives. The two rules are separate because they fail separately: a
        meaning collision has to be listed by hand, where a value the callee
        chose is on its own signature and can be read off it.
        """
        parameters = inspect.signature(func).parameters
        shared = {name: value for name, value in self.defaults.items()
                  if name in parameters and name not in exclude
                  and name not in SETUP_ONLY_OPTIONS
                  and not _yields_to_callee(parameters, name, value)}
        return {**shared, **(options or {})}

    def _call_options(self, func, result: SCFResult, options,
                      exclude=frozenset()) -> dict:
        """``_defaults_for`` plus the pieces of the mixed state ``func`` needs.

        This is the method that makes the error class go away: ``ns`` under a
        Hubbard ``U``, ``tau`` under a meta-GGA and ``becsum`` for a PAW
        dataset are properties of the *states*, cannot be rebuilt from the
        density, and are supplied together or not at all.
        """
        parameters = inspect.signature(func).parameters
        merged = self._defaults_for(func, options, exclude=exclude)
        for name, attribute in _STATE_ARGUMENTS.items():
            if name in parameters and name not in merged:
                value = getattr(result, attribute, None)
                if value is not None and not (name == "becsum" and not value):
                    merged[name] = value
        return merged

    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        structure = self.system.structure
        formula = "".join(
            f"{name}{count}" if count > 1 else name
            for name, count in _formula(structure)
        )
        parts = [
            f"{formula} ({structure.nat} atoms)",
            f"nspin={self.system.nspin}",
            f"ecutwfc={self.system.ecutwfc:g} Ry",
            f"{self.system.kpoints.nk} k-points",
        ]
        if self._scf is None:
            parts.append("no SCF yet")
        elif self._scf.converged:
            parts.append(f"E = {self._scf.total_energy:.8f} Ry")
        else:
            parts.append("SCF not converged")
        return f"<Calculator: {', '.join(parts)}>"


def _formula(structure) -> list[tuple[str, int]]:
    """The species in order of first appearance, with their counts."""
    counts: dict[str, int] = {}
    for index in structure.types:
        name = structure.species[int(index)].name
        counts[name] = counts.get(name, 0) + 1
    return list(counts.items())


def _resolve_pseudos(system: System, pseudos, pseudo_dir) -> tuple:
    """Explicit pseudopotentials, or the files the input file named.

    The resolution order is the CLI's: what was passed, else ``pseudo_dir``,
    and a missing file is reported with the species that asked for it rather
    than as a bare path.
    """
    if pseudos is not None:
        pseudos = tuple(pseudos)
        if len(pseudos) != system.structure.ntyp:
            raise ValueError(
                f"{len(pseudos)} pseudopotentials for "
                f"{system.structure.ntyp} species; they are matched by "
                "position, in the order of the ATOMIC_SPECIES card"
            )
        for pseudo in pseudos:
            if not isinstance(pseudo, Pseudopotential):
                raise TypeError(
                    "pseudos must be Pseudopotential objects (defuqumat.pseudo."
                    f"read_upf), not {type(pseudo).__name__}"
                )
        return pseudos

    if pseudo_dir is None:
        raise ValueError(
            "no pseudopotentials given and no pseudo_dir to find them in. "
            "Pass pseudo_dir=..., or use Calculator.from_file(), which takes "
            "it from the input file's own directory"
        )

    # **A sequence of directories, tried in order, because the input file names
    # one too.** ``pw.x`` reads ``&control``'s ``pseudo_dir`` and nothing here
    # did: an input whose pseudopotentials live only there -- which is how QE's
    # own test-suite is arranged, ``pseudo_dir = '../../pseudo'`` -- raised on a
    # file ``pw.x`` runs, and the message pointed at this function's keyword
    # rather than at the input variable that already answers it. The resolution
    # is per *file* rather than per directory, so a ``pseudo_dir`` that exists
    # but does not hold this species still falls back rather than failing, and
    # the error names every place that was looked in.
    directories = [Path(one) for one in (
        (pseudo_dir,) if isinstance(pseudo_dir, (str, Path)) else tuple(pseudo_dir)
    )]
    loaded = []
    for species in system.structure.species:
        for directory in directories:
            path = directory / species.pseudo_file
            if path.is_file():
                loaded.append(read_upf(path))
                break
        else:
            looked = ", ".join(str(one / species.pseudo_file) for one in directories)
            raise FileNotFoundError(
                f"{species.name}: {looked} does not exist. The ATOMIC_SPECIES "
                f"card names {species.pseudo_file!r}; point pseudo_dir at the "
                "directory holding it"
            )
    return tuple(loaded)


def _has_checkpoint(checkpoint_dir, calculation=None, options=None,
                    quiet=False, inherited=False) -> bool:
    """Whether :func:`~defuqumat.scf.driver.run_scf` would resume from here.

    The same test the driver makes, through the same function and with the
    same arguments taken from ``options`` (the policy, the
    ``checkpoint_requires_fingerprint`` flag, and the seeds the caller named
    with ``mixing_fixed_ns``), so that the two cannot drift apart: what
    decides a resume is the state file, and the mixer history beside it is
    picked up only if the state was. With a ``calculation`` the run
    fingerprint is compared as the driver compares it
    (:func:`~defuqumat.scf.checkpoint.resume_allowed`): a file of another run
    under ``'fresh'`` is not a resume, so the inherited seed goes in, and the
    warning is given here, once, since ``run_scf`` handed a seed does not read
    the directory. Under ``'raise'`` the mismatch raises here. ``quiet``
    answers the question and says nothing, for a caller that leaves the
    saying to the driver.

    With no ``checkpoint_dir`` and a ``calculation``, the automatic directory
    is resolved as the driver resolves it
    (:func:`~defuqumat.scf.checkpoint.automatic_directory`, from the switch and
    the starts in ``options``; ``inherited`` says the run will be handed an
    inherited seed as ``starting_from``, which takes none), and a file without
    the run fingerprint there is not a resume.
    """
    from defuqumat.scf.checkpoint import (
        AUTO_REFUSING_SEEDS, FORMAT_VERSION, automatic_directory, checkpoint_meta,
        loop_keys,
        resume_allowed, seed_digest)

    options = options or {}
    automatic = False
    if (checkpoint_dir is None and calculation is not None
            and options.get("auto_checkpoint") is not False):
        start = {name: options.get(name) for name in AUTO_REFUSING_SEEDS}
        if inherited:
            start["starting_from"] = True
        checkpoint_dir = automatic_directory(
            calculation, options.get("auto_checkpoint"),
            loop=loop_keys(options.get("rotate_moments", False),
                           options.get("turn_sites", False)),
            starting_ns=options.get("starting_ns"),
            mixing_fixed_ns=options.get("mixing_fixed_ns"), **start)
        automatic = checkpoint_dir is not None
    if checkpoint_dir is None or not (Path(checkpoint_dir) / SCF_CHECKPOINT).exists():
        return False
    if calculation is None:
        return True
    path = Path(checkpoint_dir) / SCF_CHECKPOINT
    try:
        meta = checkpoint_meta(path)
    except (OSError, ValueError, EOFError, KeyError):
        # A file the driver cannot read either: in a named directory it is the
        # driver's to refuse, as it always was, so the seed is withheld as
        # before; in an automatic folder the driver starts fresh, so no resume.
        return not automatic
    if automatic and meta.get("format") != FORMAT_VERSION:
        # Another format: the driver's ``load_state`` refuses it and, in an
        # automatic folder, starts fresh.
        return False
    seeds = seed_digest(**{name: options.get(name) for name in (
        "starting_density", "starting_becsum", "starting_ns",
        "starting_wavefunctions", "starting_tau")},
        mixing_fixed_ns=options.get("mixing_fixed_ns", 0))
    return resume_allowed(path, calculation,
                          policy=("fresh" if automatic
                                  else options.get("checkpoint_mismatch")),
                          require=automatic or bool(
                              options.get("checkpoint_requires_fingerprint")),
                          meta=meta, seeds=seeds, quiet=quiet,
                          loop=loop_keys(options.get("rotate_moments", False),
                                         options.get("turn_sites", False)))


def _relax_entry_point(variable_cell: bool):
    """``run_vc_relax`` or ``run_relax``, which decides the option signature."""
    if variable_cell:
        from defuqumat.workflows.vc_relax import run_vc_relax as run
    else:
        from defuqumat.workflows.relax import run_relax as run
    return run


def _same_start(new, old) -> bool:
    """Whether two starting ``ns`` of a relaxation are the same, by value."""
    if new is None or old is None:
        return new is None and old is None
    new, old = np.asarray(new), np.asarray(old)
    return new.shape == old.shape and bool(np.array_equal(new, old))


def _same_options(new: dict, old: dict | None) -> bool:
    """Whether two SCF option sets are the same run.

    Options can hold arrays -- ``starting_density`` above all -- whose ``==``
    is elementwise and whose truth value raises. A comparison that cannot be
    made is treated as a mismatch, so the failure mode is recomputing rather
    than returning the wrong cache.
    """
    if old is None or set(new) != set(old):
        return False
    for key, value in new.items():
        other = old[key]
        if value is other:
            continue
        try:
            if isinstance(value, np.ndarray) or hasattr(value, "shape"):
                return False
            if value != other:
                return False
        except Exception:  # pragma: no cover - defensive, see the docstring
            return False
    return True


def _spinor_leg(spinor):
    """``(system, pseudos, defaults)`` of the force theorem's one-shot leg.

    Accepts a :class:`Calculator` -- the ordinary way, built from the ``nscf``
    input -- or the pair directly, for a caller already holding both.

    ``defaults`` is the part of the second leg's own options that describes the
    second leg's *system* rather than the first's, which is
    :data:`_SPINOR_LEG_OPTIONS` and is a band count. The collinear calculator
    withholds its own, so without this a ``nbnd`` set on the spinor calculator
    at construction would reach nothing at all: it is not on
    ``spinor.system``, and only the system and the pseudopotentials cross.
    """
    if isinstance(spinor, Calculator):
        return spinor.system, spinor.pseudos, {
            name: value for name, value in spinor.defaults.items()
            if name in _SPINOR_LEG_OPTIONS
        }
    system, pseudos = spinor
    return system, pseudos, {}


#: The facade methods that run under k-point pools (:mod:`defuqumat.parallel`,
#: ``DEFUQUMAT_POOLS``): the ground state, the force and the stress, which walk
#: each pool's own k-points and reduce, and the relaxations built on them; and
#: the band structure, the NSCF run and the density of states, whose
#: fixed-density solve walks each pool's own k-points and gathers the
#: eigenvalues (:func:`~defuqumat.workflows.nscf.fixed_density_states`).
#: Every other ``get_*`` refuses by name under pools rather than reading one
#: pool's share of the wavefunctions as though it were the whole set, and so
#: does every ``write_*``: ``write_qe_save`` and ``write_elk_state`` have no
#: rank check, so every rank would truncate and rewrite the same files at once
#: (audit 2026-11-20 #36, #42). A rank-0 write behind ``Pools.barrier`` is the
#: alternative, and it needs a two-process test to be checked.
POOL_AWARE = frozenset({"get_scf", "get_forces", "get_stress", "get_relax",
                        "get_bands", "get_nscf", "get_dos"})




#: The facade methods that run on a collinear group with spin flips
#: (``use_spinflip``, QE's ``colin_mag = 2``): the ground state, whose density
#: is symmetrised with the swap; the force, the stress and the relaxations,
#: which are sums over both channels and turn as ordinary polar objects under
#: a flipped operation; the band structure on a path, which reads no wedge;
#: the NSCF run; and the density of states, whose two channels are put back
#: as halves of the total (:func:`~defuqumat.workflows.dos.run_dos`). Every
#: other ``get_*`` and ``write_*`` refuses by name, since each reads one
#: channel's sum over the wedge, or symmetrises a per-atom object of one
#: channel, without the swap.
SPIN_FLIP_AWARE = frozenset({"get_scf", "get_forces", "get_stress", "get_relax",
                             "get_bands", "get_nscf", "get_dos"})


#: The facade methods that run with the 2D Coulomb cutoff (``assume_isolated =
#: '2D'``, :mod:`defuqumat.scf.cutoff2d`): the ground state, the force, the
#: stress and the relaxation, which are measured against ``pw.x`` (``PLAN.md``
#: P217), and the fixed-density consumers of that ground state whose only
#: Coulomb kernel is the converged potential: the bands, the NSCF run, the DOS
#: and the PDOS. Every other ``get_*`` and ``write_*`` refuses by name, since it
#: either builds a kernel of its own (the responses, TDDFT, the real-time
#: propagation, the ultracell, Elk's potential in ``write_elk_state``) or has
#: not been run with the cutoff.
CUTOFF_2D_AWARE = frozenset({"get_scf", "get_forces", "get_stress", "get_relax",
                             "get_bands", "get_nscf", "get_dos", "get_pdos"})


def _guarded(name, method):
    """One wrapper for both refusals, so a warning's ``stacklevel`` sees one frame.

    ``name`` refuses under k-point pools unless it is in :data:`POOL_AWARE`,
    and on a collinear group with spin flips unless it is in
    :data:`SPIN_FLIP_AWARE`. The two checks share the wrapper because the
    facade's warnings count the frames between them and the caller.
    """
    import functools

    from defuqumat.parallel import current_pools
    from defuqumat.system.symmetry import has_spin_flips

    pools_refuse = name not in POOL_AWARE
    flips_refuse = name not in SPIN_FLIP_AWARE
    cutoff_refuses = name not in CUTOFF_2D_AWARE

    @functools.wraps(method)
    def guarded(self, *args, **kwargs):
        if pools_refuse and current_pools().size > 1:
            raise NotImplementedError(
                f"Calculator.{name} is not available with k-point pools yet "
                f"(DEFUQUMAT_POOLS); only {', '.join(sorted(POOL_AWARE))} are. Run "
                "it with DEFUQUMAT_POOLS unset, starting from a pooled ground "
                "state's density if that helps.")
        if cutoff_refuses and getattr(getattr(self, "system", None),
                                      "assume_isolated", "none") == "2d":
            raise NotImplementedError(
                f"Calculator.{name} is not implemented with the 2D Coulomb cutoff "
                f"(assume_isolated = '2D'); only {', '.join(sorted(CUTOFF_2D_AWARE))} "
                "are. The others either build a Coulomb kernel of their own, which "
                "is not cut, or have not been run with the cutoff.")
        system = getattr(self, "system", None) if flips_refuse else None
        if system is not None and has_spin_flips(system):
            raise NotImplementedError(
                f"Calculator.{name} is not implemented with use_spinflip = "
                f".true. on a group that swaps the spins; only "
                f"{', '.join(sorted(SPIN_FLIP_AWARE))} are. Run it with "
                "use_spinflip = .false., which drops those operations and "
                "costs only k-points.")
        return method(self, *args, **kwargs)

    return guarded


for _name, _method in list(vars(Calculator).items()):
    if (_name.startswith(("get_", "write_")) and inspect.isfunction(_method)
            and (_name not in POOL_AWARE or _name not in SPIN_FLIP_AWARE
                 or _name not in CUTOFF_2D_AWARE)):
        setattr(Calculator, _name, _guarded(_name, _method))
del _name, _method


def _magnetic_bands_door(calc, nbnd, scf, chern, local_only, conv_thr):
    """The checks of :meth:`Calculator.get_magnetic_bands` that need no ground state.

    Made before the zero-field SCF, so a refused regime does not pay for one
    (audit 2026-11-15, ``docs-holes`` F3); the workflows keep their own check.
    Each branch used to drop the other's options without a word (``magnetic`` N1).
    """
    from defuqumat.magnetic.conventions import refuse_regime

    if nbnd is None:
        raise ValueError("get_magnetic_bands needs nbnd, the bands of the magnetic cell: "
                         "q times the occupied bands of the chemical cell, and a few more")
    if scf and (chern or local_only):
        raise TypeError("chern and local_only are the band route's (scf=False); the "
                        "self-consistent route computes neither")
    if not scf and conv_thr is not None:
        raise TypeError("conv_thr is the self-consistent route's (scf=True); the band "
                        "solve's threshold is ethr")
    refuse_regime(calc.system, calc.pseudos,
                  "The route P SCF" if scf else "Magnetic Bloch bands (route P)")


def _landau_levels(calc, B, flux, route, wannier, geometry, width, nlevels, kappa, dirac,
                   zeeman, nbnd, N1, options):
    """:meth:`Calculator.get_landau_levels` after its regime check: the route, and the
    options each route reads, refused on the other (audit 2026-11-15, ``magnetic`` F2,
    F3). Routing only; the physics is the two workflows'."""
    # Before the route: the ultracell branch dropped it, and the levels came
    # back with no Zeeman term and no word (audit 2026-11-15, ``magnetic`` F2).
    if zeeman:
        raise NotImplementedError("the Zeeman term is not implemented with the orbital field: "
                                  "zeeman=True is refused (levels hold one electron per spin)")
    if route == "ultracell":
        from defuqumat.workflows.landau_ultracell import run_magnetic_ultracell
        if B is not None or not flux or flux[1] > 100 or nbnd is None and "N" not in options:
            raise ValueError("route='ultracell' takes flux=(p, q) with q <= 100 and nbnd, or N")
        peierls_only = [name for name, value, default in (
            ("geometry", geometry, "torus"), ("width", width, None),
            ("kappa", kappa, ((0.0, 0.0),)), ("dirac", dirac, None),
            ("wannier", wannier, None)) if value != default]
        if peierls_only:
            raise TypeError(f"route='ultracell' does not read {', '.join(peierls_only)}: "
                            "those are the Peierls route's")
        return run_magnetic_ultracell(
            calc.system, calc.pseudos, calc._ground_state("Landau levels"),
            flux=flux, nbnd=nbnd, N1=N1, local_only=False, nlevels=nlevels, **options)
    if route != "peierls":
        raise ValueError(f"route is 'peierls' or 'ultracell', not {route!r}")
    from defuqumat.workflows.landau import run_landau_levels

    if nbnd is not None or N1 is not None:
        raise TypeError("nbnd and N1 are the ultracell route's; the Peierls route "
                        "takes its band set from the Wannier functions")
    # run_landau_levels's own options, by name, which were never forwarded
    # (audit 2026-11-15, ``magnetic`` F3)
    landau = {name: options.pop(name) for name in
              ("energy", "qmax", "cutoff", "degeneracy_tol", "vectors", "bonds")
              if name in options}
    if wannier is None:
        wannier = calc.get_wannier(**options)
    elif options:
        raise TypeError(f"get_landau_levels does not read {sorted(options)} with wannier= "
                        "given: they would go to get_wannier, which is not run")
    level = (None if getattr(wannier, "edge", None) is not None
             else calc._ground_state("Landau levels").fermi_energy)
    return run_landau_levels(wannier, B=B, flux=flux, geometry=geometry, width=width,
                             nlevels=40 if nlevels is None else nlevels, kappa=kappa,
                             dirac=True if dirac is None else dirac, zeeman=zeeman,
                             fermi_energy=level, **landau)
