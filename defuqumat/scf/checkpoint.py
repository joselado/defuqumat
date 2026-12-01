"""A converged state on disk, so a wall clock does not cost a calculation.

Nothing here was serialisable before: ``run_scf(starting_from=result)`` needs
the object in memory, so a job that hits its time limit loses the run, and two
processes cannot share a ground state at all. On a cell whose SCF is measured in
hours that is the difference between a calculation and a calculation that has to
be restarted from the beginning.

**What is saved is the state, not the system.** A :class:`System` carries
pseudopotential file names, a precision policy and a symmetry group, and writing
those to a file makes the file a second, weaker input parser. The resume path a
cluster job actually takes already has the input: it rebuilds the
:class:`~defuqumat.calculator.Calculator` from ``scf.in`` and hands the system in.
So what is stored beside the arrays is a **fingerprint** -- the shapes and the
counts a continuation would have to agree on anyway -- and loading against a
system that does not match is refused rather than discovered three iterations
later as a wrong answer.

**Every field of** :class:`~defuqumat.scf.driver.SCFResult` **is accounted for**,
and that is enforced rather than intended: :data:`_ARRAYS`, :data:`_SCALARS` and
:data:`_REFUSED` must together cover ``dataclasses.fields(SCFResult)``, and
``tests/unit/test_checkpoint.py`` asserts it. A field added to the result and
not to one of those three lists fails the test instead of being silently
dropped -- which is the failure mode that matters here, since a checkpoint that
quietly loses ``becsum`` reloads as a *different* state that converges to
something plausible.

**A magnetic field the run drove away from the input's is written as the
controller's state**, not refused. Under the fixed-spin-moment schemes
(:data:`~defuqumat.scf.fields.FEEDBACK`, Elk's ``fsmtype``) the field *is* the
controller's state and is replaced after every iteration, so it cannot be
rebuilt from the input file, and reloading without it applies the input's field
to a density mixed beside another one, which a later invariant still returns an
integer for (``PLAN.md`` P56 is the record of that bug found the hard way). So
the leaves the controller changes, :data:`~defuqumat.scf.fields.DRIVEN_LEAVES`
(the field, and the secant's previous field and moment), are written beside the
density, with the scheme and its update rule in the metadata, and
:func:`load_state` pours them back onto the field a ``calculation`` built from
the same input -- the regions, the targets and the gain are the input's and come
back from it, as ``system`` does. A file holding a driven field is refused
without a ``calculation`` to pour it onto, and refused against a calculation
whose scheme, update rule or array shapes differ, since either would apply a
field to the wrong problem without a word. This used to be the one field
refused by name (``notes/incompat/I65.md``).

**A Hubbard setup used to be the second, and it was the same mistake as the
blanket field refusal one paragraph down.** "``ns`` without its setup is an
array of numbers about nothing" is true of the *file* and the file is not what
a resume reads it against: a state is loaded against a ``system``, and
``run_scf`` rebuilds the manifold from the ``HUBBARD`` card through
``build_hubbard_setup`` before it looks at ``ns`` at all. Nothing in the loop
can make the two disagree -- ``Calculation.hubbard`` is assigned in exactly one
place (``driver.py``'s ``__init__``), the loop mixes ``ns`` and never the setup,
and the only attribute written on a ``HubbardSetup`` anywhere is
``constraints``, inside ``build_hubbard_setup`` before it returns. ``ns_adj``
does not reach a resume either: it is gated on ``iteration == 1``
(``PW/src/init_ns.f90``'s ``IF (first .AND. starting_pot == 'atomic')``) and a
resume re-enters at ``resumed_at + 1``. The mid-SCF path was always the
evidence -- ``_InProgressState`` has never carried a setup, so every DFT+U run
with ``checkpoint_dir`` has been writing and reloading one of these correctly.
So the setup is :data:`_FROM_CALLER` now, beside ``system``, and what a load
gives back without a ``calculation`` is exactly what a mid-SCF checkpoint has
always given back (``OPEN.md`` Part VII item 3).

**A field is not refused for being a field**, and the difference is worth
stating because the blanket version of this refusal made checkpointing useless
for exactly the runs it exists for -- long, magnetic, and unable to restart. An
applied ``LOCAL_MAGNETIC_FIELDS`` card, and a penalty constraint of any flavour,
leave :class:`~defuqumat.scf.fields.MagneticField` exactly as the input built it:
the resume rebuilds the calculator from ``scf.in`` and gets the same object
back. Elk's ``reducebf`` does not change it either -- it multiplies a *scalar*,
``field_scale``, which is saved here and restored by the driver on resume. So
what has to be carried is the feedback set's driven leaves
(:data:`~defuqumat.scf.fields.FEEDBACK`) and nothing wider.

**The scale and the driven field are one mechanism, not two.** ``field_scale``
riding in :data:`_SCALARS` while the loop reset it to 1.0 on resume was a
``reducebf`` run silently coming back at full field, which is the same silent
loss the driven leaves are carried to prevent, taken one level up; ``run_scf``
restores both in the same place on resume.
"""

from __future__ import annotations

import dataclasses
import json
import warnings
from pathlib import Path
from types import MappingProxyType

import jax.numpy as jnp
import numpy as np

from defuqumat.parallel import PoolStore
from defuqumat.scf.fields import DRIVEN_LEAVES, FEEDBACK

__all__ = ["save_state", "load_state", "state_fingerprint",
           "save_mixer", "load_mixer", "save_pool_rows", "remove_stale_pool_rows",
           "run_fingerprint", "resume_allowed", "save_state_and_mixer",
           "CheckpointMismatch", "UnreadableCheckpoint", "resolve_mismatch",
           "resolve_auto", "loop_keys",
           "auto_root", "automatic_directory", "system_fingerprint",
           "CheckpointedOnSignal", "SCAN_PREFIX", "value_names", "scan_root",
           "scan_directories", "point_options", "walk_point_options",
           "state_origin"]

#: Array-valued fields, stored as their own entries in the ``.npz``. ``None`` is
#: representable: the key is simply absent.
_ARRAYS = (
    "eigenvalues", "occupations", "wavefunctions", "density", "potential",
    "potential_change", "ns",
    # ``tau`` is *state*, not a diagnostic: under a meta-GGA the potential is
    # rebuilt from the density **and** this, and a fixed density alone does not
    # determine it. It was the field the coverage check above was written for --
    # it was missing from the first draft of this list, and a reloaded meta-GGA
    # run would have silently rebuilt a different potential.
    "tau",
)

#: Everything JSON can hold. ``energy_terms`` is a dict of floats and
#: ``magnetization_vector`` a tuple of them.
_SCALARS = (
    "converged", "iterations", "total_energy", "energy_terms", "fermi_energy",
    # ``ethr`` is loop state rather than a report: ``save_in_electrons.f90``
    # writes ``iter, dr2, ethr`` because QE's schedule is indexed on the
    # iteration number, and a resume that re-enters at 1 without it takes the
    # reset and converges on a different schedule than the one it left.
    "homo", "lumo", "accuracy", "ethr", "nspin", "magnetization",
    # The stop the state was converged to, a report like ``accuracy``: a
    # consumer scales a tolerance with it (the elastic constants at
    # ``nspin = 2``). A mid-run state writes ``None``, and a resumed run records
    # its own when it ends.
    "conv_thr",
    # The gap across a fixed filling's cut, one float per channel and NaN where
    # a channel has no band above its cut; a report beside ``homo`` and ``lumo``,
    # carried the same way (JSON writes a NaN and reads it back).
    "cut_gap",
    "absolute_magnetization", "fermi_energy_up", "fermi_energy_down",
    "magnetization_vector", "field_energy", "constraint_energy", "field_scale",
    "efield_energy", "efield_dipole", "berry_dipoles",
    "nspin_mag", "meta_c",
    # The precision the bands ended in: a continuation's electron-count
    # tolerance is looser for a single-precision source (audit ``scf-small`` F2).
    "band_precision",
)

#: Handled specially: a tuple of arrays, one per ultrasoft/PAW species.
_TUPLES = ("becsum",)

#: Not saved, and refused rather than dropped. Empty since I65: the one entry
#: it had, ``magnetic_field``, is :data:`_DRIVEN` now.
_REFUSED = ()

#: Half saved and half rebuilt. A feedback scheme's driven leaves
#: (:data:`~defuqumat.scf.fields.DRIVEN_LEAVES`) are written as ``field_<leaf>``
#: arrays; the rest of the field (the integration spheres, the targets, the
#: gain) is the input's and comes back from the ``calculation`` the state is
#: loaded against, as ``system`` does. A field no controller drove is the
#: calculation's own, unchanged.
_DRIVEN = ("magnetic_field",)

#: Saved by nothing and dropped on purpose: these are what the run *reported*,
#: not what it converged to. A checkpoint is a state to continue from -- the
#: stress is recomputed from the state in one strain gradient, the solver record
#: and the iteration history describe a run that is over. A reloaded result is
#: therefore a state and not a report, which :func:`load_state` says in its
#: docstring rather than leaving to be noticed.
#:
#: The site charges and moments are reports of the same kind and are dropped for
#: a second reason as well: they are a contraction of the *density* against the
#: integration spheres, costing about 2 ms, and the spheres are a function of the
#: geometry. Carrying them would let a pair computed for one geometry ride along
#: beside a density reloaded into another -- the ``at_cell`` defect one layer up.
#: :meth:`Calculation.site_moments` recomputes them from the loaded density.
#: ``constraint_residual`` is dropped for the same pair of reasons as the site
#: moments: it is a report rather than state, and it is a contraction of the
#: *density* against the constraint's target, so
#: ``MagneticField.cell_residual`` recomputes it from the loaded density. The
#: target itself rides on ``magnetic_field``, which is carried.
#: ``orientation_torque`` is dropped for the same pair of reasons again: it is
#: the last iteration's ``integral of B[rho_in] x m_out``, a report of the run,
#: and a contraction of the output density against the input potential, which a
#: resumed run recomputes at its first iteration.
#: ``meta_c_field``, the local mBJ's ``c(r)`` (P182), is dropped as a report of
#: the same kind: it is a function of the density alone, rebuilt by the first
#: potential of a resumed run, and its cell mean is carried as ``meta_c``.
#: ``ns_distance_from_start`` is dropped as a report too: it measures one run
#: against the ``ns`` it was handed, and a resumed run reports its own, from the
#: checkpoint's ``ns``.
#: ``site_torques`` (P218, ``turn_sites``) is dropped for the reasons of
#: ``orientation_torque``: the last iteration's residual torque on each turned
#: atom, a report, recomputed by the first iteration of a resumed run.
_DROPPED = ("stress", "solver", "history", "site_charges", "site_moments",
            "site_residuals", "constraint_residual", "orientation_torque",
            "meta_c_field", "ns_distance_from_start", "site_torques")

#: Reconstructed from what the caller supplies on load. ``system`` comes back
#: directly; ``hubbard_setup`` is ``Calculation.hubbard``, which
#: :func:`load_state` takes off a ``calculation`` when one is given and leaves
#: ``None`` when it is not -- ``build_hubbard_setup`` needs the datasets as well
#: as the card, and a bare system does not carry them.
_FROM_CALLER = ("system", "hubbard_setup")

#: Bumped when the layout changes in a way an older file cannot be read as.
FORMAT_VERSION = 1


def state_fingerprint(result) -> dict:
    """The shapes and counts a continuation has to agree on.

    Not a hash of the input file: two runs that differ in ``conv_thr`` or in
    their mixing share a state perfectly well, and refusing that would make
    checkpoints useless for exactly the restart they exist for. What must match
    is the basis, the k-set, the spin regime and the electron count -- which is
    what :func:`~defuqumat.scf.continuation._check_grid` checks, one layer down.
    """
    density = np.shape(result.density)
    store = result.wavefunctions
    # A k-point pool's store is fingerprinted as the whole set it is a share
    # of, so that a checkpoint written by pools and one written by a single
    # process describe the same state the same way.
    wavefunctions = ((store.array.shape[0], store.nk) + store.array.shape[2:]
                     if isinstance(store, PoolStore) else np.shape(store))
    system = getattr(result, "system", None)
    return {
        "density_shape": list(density),
        "wavefunction_shape": list(wavefunctions),
        "nspin": int(result.nspin),
        "nspin_mag": int(result.nspin_mag),
        "nbecsum": len(result.becsum or ()),
        "natoms": (None if system is None
                   else len(np.asarray(system.structure.types))),
        "types": (None if system is None
                  else [int(t) for t in np.asarray(system.structure.types)]),
    }


# --- the run fingerprint ----------------------------------------------------
#
# ``state_fingerprint`` is shapes and counts, so a directory named at two runs
# resumed the other run's state wherever the shapes agreed (``OPEN.md`` Part
# XXXII item 7, ``plans/memory-management.md`` Phase 3 step 3a). A resume
# restores the loop's count, ``ethr``, the Anderson history and drops any seed,
# and for a magnet or a DFT+U run the start decides which self-consistent
# solution is reached, so a resume of a neighbour's state is a wrong number. The
# run fingerprint is what decides that solution, and the resume branch of
# ``run_scf`` compares it before it loads anything.

#: What a run-fingerprint mismatch on the resume branch of ``run_scf`` does.
#: ``"fresh"`` warns (``UserWarning``) naming the keys and starts from the seed
#: as if the directory were empty; ``"raise"`` raises
#: :class:`CheckpointMismatch` naming them.
MISMATCH_POLICIES = ("fresh", "raise")
#: The default, the user's choice of 2026-12-01. The one line to change.
DEFAULT_MISMATCH = "fresh"
#: The environment variable read when ``run_scf(checkpoint_mismatch=None)``.
MISMATCH_ENV = "DEFUQUMAT_CHECKPOINT_MISMATCH"


class CheckpointMismatch(ValueError):
    """A checkpoint written by another run, refused by name.

    ``keys`` are the run-fingerprint entries that differ.
    """

    def __init__(self, message, keys):
        super().__init__(message)
        self.keys = tuple(keys)


class UnreadableCheckpoint(ValueError):
    """A state file that cannot be read: truncated, not an ``.npz``, or another format.

    A ``ValueError`` as before, and its message names the file. ``run_scf``
    raises it in a directory the caller named and, in an automatic folder,
    warns and starts the run fresh.
    """


def resolve_mismatch(policy=None) -> str:
    """The policy in force: the argument, else :data:`MISMATCH_ENV`, else the default."""
    import os

    if policy is None:
        policy = os.environ.get(MISMATCH_ENV) or DEFAULT_MISMATCH
    policy = str(policy).strip().lower()
    if policy not in MISMATCH_POLICIES:
        raise ValueError(
            f"checkpoint_mismatch = {policy!r}: it is one of {MISMATCH_POLICIES} "
            f"(also read from {MISMATCH_ENV})")
    return policy


# The automatic directory (step 3b of ``plans/memory-management.md``). With the
# switch on, a ``run_scf`` that names no ``checkpoint_dir`` writes to and
# resumes from ``<root>/<digest>/``, the digest being :func:`run_tag` of the
# run fingerprint, so two runs that could reach different solutions never share
# a folder. One state per fingerprint, the newest write replacing the older;
# the code deletes nothing (the user's choices of 2026-12-01).

#: What ``run_scf(auto_checkpoint=...)`` and :data:`AUTO_ENV` accept.
AUTO_SWITCH = ("on", "off")
#: The default of the switch. The one line to change when the user turns it on.
DEFAULT_AUTO = "off"
#: The environment variable read when ``run_scf(auto_checkpoint=None)``.
AUTO_ENV = "DEFUQUMAT_AUTO_CHECKPOINT"
#: The environment variable that moves the folder holding the digest folders.
ROOT_ENV = "DEFUQUMAT_CHECKPOINT_ROOT"
#: The folder under the working directory when :data:`ROOT_ENV` is not set.
AUTO_FOLDER = "defuqumat-checkpoints"
#: The starts that are another run's computed state. A run given one of them
#: takes no automatic directory, read or written: ``starting_from`` is not in
#: the run fingerprint at all, and a computed density or set of states is
#: reproducible only to round-off, so its digest (:func:`seed_digest`) would
#: name a new folder after every resume of the run that computed it.
#: ``starting_ns`` and ``mixing_fixed_ns`` are not here: a seeded occupation
#: matrix is built from the input (``seed_occupations``) and is in the digest.
AUTO_REFUSING_SEEDS = ("starting_from", "starting_density", "starting_becsum",
                       "starting_wavefunctions", "starting_tau")


def resolve_auto(value=None) -> bool:
    """Whether the automatic directory is on: the argument, else :data:`AUTO_ENV`, else the default.

    ``True``/``False`` and ``'on'``/``'off'`` are accepted, any case.
    """
    import os

    if value is None:
        value = os.environ.get(AUTO_ENV) or DEFAULT_AUTO
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    text = str(value).strip().lower()
    if text not in AUTO_SWITCH:
        raise ValueError(
            f"auto_checkpoint = {value!r}: it is one of {AUTO_SWITCH} or a bool "
            f"(also read from {AUTO_ENV})")
    return text == "on"


def auto_root() -> Path:
    """The folder holding the digest folders: :data:`ROOT_ENV`, else ``./defuqumat-checkpoints``.

    Absolute, read from the working directory at the time of the call, so a
    run that changes directory later keeps writing where it started.
    """
    import os

    root = os.environ.get(ROOT_ENV)
    if root:
        return Path(root).expanduser().absolute()
    return Path.cwd().absolute() / AUTO_FOLDER


def loop_keys(rotate_moments=False, turn_sites=False) -> dict:
    """The options of the SCF loop that decide which solution it reaches.

    ``rotate_moments`` and ``turn_sites`` turn the moments inside the loop, so a
    run with one of them can end in another state than the same run without
    it, and must not resume its file (second read of ``fc16a8fe``). Each is in
    the fingerprint only when it is not at its default, so the fingerprint of
    every other run, and every file written before, is unchanged.
    """
    out = {}
    if rotate_moments:
        out["rotate_moments"] = True
    if turn_sites is not False and turn_sites is not None:
        out["turn_sites"] = (turn_sites if isinstance(turn_sites, bool)
                             else [int(a) for a in turn_sites])
    return out


def automatic_directory(calculation, auto=None, loop=None, **start) -> Path | None:
    """The automatic checkpoint directory of this run, or ``None`` for none.

    ``None`` when the switch (:func:`resolve_auto`) is off, or when ``start``
    names one of :data:`AUTO_REFUSING_SEEDS`. Otherwise
    ``auto_root() / run_tag(run_fingerprint(calculation, seeds))``, the seeds
    being :func:`seed_digest` of the ``starting_ns`` and ``mixing_fixed_ns`` in
    ``start``, and ``loop`` (:func:`loop_keys`). Nothing is created here; the
    first write makes the folder.
    """
    if not resolve_auto(auto):
        return None
    if any(start.get(name) is not None for name in AUTO_REFUSING_SEEDS):
        return None
    seeds = seed_digest(starting_ns=start.get("starting_ns"),
                        mixing_fixed_ns=start.get("mixing_fixed_ns") or 0)
    return auto_root() / run_tag(run_fingerprint(calculation, seeds=seeds, loop=loop))


# The scans (step 3c of ``plans/memory-management.md``). A workflow that runs
# one SCF per value -- a spiral ``q``, a direction of the moment, a field --
# gives each SCF a folder of its own under one scan folder, so a scan killed at
# its fifth point and resubmitted with the same command reruns only from the
# fifth: the finished points resume their converged state (about one iteration) and
# the fifth its last write.

#: The prefix of a scan folder under a checkpoint root.
SCAN_PREFIX = "scan-"


class CheckpointedOnSignal(BaseException):
    """A SIGTERM stopped an SCF with a checkpoint, after its state was written.

    ``directory`` holds the state and the mixer history of the last completed
    iteration (``iterations``), so the same command resumes there. On one
    process ``run_scf`` first raises the signal again with the caller's handler
    back in place, so with the default handler the process dies of SIGTERM and
    this is never seen; it is raised when that handler returns, and under
    k-point pools. A ``BaseException``, as ``KeyboardInterrupt`` is: the
    process was asked to stop, and a workflow's ``except Exception`` must not
    carry on to its next point.
    """

    def __init__(self, directory, iterations):
        self.directory = Path(directory)
        self.iterations = int(iterations)
        super().__init__(
            f"a SIGTERM stopped the SCF after iteration {self.iterations}; its "
            f"state and mixer history are in {self.directory}, and the same "
            "command resumes from there")


def value_names(prefix, values) -> list[str]:
    """One readable folder name per value, the same in every process.

    ``q_0.125_0_0``: each component rounded to 1e-8 and printed with eight
    significant digits, ``-0`` printed as ``0``. A value met again later in
    the list (a walk out and back, a hysteresis loop) gets ``-2``, ``-3``, ...,
    since its second visit can land on another branch than its first and must
    not resume it.
    """
    names, seen = [], {}
    for value in values:
        parts = [format(round(float(x), 8) + 0.0, ".8g")
                 for x in np.asarray(value, dtype=float).reshape(-1)]
        name = "_".join([prefix, *parts])
        seen[name] = seen.get(name, 0) + 1
        names.append(name if seen[name] == 1 else f"{name}-{seen[name]}")
    return names


def scan_root(options) -> tuple[Path | None, bool]:
    """The root of a scan's folders and whether it is the automatic one.

    The ``checkpoint_dir`` the caller named, else, with the automatic switch on
    (:func:`resolve_auto` of ``options['auto_checkpoint']``), :func:`auto_root`.
    ``(None, False)`` for neither, and for an automatic switch with a computed
    start in ``options`` (:data:`AUTO_REFUSING_SEEDS`), as for one SCF.
    """
    named = options.get("checkpoint_dir")
    if named is not None:
        return Path(named), False
    switch = options.get("auto_checkpoint")
    if switch is False or not resolve_auto(switch):
        return None, False
    if any(options.get(name) is not None for name in AUTO_REFUSING_SEEDS):
        return None, False
    return auto_root(), True


def scan_directories(kind, system, pseudos, values, names, chain, options,
                     extra=None) -> tuple[tuple[Path, ...] | None, bool]:
    """The folder of each point of a scan, and whether they are automatic.

    ``<root>/scan-<kind>-<digest>/<name>``, the root from :func:`scan_root`
    and ``None`` for none. **The digest is the whole scan input**: the base
    system's fingerprint with its named seeds and loop options
    (:func:`system_fingerprint`), the full ordered list of ``values``, the
    ``chain`` choice, the ``magnetization`` option of ``run_scf`` (how a
    seed's moment crosses into a point) and ``extra``, the other options that
    change the start of a point. A scan keeps one state per value, and the code
    deletes none of them.

    **Why the walk is in the name.** A warm-started scan starts each point from
    the converged state of the one before it, and with a U or several magnetic
    minima the order of the walk can decide which branch a point lands on. The
    state of a point is then a property of the walk and not of its value
    alone, and its run fingerprint (which holds the value, not the walk) cannot
    tell two walks apart. So a rerun of the same command finds its folder, and
    a scan with another list, order or ``chain`` finds another folder and
    starts fresh. The point's own fingerprint stays the second guard. A cold
    scan pays for this with a fresh start when only the order changed, which
    costs iterations and not the answer.
    """
    root, automatic = scan_root(options)
    if root is None:
        return None, False
    loop = loop_keys(options.get("rotate_moments", False),
                     options.get("turn_sites", False))
    seeds = seed_digest(
        starting_density=options.get("starting_density"),
        starting_becsum=options.get("starting_becsum"),
        starting_ns=options.get("starting_ns"),
        starting_wavefunctions=options.get("starting_wavefunctions"),
        starting_tau=options.get("starting_tau"),
        mixing_fixed_ns=options.get("mixing_fixed_ns") or 0)
    digest = _digest({
        "kind": str(kind),
        "base": system_fingerprint(system, pseudos, seeds=seeds, loop=loop),
        "values": [np.asarray(v, dtype=float) for v in values],
        "chain": bool(chain),
        # How a continuation's magnetization crosses into each point
        # (``run_scf(magnetization=...)``), which the walk forwards.
        "magnetization": str(options.get("magnetization", "auto")),
        "extra": dict(extra or {}),
    })
    folder = root.absolute() / f"{SCAN_PREFIX}{kind}-{digest}"
    return tuple(folder / name for name in names), automatic


def point_options(options, directory, automatic) -> dict:
    """The ``run_scf`` options of one point of a scan.

    Its own folder as ``checkpoint_dir`` and the automatic switch off, so a
    point never shares the folder of a plain SCF of the same system. In an
    automatic scan the folder is the code's (``checkpoint_automatic``): an old
    file never resumes, a file of another run, an unreadable one or a failed
    electron count starts the point fresh. ``resume_over_seed`` lets the
    folder's state win over the seed a warm walk hands the point, unless the
    caller named a ``starting_from`` of its own, which is not in the digest.
    """
    out = {**options, "auto_checkpoint": False}
    if directory is None:
        return out
    out["checkpoint_dir"] = directory
    if automatic:
        out["checkpoint_automatic"] = True
    if options.get("starting_from") is None:
        out["resume_over_seed"] = True
    return out


def state_origin(directory, state_name):
    """The ``origin`` of the state in ``directory``, or ``None``.

    Made by ``run_scf`` when a run with a ``checkpoint_note`` starts fresh and
    kept across its resumes, so it names one start of a point and not one write.
    ``None`` for no folder, no file, a file that cannot be read or one without
    a note.
    """
    if directory is None:
        return None
    path = Path(directory) / state_name
    if not path.exists():
        return None
    try:
        return (checkpoint_meta(path).get("note") or {}).get("origin")
    except UnreadableCheckpoint:
        return None


def walk_point_options(options, directory, automatic, state_name, seed_name=None,
                       seed_converged=None, seed_origin=None) -> dict:
    """:func:`point_options` for a point of a warm walk, with its seed recorded.

    ``seed_name`` is the folder name of the point the seed came from (``None``
    for the first point, which has no seed), ``seed_converged`` whether that
    point converged and ``seed_origin`` its :func:`state_origin`. They go into
    the state files of this point (``checkpoint_note``, the metadata key
    ``note``), and a resume keeps the note of the file.

    **A state seeded from an unconverged point is not resumed over a converged
    seed.** A walk hands each point the state of the one before whether it
    converged or not, and with a U or several minima a point started from an
    unconverged state can sit on another branch than the walk from a converged
    one. So when the file of this point says its seed was unconverged and the
    seed handed now converged, ``resume_over_seed`` is dropped: the point
    starts from the seed, with a warning, and its first write replaces the
    file. Measured on the hydrogen chain at 16 Ry (review of ``531f2e11``):
    two points stopped at two iterations, then the same scan to convergence,
    resumed point 2 from its own file, seeded from point 1 at iteration 2.
    **Nor is a state seeded from another start of the point before.** When
    that point was started again (for the reason above, or because its own
    file was another run's), its ``origin`` is new, and every later point of
    the walk whose note holds the old one starts from its seed too. Measured on
    the same chain with three ``q`` and the first point capped at five
    iterations (it converges in nine, the warm ones in three): the rerun
    started point 2 afresh and resumed point 3 from the state seeded by the
    old point 2, at iteration 4; now point 3 starts at iteration 1 as well.
    ``state_name`` is the file name of the state in ``directory``.
    """
    out = point_options(options, directory, automatic)
    if directory is None:
        return out
    out["checkpoint_note"] = {
        "seed": seed_name,
        "seed_converged": None if seed_name is None else bool(seed_converged),
        "seed_origin": seed_origin}
    if seed_name is None or not out.get("resume_over_seed"):
        return out
    path = Path(directory) / state_name
    if not path.exists():
        return out
    try:
        note = checkpoint_meta(path).get("note") or {}
    except UnreadableCheckpoint:
        return out
    why = None
    if note.get("seed_converged") is False and seed_converged:
        why = (f"was started from {note.get('seed')!r} before that point "
               f"converged, and the seed handed now from {seed_name!r} is converged")
    elif note.get("seed_origin") is None or note.get("seed_origin") != seed_origin:
        why = (f"was started from another state of {seed_name!r} than the one "
               "the walk hands it now (that point was started again)")
    if why is not None:
        out.pop("resume_over_seed")
        warnings.warn(
            f"the state in {directory} {why}; starting from the seed, and the "
            "first write replaces the file", UserWarning, stacklevel=3)
    return out


#: Fields of :class:`~defuqumat.system.builder.System` left out of the run
#: fingerprint, each because it does not change which self-consistent solution
#: the SCF reaches. Every other field is in, so a field added to ``System`` is
#: in by default; ``tests/unit/test_checkpoint_fingerprint.py`` asserts that the
#: two lists cover ``dataclasses.fields(System)``.
RUN_EXCLUDED = MappingProxyType({
    # A resume is allowed to change the band count: the driver drops the
    # occupations and says so (``test_a_resume_that_changes_nbnd_...``).
    "nbnd": "a resume may change the band count; the occupations are dropped",
    "calculation": "the kind of run around the SCF, not the SCF",
    "tstress": "a report computed after convergence",
    "berry": "only the defaults of get_polarization; an SCF ignores it",
    "relax": "the optimizer's settings, read by run_relax and not by the SCF",
    "vdw_corr": "D2 is a pair sum over the nuclei outside v_of_rho",
    "london_s6": "D2, outside v_of_rho",
    "london_rcut": "D2, outside v_of_rho",
    "london_c6": "D2, outside v_of_rho",
    "london_rvdw": "D2, outside v_of_rho",
})


def _canonical(value):
    """A JSON-able image of ``value`` that two equal inputs give alike.

    Floats are rounded to twelve decimals, so the image does not depend on the
    last bit of an arithmetic that built the input twice; ``-0.0`` is ``0.0``.
    """
    import jax

    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return format(round(float(value), 12) + 0.0, ".12g")
    if isinstance(value, (complex, np.complexfloating)):
        return [_canonical(value.real), _canonical(value.imag)]
    if isinstance(value, (np.ndarray, jax.Array)):
        array = np.asarray(value)
        if np.iscomplexobj(array):
            return [_canonical(array.real), _canonical(array.imag)]
        return [_canonical(x) for x in array.reshape(-1).tolist()] + [list(array.shape)]
    if isinstance(value, (tuple, list)):
        return [_canonical(x) for x in value]
    if isinstance(value, (set, frozenset)):
        # Iteration order of a set of strings changes from process to process.
        return sorted((_canonical(x) for x in value),
                      key=lambda x: json.dumps(x, sort_keys=True))
    if isinstance(value, dict):
        return {str(k): _canonical(v) for k, v in sorted(value.items(), key=str)}
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value):
        return {"__type__": type(value).__name__,
                **{f.name: _canonical(getattr(value, f.name))
                   for f in dataclasses.fields(value)}}
    import types

    if isinstance(value, (types.FunctionType, types.MethodType,
                          types.BuiltinFunctionType, types.ModuleType, type)):
        # Code is not a value: its ``__dict__`` is empty whatever it computes.
        raise TypeError(
            f"the run fingerprint cannot hold a {type(value).__name__} "
            f"({getattr(value, '__qualname__', value)!r}), which has no address-free "
            "value; teach checkpoint._canonical what it stands for")
    if hasattr(value, "__dict__"):
        return {"__type__": type(value).__name__,
                **{k: _canonical(v) for k, v in sorted(vars(value).items())}}
    text = repr(value)
    if " at 0x" in text:
        # An address would give every process its own digest, and under
        # ``'fresh'`` every resubmitted job would then start over in silence.
        raise TypeError(
            f"the run fingerprint cannot hold a {type(value).__name__}, whose "
            "repr is an address; teach checkpoint._canonical its fields")
    return text


def _digest(value) -> str:
    import hashlib

    text = json.dumps(_canonical(value), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _dataset_digest(pseudo) -> str:
    """The content of one dataset, not its file name: every array bit for bit."""
    import hashlib

    digest = hashlib.sha256()

    def walk(value, depth=0):
        if depth > 6:
            return
        if isinstance(value, np.ndarray):
            array = np.ascontiguousarray(value)
            digest.update(f"{array.dtype}{array.shape}".encode())
            digest.update(array.tobytes())
        elif dataclasses.is_dataclass(value):
            digest.update(type(value).__name__.encode())
            for f in dataclasses.fields(value):
                if f.name == "path":
                    continue
                digest.update(f.name.encode())
                walk(getattr(value, f.name), depth + 1)
        elif isinstance(value, (tuple, list)):
            digest.update(b"[")
            for entry in value:
                walk(entry, depth + 1)
            digest.update(b"]")
        elif isinstance(value, dict):
            for key in sorted(value, key=str):
                digest.update(str(key).encode())
                walk(value[key], depth + 1)
        else:
            digest.update(repr(value).encode())

    walk(pseudo)
    return digest.hexdigest()[:16]


def _array_digest(value) -> str | None:
    """Bytes of an array rounded to 1e-9, so a seed rebuilt the same way agrees.

    Not :func:`_canonical`, which turns every number into text: a seed can be
    the whole wavefunction set, so it is read in blocks of 4M numbers and never
    copied whole.
    """
    import hashlib

    if value is None:
        return None
    array = np.asarray(value)
    digest = hashlib.sha256(f"{array.shape}{np.iscomplexobj(array)}".encode())
    flat = array.reshape(-1)
    block = 1 << 22
    for start in range(0, flat.size, block):
        piece = flat[start:start + block]
        parts = (piece.real, piece.imag) if np.iscomplexobj(piece) else (piece,)
        for part in parts:
            # A host-side digest, not a computation: the rounding is done in
            # one precision whatever the seed's dtype is.
            rounded = np.round(np.asarray(part, dtype=np.float64), 9) + 0.0
            digest.update(np.ascontiguousarray(rounded).tobytes())
    return digest.hexdigest()[:16]


def seed_digest(starting_density=None, starting_becsum=None, starting_ns=None,
                starting_wavefunctions=None, starting_tau=None,
                mixing_fixed_ns=0) -> str:
    """One digest of the start a caller named on ``run_scf``'s line.

    ``mixing_fixed_ns`` is with them because it holds ``ns`` at its start for
    that many iterations, which is how a DFT+U run is steered to one of its
    solutions.
    """
    becsum = (None if starting_becsum is None
              else [_array_digest(block) for block in starting_becsum])
    return _digest({
        "starting_density": _array_digest(starting_density),
        "starting_becsum": becsum,
        "starting_ns": _array_digest(starting_ns),
        "starting_wavefunctions": _array_digest(starting_wavefunctions),
        "starting_tau": _array_digest(starting_tau),
        "mixing_fixed_ns": int(mixing_fixed_ns or 0),
    })


def run_fingerprint(calculation, seeds=None, loop=None) -> dict:
    """What decides which self-consistent solution an SCF reaches, one digest per key.

    Built from the :class:`~defuqumat.scf.driver.Calculation` the run uses, so
    it cannot drift from what the run used. **In**: every field of its
    ``System`` except :data:`RUN_EXCLUDED`, which takes in the positions, the
    cell, the species, the cutoffs, the k-set and its weights, the spin regime,
    ``starting_magnetization``, ``starting_moments``, ``angle1``/``angle2``,
    ``tot_magnetization``, the Hubbard input with its orbital and tensor
    constraints, the applied field and the constraint with their parameters
    (``reducebf`` and ``fsm_update`` too), ``spiral_q``, ``soc_scale``,
    ``lspinorb``, the functional overrides, the smearing, the symmetry switches,
    the electric fields and the 2D cutoff. Beside them the derived counts
    ``npol`` and ``nspin_mag``, the content of each dataset the run holds
    (:func:`_dataset_digest`, so a renamed file is the same dataset and an
    edited one is not), the quantization axis the GGA's sign is taken on, and
    the dense FFT grid.

    **Out**, because each only changes the path to the same solution:
    ``conv_thr`` (so a tighter rerun resumes, which is what the checkpoint is
    for), the mixer and its settings, the iteration cap and ``max_seconds``,
    the batching and memory dials, the precision policy, ``startingwfc`` and
    ``diago_thr_init``; and the :data:`RUN_EXCLUDED` fields.

    **The seeds the caller named are in**, as ``seeds`` (:func:`seed_digest`,
    passed in by ``run_scf`` before its resume branch drops them). A seed
    decides the solution as much as a starting moment does: on the hydrogen
    atom a converged run at ``m = +1`` left its file, and the same command
    seeded with the density of the ``m = -1`` solution resumed and returned
    ``+1``, where without the directory it returned ``-1`` (review of
    ``ea0feef1``). A resubmitted line carries the same seed, so it still
    resumes. A seed the facade inherits from a parent calculator is passed as
    ``starting_from``, which the driver never resumes over, so it is not here.

    **Two options of the loop are in when they are set**, ``rotate_moments``
    and ``turn_sites`` (``loop``, :func:`loop_keys`): they turn the moments
    inside the loop, so they decide where it ends.

    It errs on the side of too much: a key too many costs a fresh start, a key
    missing is a wrong number.
    """
    out = system_fingerprint(calculation.system, calculation.pseudos,
                             seeds=seeds, loop=loop)
    out["quantization_axis"] = _digest(getattr(calculation, "quantization_axis", None))
    out["fft_grid"] = _digest(tuple(calculation.basis.dense.grid))
    return out


def system_fingerprint(system, pseudos, seeds=None, loop=None) -> dict:
    """The part of :func:`run_fingerprint` that needs no ``Calculation``.

    Every key but ``quantization_axis`` and ``fft_grid``, which the
    ``Calculation`` derives from the same system. A scan folder is named from it
    (:func:`scan_directories`), since a workflow knows its system and datasets
    before it builds the calculation of any point.
    """
    out = {"seeds": seed_digest() if seeds is None else seeds}
    for field in dataclasses.fields(system):
        name = field.name
        if name in RUN_EXCLUDED:
            continue
        value = getattr(system, name)
        if name == "cell":
            value = {"at": value.at, "alat": value.alat, "ibrav": value.ibrav}
        elif name == "structure":
            value = {"positions": value.positions, "types": value.types,
                     "species": [s.name for s in value.species]}
        elif name == "kpoints":
            value = {"coords": value.coords, "weights": value.weights,
                     "gamma_only": value.gamma_only,
                     "spin_normalized": value.spin_normalized,
                     # A wedge is read off this flag, never off the weights
                     # (the trap list), so it is part of what the k-set is.
                     "reduced": value.reduced}
        out[name] = _digest(value)
    out["npol"] = _digest(system.npol)
    out["nspin_mag"] = _digest(system.nspin_mag)
    out["datasets"] = _digest([_dataset_digest(p) for p in pseudos])
    for name, value in (loop or {}).items():
        out[name] = _digest(value)
    return out


#: What reading a damaged ``.npz`` raises: a truncated file is a
#: ``BadZipFile`` at the open or a bad CRC at a read, an empty one an
#: ``EOFError``, a file without ``__meta__`` a ``KeyError``.
def _damaged():
    import zipfile
    import zlib

    return (zipfile.BadZipFile, zlib.error, EOFError, KeyError, ValueError)


def checkpoint_meta(path) -> dict:
    """The metadata of a state file, read without its arrays.

    A file that cannot be read raises :class:`UnreadableCheckpoint`, naming it.
    """
    try:
        with np.load(Path(path), allow_pickle=False) as handle:
            return json.loads(bytes(handle["__meta__"]).decode("utf-8"))
    except _damaged() as failure:
        raise UnreadableCheckpoint(
            f"the checkpoint {path} cannot be read ({type(failure).__name__}: "
            f"{failure}); it is truncated or not a state file. Remove it, or "
            f"name another checkpoint_dir") from failure


def differing_keys(stored: dict, current: dict) -> list:
    """The run-fingerprint keys whose digests differ, a key on one side only included."""
    return sorted(key for key in set(stored) | set(current)
                  if stored.get(key) != current.get(key))


def resume_allowed(path, calculation, policy=None, require=False, meta=None,
                   seeds=None, quiet=False, loop=None) -> bool:
    """Whether the state in ``path`` is this run's, so ``run_scf`` may resume it.

    ``True``: resume (or, for a spiral at another ``q``, P216's transported
    seed). ``False``: the file is another run's and ``policy`` is ``"fresh"``,
    which has warned. Under ``"raise"`` a mismatch raises
    :class:`CheckpointMismatch`.

    A file written before the run fingerprint existed has no
    ``run_fingerprint`` key; it resumes as before unless ``require`` is set,
    which is for a directory the code names itself (step 3b), where such a file
    is never this run's by construction. ``spiral_q`` is left to
    :func:`written_at_another_q` when the file records one: a checkpoint of
    another wavevector is a seed carried by the transport, not a resume.
    ``seeds`` is :func:`seed_digest` of the start the caller named, ``None``
    for none. ``quiet`` returns the answer without warning or raising, for a
    caller that only needs to know what the driver will decide.
    """
    policy = resolve_mismatch(policy)
    meta = checkpoint_meta(path) if meta is None else meta
    stored = meta.get("run_fingerprint")
    if stored is None:
        if not require:
            return True
        keys = ["run_fingerprint"]
        why = "it was written before the run fingerprint existed"
    else:
        keys = differing_keys(stored, run_fingerprint(calculation, seeds=seeds,
                                                      loop=loop))
        if (meta.get("spiral_q") is not None
                and getattr(calculation.system, "spiral_q", None) is not None):
            keys = [key for key in keys if key != "spiral_q"]
        if not keys:
            return True
        why = f"{', '.join(keys)} differ"
    if quiet:
        return False
    message = (f"the checkpoint in {Path(path).parent} was written by another run: "
               f"{why}")
    if policy == "raise":
        raise CheckpointMismatch(
            message + ". Name another checkpoint_dir, empty this one, or pass "
            "checkpoint_mismatch='fresh' to start from the seed", keys)
    warnings.warn(message + "; starting from this run's own start as if the "
                  "directory were empty, and the file will be overwritten by "
                  "this run's first write", UserWarning, stacklevel=3)
    return False


def _describe(fingerprint) -> str:
    return (f"density {tuple(fingerprint['density_shape'])}, "
            f"wavefunctions {tuple(fingerprint['wavefunction_shape'])}, "
            f"nspin {fingerprint['nspin']}")


def _refusal(result) -> str | None:
    """Why this state cannot be written, or ``None`` if it can.

    One place rather than two: the mid-SCF checkpoint, the pooled one and the
    converged one go through the same test. It refused a fixed-spin-moment
    run's driven field until the controller's leaves were written
    (:func:`_driven_payload`), and nothing else has needed refusing since; it
    is kept as the one hook a future refusal belongs in, which the pooled
    writer calls before any pool writes its rows.
    """
    return None


def _driven_payload(result) -> tuple[dict, dict | None]:
    """The feedback controller's leaves as ``field_<leaf>`` arrays, and its metadata.

    ``({}, None)`` for a run with no field, or with a field no controller
    drives: an applied field and a penalty constraint are the input's to the
    end, and a resume rebuilds them from ``scf.in``.
    """
    field = getattr(result, "magnetic_field", None)
    if field is None or getattr(field, "constraint", "none") not in FEEDBACK:
        return {}, None
    arrays = {}
    for leaf in DRIVEN_LEAVES:
        value = getattr(field, leaf)
        if value is not None:
            arrays[f"field_{leaf}"] = np.asarray(value)
    meta = {"constraint": field.constraint, "fsm_update": field.fsm_update,
            "leaves": sorted(name[len("field_"):] for name in arrays)}
    return arrays, meta


def _restore_driven_field(driven, saved, calculation, path, strict):
    """The field the run held: the input's, with the controller's leaves poured back.

    ``driven`` is the file's ``driven_field`` metadata or ``None``; ``saved``
    the ``field_<leaf>`` arrays. Returns ``None`` where there is nothing to
    rebuild against, which is what a load without a ``calculation`` has always
    given back for a field.
    """
    import equinox as eqx

    template = None if calculation is None else calculation.magnetic_field
    if driven is None:
        if template is not None and template.constraint in FEEDBACK:
            # A file from a run with no controller, loaded against one that
            # has: the resume would drive the field from the input's value
            # while the density was converged beside another field or none.
            _refuse(f"{path} carries no driven field and this calculation's "
                    f"field is driven by the {template.constraint!r} "
                    "fixed-spin-moment scheme: the state was written by a "
                    "different run", strict)
        return template
    if template is None:
        _refuse(f"{path} holds a field driven by the {driven['constraint']!r} "
                "fixed-spin-moment scheme, which is only its controller's leaves: "
                "the integration spheres, the targets and the gain are the "
                "input's. Pass calculation= built from the same input to load it"
                if calculation is None else
                f"{path} holds a field driven by the {driven['constraint']!r} "
                "fixed-spin-moment scheme and this calculation has no field at "
                "all", strict)
        return None
    if (template.constraint != driven["constraint"]
            or template.fsm_update != driven["fsm_update"]):
        _refuse(f"{path} holds a field driven by {driven['constraint']!r} with the "
                f"{driven['fsm_update']!r} update, and this calculation's field "
                f"is {template.constraint!r} with {template.fsm_update!r}: the "
                "controller's state belongs to another problem", strict)
        return template
    dtype = jnp.asarray(template.uniform).dtype
    field = template
    for leaf in DRIVEN_LEAVES:
        value = saved.get(f"field_{leaf}")
        if value is None:
            # Absent in the file is ``None`` in the run that wrote it: the
            # secant's previous pair before its first step. The input's field
            # has ``None`` there as well, except ``uniform``, which is never
            # ``None`` and so is always written.
            continue
        current = getattr(template, leaf)
        if current is not None and np.shape(current) != np.shape(value):
            _refuse(f"{path} holds the driven {leaf} with shape {np.shape(value)} "
                    f"and this calculation's is {np.shape(current)}", strict)
            return template
        field = eqx.tree_at(lambda f, leaf=leaf: getattr(f, leaf), field,
                            jnp.asarray(value, dtype=dtype),
                            is_leaf=lambda x: x is None)
    return field


def _refuse(message, strict) -> None:
    if strict:
        raise ValueError(message)
    warnings.warn(message, stacklevel=4)


def save_state(result, path, run=None) -> Path:
    """Write a converged :class:`SCFResult` to ``path`` as a ``.npz``.

    The wavefunctions dominate the file -- ``nspin nk nbnd npwx`` complex, which
    is tens of gigabytes on a large cell -- so this is a scratch-directory
    operation, not something to do every iteration without meaning to.

    ``run`` is the :func:`run_fingerprint` of the run that wrote the state,
    stored beside the shape fingerprint; ``run_scf``'s own writes pass it.
    """
    path = Path(path)
    _write_npz(path, _state_payload(result, run=run)).replace(path)
    return path


def _scratch(path) -> Path:
    """A scratch name beside ``path`` that no other process or write shares.

    ``<name>.<pid>-<random>.partial.npz``: two processes of one fingerprint in
    one folder (array tasks sharing a ground state) wrote the same
    ``<name>.partial.npz`` before, and one could move the other's half-written
    file into place.
    """
    import os
    import uuid

    path = Path(path)
    return path.with_name(f"{path.name}.{os.getpid()}-{uuid.uuid4().hex[:8]}"
                          ".partial.npz")


def _write_npz(path, payload) -> Path:
    """``payload`` written beside ``path`` as a scratch file; returns the scratch.

    The caller moves it into place, so an interrupted write never leaves a half
    file that a resume would read as a state.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = _scratch(path)
    np.savez(scratch, **payload)
    return scratch


def _with_meta(payload, meta) -> dict:
    payload["__meta__"] = np.frombuffer(json.dumps(meta).encode("utf-8"),
                                        dtype=np.uint8)
    return payload


def _stamped(payload, stamp) -> dict:
    meta = json.loads(bytes(payload["__meta__"]).decode("utf-8"))
    meta["pair"] = stamp
    return _with_meta(payload, meta)


def save_state_and_mixer(result, mixer, state_path, mixer_path, run=None) -> str:
    """The state and the mixer's history, written as one pair; returns its stamp.

    Both are written to scratch files first and only then moved into place,
    each carrying the same random ``pair`` stamp in its metadata. A kill
    between the two moves leaves a new state beside the previous history, and
    ``run_scf`` tells the two apart by the stamp (:func:`load_mixer`'s
    ``pair``) and drops the history with a warning rather than pairing them.
    """
    import uuid

    stamp = uuid.uuid4().hex
    state = _stamped(_state_payload(result, run=run), stamp)
    history = _stamped(_mixer_payload(mixer), stamp)
    state_scratch = _write_npz(state_path, state)
    mixer_scratch = _write_npz(mixer_path, history)
    state_scratch.replace(Path(state_path))
    mixer_scratch.replace(Path(mixer_path))
    return stamp


def _state_payload(result, run=None) -> dict:
    """The arrays and the metadata :func:`save_state` writes, as one dict."""
    refused = _refusal(result)
    if refused is not None:
        raise NotImplementedError(refused)

    payload, meta = {}, {"format": FORMAT_VERSION}
    for name in _ARRAYS:
        value = getattr(result, name, None)
        if isinstance(value, PoolStore):
            # Each pool writes its own rows (:func:`save_pool_rows`), before
            # this file; what this file records is which set of rows files
            # belongs to it, by the iteration they were written at.
            meta["pooled_wavefunctions"] = {
                "iterations": int(getattr(result, "iterations", 0) or 0),
                "nk": int(value.nk),
                # The tag every pool put in its rows files (``save_pool_rows``).
                "run": run_tag(run)}
            continue
        if value is not None:
            payload[name] = np.asarray(value)
    for name in _SCALARS:
        meta[name] = getattr(result, name, None)
    driven_arrays, driven_meta = _driven_payload(result)
    payload.update(driven_arrays)
    if driven_meta is not None:
        meta["driven_field"] = driven_meta
    becsum = result.becsum or ()
    meta["nbecsum"] = len(becsum)
    for index, block in enumerate(becsum):
        payload[f"becsum_{index}"] = np.asarray(block)
    meta["fingerprint"] = state_fingerprint(result)
    # The wavevector of a spiral, beside the fingerprint and not in it, so that a
    # file of another wavevector still loads and an older file without the key
    # behaves as before. A resume at another ``q`` is a seed, not a resume
    # (:func:`checkpoint_spiral_q`).
    source = getattr(result, "system", None)
    spiral_q = getattr(source, "spiral_q", None) if source is not None else None
    if spiral_q is not None:
        meta["spiral_q"] = [float(x) for x in spiral_q]
    if run is not None:
        meta["run_fingerprint"] = dict(run)
    # What a workflow wants to know about how this state was started
    # (``walk_point_options``): the seed of a warm walk and whether it had
    # converged. JSON, never read by a resume of ``run_scf`` itself.
    note = getattr(result, "checkpoint_note", None)
    if note is not None:
        meta["note"] = dict(note)
    return _with_meta(payload, meta)


def checkpoint_spiral_q(path):
    """The spiral wavevector a checkpoint was written at, or ``None``.

    ``None`` for a run that is not a spiral and for a file written before the key
    existed. ``run_scf`` reads it before resuming: a checkpoint of another ``q`` is
    a state of another run, so it is carried by the transport
    (:mod:`defuqumat.scf.spiral_transport`) and its loop state and mixer history are
    not taken. Measured before the key existed (``PLAN.md`` P216): a scan with one
    ``checkpoint_dir`` copied the state between two wavevectors and continued the
    loop counter, 10 then 19 iterations.
    """
    with np.load(Path(path), allow_pickle=False) as handle:
        meta = json.loads(bytes(handle["__meta__"]).decode("utf-8"))
    value = meta.get("spiral_q")
    return None if value is None else tuple(float(x) for x in value)


def written_at_another_q(path, system):
    """The wavevector a checkpoint was written at when it is not ``system``'s, else ``None``.

    ``None`` for a file without the key (older, or not a spiral), for a system that
    is not a spiral, and for the same wavevector within
    :data:`~defuqumat.scf.spiral_transport.SAME_Q` -- the resume.
    """
    from defuqumat.scf.spiral_transport import SAME_Q

    recorded = checkpoint_spiral_q(path)
    own = getattr(system, "spiral_q", None)
    if recorded is None or own is None:
        return None
    gap = np.max(np.abs(np.asarray(recorded) - np.asarray(own, dtype=float)))
    return recorded if float(gap) >= SAME_Q else None


def load_state(path, system=None, calculation=None, strict: bool = True, rows=None):
    """Read back what :func:`save_state` wrote.

    Args:
        path: the ``.npz``.
        system: the :class:`System` the state belongs to. Supplied rather than
            stored -- see the module docstring -- and checked against the
            fingerprint.
        calculation: optional; when given, the basis is checked too, which
            catches a cutoff change that the fingerprint alone would not.
        strict: whether a fingerprint mismatch raises. ``False`` warns instead,
            which is for inspecting a file rather than for running from one.
        rows: the global k rows a k-point pool holds, which makes the
            wavefunctions come back as that pool's
            :class:`~defuqumat.parallel.PoolStore`; ``None`` returns the whole
            set. Either works on a file written by pools or by one process,
            so a restart may change the pool count.

    **What comes back is a state, not a report.** ``stress``, ``solver`` and
    ``history`` describe the run that produced the file and are not stored, so
    they are at their defaults here. Everything a continuation consumes --
    the density, ``becsum``, ``ns``, ``tau`` and the wavefunctions -- is.

    ``hubbard_setup`` is the one field rebuilt rather than read: it is
    ``Calculation.hubbard``, so it comes back when a ``calculation`` is given
    and is ``None`` otherwise. A DFT+U state loaded without one carries ``ns``
    and nothing that says which atom each slot belongs to, which is what
    ``SCFResult.hubbard_occupations`` needs; the *resume* does not care, since
    ``run_scf`` rebuilds the manifold from the ``HUBBARD`` card either way.
    """
    from defuqumat.scf.driver import SCFResult

    path = Path(path)
    try:
        return _load_state(path, system, calculation, strict, rows, SCFResult)
    except UnreadableCheckpoint:
        raise
    except _damaged()[:4] as failure:
        # Not ``ValueError``: the checks below raise it by name for a state
        # of another system, and those are not a damaged file.
        raise UnreadableCheckpoint(
            f"the checkpoint {path} cannot be read ({type(failure).__name__}: "
            f"{failure}); it is truncated or not a state file") from failure


def _load_state(path, system, calculation, strict, rows, SCFResult):
    """:func:`load_state` without the translation of a damaged file."""
    with np.load(path, allow_pickle=False) as handle:
        meta = json.loads(bytes(handle["__meta__"]).decode("utf-8"))
        if meta.get("format") != FORMAT_VERSION:
            raise UnreadableCheckpoint(
                f"{path} is checkpoint format {meta.get('format')}, and this is "
                f"version {FORMAT_VERSION}"
            )
        fields = {name: meta[name] for name in _SCALARS if name in meta}
        for name in ("magnetization_vector", "cut_gap"):
            if fields.get(name) is not None:
                fields[name] = tuple(fields[name])
        host = ("eigenvalues", "occupations", "wavefunctions")
        arrays = {
            name: (np.asarray(handle[name]) if name in host
                   else jnp.asarray(handle[name]))
            for name in _ARRAYS if name in handle
        }
        # ``eigenvalues`` and ``occupations`` are numpy on the result, not JAX:
        # they are indexed and sliced host-side throughout. **So are the
        # wavefunctions**, which are the largest array a run holds: a streamed
        # result's are a host array already, and a resume that streams slices
        # them a chunk at a time (``stream_start``), so putting the whole set on
        # the device here was a transient of the whole store at iteration 1 --
        # 12.10 GB on the NiBr2 slab (``notes/GPU-MEMORY-NEXT.md`` item 8). Whatever
        # reads them whole brings them across itself. (Chosen when each array
        # is read, not converted afterwards: a device copy made first and
        # replaced is the same transient, and was, on the first try.)
        becsum = tuple(
            jnp.asarray(handle[f"becsum_{index}"])
            for index in range(int(meta.get("nbecsum", 0)))
        )
        saved_field = {name: np.asarray(handle[name]) for name in handle.files
                       if name.startswith("field_")}
    pooled = meta.get("pooled_wavefunctions")
    # A state may be written without its states (a pooled relaxation's rank 0
    # does, since its resume reads the density and ``becsum`` alone); it comes
    # back with ``None`` there, which a continuation reads as "start the states
    # from the atomic orbitals".
    arrays.setdefault("wavefunctions", None)
    if pooled is not None:
        arrays["wavefunctions"] = _gather_pool_rows(
            path, int(pooled["iterations"]), int(pooled["nk"]), rows,
            run=pooled.get("run"))
    elif rows is not None and "wavefunctions" in arrays:
        whole = arrays["wavefunctions"]
        arrays["wavefunctions"] = PoolStore(
            np.ascontiguousarray(whole[:, np.asarray(rows)]), rows, whole.shape[1])

    result = SCFResult(
        **fields, **arrays, becsum=becsum, system=system,
        # Rebuilt from the caller, like ``system``. ``build_hubbard_setup``
        # resolves the ``HUBBARD`` card against the structure *and* the
        # datasets, so a bare system cannot do it and the field stays ``None``
        # -- which is what ``_InProgressState`` has always written, and what
        # every mid-SCF DFT+U resume has always reloaded.
        hubbard_setup=None if calculation is None else calculation.hubbard,
        # The input's field, with a feedback controller's leaves poured back
        # (:data:`_DRIVEN`); refused rather than guessed where the file and the
        # calculation do not describe the same controller.
        magnetic_field=_restore_driven_field(
            meta.get("driven_field"), saved_field, calculation, path, strict),
    )
    if system is not None:
        _check_fingerprint(meta["fingerprint"], state_fingerprint(result),
                           path, strict)
    if calculation is not None:
        grid = tuple(calculation.basis.dense.grid)
        shape = tuple(np.shape(result.density))[1:]
        if shape != grid:
            raise ValueError(
                f"{path} holds a density on a {shape} grid and this calculation "
                f"uses {grid}: the cell or a cutoff has changed"
            )
    return result


def _rows_file(path, iterations: int, rows) -> Path:
    """``<stem>.it<N>.rows<first>-<last>.npz`` beside the state file ``path``."""
    path = Path(path)
    stem = path.name[: -len(".npz")] if path.name.endswith(".npz") else path.name
    return path.with_name(f"{stem}.it{iterations:06d}.rows{int(rows[0]):06d}-"
                          f"{int(rows[-1]):06d}.npz")


def _rows_files(path, iterations: int | None = None) -> list[Path]:
    path = Path(path)
    stem = path.name[: -len(".npz")] if path.name.endswith(".npz") else path.name
    stamp = "*" if iterations is None else f"{iterations:06d}"
    return sorted(path.parent.glob(f"{stem}.it{stamp}.rows*.npz"))


def run_tag(run) -> str | None:
    """One digest of a whole run fingerprint, ``None`` for none."""
    return None if run is None else _digest(dict(run))


def save_pool_rows(store: PoolStore, path, iterations: int, run=None) -> Path:
    """One k-point pool's rows of the store, stamped with the iteration they belong to.

    Written **before** the state file of the same iteration and never over a
    file of another iteration, since the stamp is in the name: a job killed
    between the two writes leaves the previous iteration's state file and its
    rows files whole, and the new rows files as orphans that
    :func:`remove_stale_pool_rows` clears once a state file names them. The
    file holds the rows' global indices, so a load with any pool count finds
    the rows it needs by reading them.

    ``run`` is :func:`run_tag` of the run that wrote them. The name says only
    the iteration, so the rows files another run left at the same iteration
    would otherwise be taken; the state file records the same tag, and
    :func:`_gather_pool_rows` takes only rows that carry it.
    """
    target = _rows_file(path, iterations, store.rows)
    target.parent.mkdir(parents=True, exist_ok=True)
    scratch = _scratch(target)
    tag = {} if run is None else {"run": np.frombuffer(run.encode("utf-8"), dtype=np.uint8)}
    np.savez(scratch, rows=np.asarray(store.rows), nk=np.asarray(store.nk),
             iterations=np.asarray(iterations), array=store.array, **tag)
    scratch.replace(target)
    return target


def remove_stale_pool_rows(path, iterations: int) -> None:
    """Delete the rows files beside ``path`` that belong to any other iteration."""
    for stale in _rows_files(path):
        if f".it{iterations:06d}." not in stale.name:
            stale.unlink(missing_ok=True)


def _gather_pool_rows(path, iterations: int, nk: int, rows, run=None):
    """The rows a process needs, read from the rows files of ``iterations``.

    ``rows = None`` assembles the whole set. A row no file holds is refused
    rather than filled: a store with a hole would start that k-point from
    whatever the array held, which converges to something plausible. ``run``
    is the state file's :func:`run_tag`; a rows file with another tag is
    another run's and is not read, so its rows count as missing. A state
    file without a tag (older) takes any rows of its iteration, as before.
    """
    wanted = np.arange(nk) if rows is None else np.asarray(rows)
    found: dict[int, tuple[Path, int]] = {}
    for file in _rows_files(path, iterations):
        with np.load(file, allow_pickle=False) as handle:
            if int(handle["iterations"]) != iterations or int(handle["nk"]) != nk:
                continue
            if run is not None:
                tag = (bytes(handle["run"]).decode("utf-8")
                       if "run" in handle.files else None)
                if tag != run:
                    continue
            for position, row in enumerate(np.asarray(handle["rows"])):
                found.setdefault(int(row), (file, position))
    missing = [int(row) for row in wanted if int(row) not in found]
    if missing:
        raise ValueError(
            f"{path} was written by k-point pools at iteration {iterations} and no "
            f"rows file of that iteration holds k rows {missing}; the rows files "
            f"are {[f.name for f in _rows_files(path)]}")
    store = None
    by_file: dict[Path, list[tuple[int, int]]] = {}
    for index, row in enumerate(wanted):
        file, position = found[int(row)]
        by_file.setdefault(file, []).append((index, position))
    for file, pairs in by_file.items():
        with np.load(file, allow_pickle=False) as handle:
            array = handle["array"]
            if store is None:
                store = np.empty((array.shape[0], len(wanted)) + array.shape[2:],
                                 array.dtype)
            for index, position in pairs:
                store[:, index] = array[:, position]
    return store if rows is None else PoolStore(store, wanted, nk)


def _check_fingerprint(stored, rebuilt, path, strict) -> None:
    """The stored state and the supplied system must be the same calculation."""
    differences = [
        key for key in ("density_shape", "wavefunction_shape", "nspin",
                        "nspin_mag", "nbecsum", "types")
        # ``types`` is ``None`` in the rebuilt copy when no system was given,
        # and in the stored one when the result that was saved had none.
        if stored.get(key) is not None and rebuilt.get(key) is not None
        and stored[key] != rebuilt[key]
    ]
    if not differences:
        return
    message = (
        f"{path} does not describe this system: {', '.join(differences)} "
        f"differ. Stored {_describe(stored)}; this run {_describe(rebuilt)}"
    )
    if strict:
        raise ValueError(message)
    warnings.warn(message, stacklevel=3)


def _covered_fields() -> set:
    """Every field name the lists above claim to handle."""
    return (set(_ARRAYS) | set(_SCALARS) | set(_TUPLES) | set(_REFUSED)
            | set(_DRIVEN) | set(_FROM_CALLER) | set(_DROPPED))


def unhandled_fields() -> set:
    """Fields of ``SCFResult`` no list mentions -- empty, and tested to be.

    A checkpoint that silently omits a field reloads as a different state, so
    the coverage is asserted rather than maintained by hand.
    """
    from defuqumat.scf.driver import SCFResult

    return {f.name for f in dataclasses.fields(SCFResult)} - _covered_fields()


# --- the optimizer's own state ---------------------------------------------
#
# A relaxation that resumes from positions alone throws away the inverse Hessian
# and the trust radius, so it takes its first step as if it were step one -- and
# BFGS earns its convergence rate entirely from that history. Restarting a
# half-finished relaxation without it is close to restarting it.

#: Rebuilt by constructing a fresh :class:`~defuqumat.relax.bfgs.BFGS` with the
#: same cell and settings, so they are not stored. ``at``, the metric and the
#: volume are functions of the cell; ``settings`` and the thresholds come from
#: the caller; ``h`` and the metric blocks are derived in ``_setup``.
_OPTIMIZER_DERIVED = frozenset({
    "at", "h", "metric", "inverse_metric", "metric_blocks",
    "inverse_metric_blocks", "omega", "settings", "energy_thr", "grad_thr",
    "cell_thr", "variable_cell", "pressure", "cell_mask",
})


def save_optimizer(optimizer, path) -> Path:
    """Write a :class:`~defuqumat.relax.bfgs.BFGS`'s evolving state.

    Everything in its ``__dict__`` that is not derivable from the cell and the
    settings -- the inverse Hessian above all, but also the trust radius and the
    previous step, which together decide the next one. What is *not* stored is
    listed in :data:`_OPTIMIZER_DERIVED` and is reconstructed by building the
    optimizer normally before the state is poured back in.
    """
    path = Path(path)
    payload, meta = {}, {"format": FORMAT_VERSION}
    for name, value in vars(optimizer).items():
        if name in _OPTIMIZER_DERIVED:
            continue
        if isinstance(value, np.ndarray):
            payload[f"array_{name}"] = value
        elif value is None or isinstance(value, (bool, int, float, str)):
            # ``np.inf`` survives JSON as ``Infinity``, which ``json`` reads
            # back; the errors start at infinity and a resume before the first
            # step has to see that rather than a zero.
            meta[name] = value
        else:
            raise NotImplementedError(
                f"the optimizer holds {name!r} of type {type(value).__name__}, "
                "which this checkpoint cannot represent. Add it to "
                "_OPTIMIZER_DERIVED if it is rebuilt from the cell and the "
                "settings, or extend this function"
            )
    payload["__meta__"] = np.frombuffer(
        json.dumps(meta).encode("utf-8"), dtype=np.uint8
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    written = _scratch(path)
    np.savez(written, **payload)
    written.replace(path)
    return path


def load_optimizer(optimizer, path):
    """Pour a saved state back into a freshly constructed optimizer.

    ``optimizer`` is built by the caller with the cell and settings the run
    uses, which is what supplies everything :data:`_OPTIMIZER_DERIVED` names;
    this then restores the history on top of it. Returns the same object.
    """
    path = Path(path)
    with np.load(path, allow_pickle=False) as handle:
        meta = json.loads(bytes(handle["__meta__"]).decode("utf-8"))
        if meta.get("format") != FORMAT_VERSION:
            raise ValueError(
                f"{path} is checkpoint format {meta.get('format')}, and this is "
                f"version {FORMAT_VERSION}"
            )
        for key in handle.files:
            if key.startswith("array_"):
                setattr(optimizer, key[len("array_"):], np.asarray(handle[key]))
    for name, value in meta.items():
        if name != "format":
            setattr(optimizer, name, value)
    return optimizer


#: Rebuilt by ``get_mixer`` from ``mixing_mode``/``mixing_beta``, or installed by
#: the driver because building it needs the G-vectors the mixer does not have.
#: Everything else on a mixer is evolving state and is written.
_MIXER_DERIVED = frozenset({
    # ``beta_max`` is here for the same reason ``beta`` is: it is a setting
    # ``get_mixer`` rebuilds from the input, and storing it would mean a resume
    # silently ignored a caller who changed it. What the adaptive mixer *does*
    # carry across a resume is its evolved per-component state (``_betas``,
    # ``_previous``), which is stored like any other array.
    "beta", "beta_max", "history", "condition_limit", "precondition", "metric",
    # Installed by the driver from the G-vectors and the density's shape, as the
    # preconditioner is. What the stored vectors' layout *was* is evolving state
    # and is written: ``_history_space``, a string, which a resume compares with
    # the layout it installs and drops the history on a mismatch.
    "layout", "shape",
    # ``mixing_beta_mag``'s value, set by ``run_scf`` from its own argument as
    # ``beta`` is from ``mixing_beta``; restoring it from the file would keep a
    # step a resumed run's caller had dropped.
    "beta_mag",
})


def save_mixer(mixer, path) -> Path:
    """Write a :class:`~defuqumat.scf.mixing.Mixer`'s evolving history.

    **This is the half of a restart that is easy to leave out and expensive to
    get wrong.** A resume that restores only the density hands Anderson an empty
    history, so the first iterations back are plain mixing and the run pays back
    the iterations the checkpoint saved -- the same trap P67 solved on the BFGS
    side, where the assertion is "2 + 4 steps, not 2 + 6".

    ``_densities`` and ``_residuals`` are lists of equal-length one-dimensional
    arrays, so they stack; a :class:`~defuqumat.scf.mixing.LinearMixer` has no
    state at all and writes a file with nothing in it but the format, which is
    correct rather than a special case. What is *not* written is
    :data:`_MIXER_DERIVED` -- the settings, which ``get_mixer`` rebuilds, and
    the preconditioner, which the driver installs because it needs the
    G-vectors.
    """
    path = Path(path)
    _write_npz(path, _mixer_payload(mixer)).replace(path)
    return path


def _mixer_payload(mixer) -> dict:
    """The arrays and the metadata :func:`save_mixer` writes, as one dict."""
    payload, meta = {}, {"format": FORMAT_VERSION}
    for name, value in vars(mixer).items():
        if name in _MIXER_DERIVED:
            continue
        if isinstance(value, np.ndarray):
            payload[f"array_{name}"] = value
        elif isinstance(value, list):
            # The history. Stacked with its length in the metadata, because an
            # empty list and a list of empty arrays are different states and
            # ``np.stack`` cannot tell them apart on the way back.
            meta[f"len_{name}"] = len(value)
            for index, entry in enumerate(value):
                payload[f"list_{name}_{index}"] = np.asarray(entry)
        elif value is None or isinstance(value, (bool, int, float, str)):
            meta[name] = value
        else:
            raise NotImplementedError(
                f"the mixer holds {name!r} of type {type(value).__name__}, "
                "which this checkpoint cannot represent. Add it to "
                "_MIXER_DERIVED if ``get_mixer`` rebuilds it, or extend this "
                "function -- dropping it would restart the history silently"
            )
    return _with_meta(payload, meta)


def load_mixer(mixer, path, pair=None):
    """Pour a saved history back into a freshly built mixer. Returns it.

    ``pair`` is the stamp of the state the history is meant to go with
    (:func:`save_state_and_mixer`), or ``None`` to take any history. A history
    of another pair is refused before anything is poured, with a
    ``ValueError``: it is the history of an earlier state, left by a kill
    between the two moves of one write.
    """
    path = Path(path)
    with np.load(path, allow_pickle=False) as handle:
        meta = json.loads(bytes(handle["__meta__"]).decode("utf-8"))
        if meta.get("format") != FORMAT_VERSION:
            raise ValueError(
                f"{path} is checkpoint format {meta.get('format')}, and this is "
                f"version {FORMAT_VERSION}"
            )
        if pair is not None and meta.get("pair") != pair:
            raise ValueError(
                f"{path} is not the history of the state beside it: its pair "
                f"stamp is {meta.get('pair')!r} and the state's is {pair!r}, so "
                "the write that made the state was cut before it moved the "
                "history into place")
        for key in handle.files:
            if key.startswith("array_"):
                setattr(mixer, key[len("array_"):], np.asarray(handle[key]))
        for key, count in meta.items():
            if not key.startswith("len_"):
                continue
            name = key[len("len_"):]
            setattr(mixer, name, [
                np.asarray(handle[f"list_{name}_{index}"])
                for index in range(int(count))
            ])
    for name, value in meta.items():
        if name not in ("format", "pair") and not name.startswith("len_"):
            setattr(mixer, name, value)
    return mixer


def unhandled_mixer_fields(mixer) -> set:
    """Attributes neither stored nor declared derived -- empty, and tested."""
    stored = set()
    for name, value in vars(mixer).items():
        if name in _MIXER_DERIVED:
            continue
        if isinstance(value, (np.ndarray, list)) or value is None or isinstance(
            value, (bool, int, float, str)
        ):
            stored.add(name)
    return set(vars(mixer)) - stored - set(_MIXER_DERIVED)


def unhandled_optimizer_fields(optimizer) -> set:
    """Attributes neither stored nor declared derived -- empty, and tested."""
    stored = set()
    for name, value in vars(optimizer).items():
        if name in _OPTIMIZER_DERIVED:
            continue
        if isinstance(value, np.ndarray) or value is None or isinstance(
            value, (bool, int, float, str)
        ):
            stored.add(name)
    return set(vars(optimizer)) - stored - set(_OPTIMIZER_DERIVED)


# ------------------------------------------------- the robust mode's supervisor

#: Rebuilt by ``run_scf`` from the cell and the input before the loop starts
#: (the electron count, whether the run is smeared, whether the LDOS
#: preconditioner is already the inner mixer's, whether the smearing is
#: variational), so a resume reads them from the run and not from the file.
_SUPERVISOR_DERIVED = frozenset({"nelec", "smeared", "ldos", "variational"})


def _encode(value, payload: dict):
    """A JSON-able image of ``value``, its arrays moved into ``payload``.

    The supervisor's states are ``(rho, becsum, ns, tau)`` tuples with ``None``
    for what a run does not have, and its ``_last`` record is a dict of
    scalars, so this walks tuples, lists and string-keyed dicts. Whether an
    array was a JAX array is kept, so the resumed run combines the same kinds
    of array the uninterrupted one did.
    """
    import jax

    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (np.ndarray, jax.Array)):
        key = f"array_{len(payload)}"
        payload[key] = np.asarray(value)
        return {"__array__": key, "jax": isinstance(value, jax.Array)}
    if isinstance(value, tuple):
        return {"__tuple__": [_encode(entry, payload) for entry in value]}
    if isinstance(value, list):
        return [_encode(entry, payload) for entry in value]
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {"__dict__": {key: _encode(entry, payload)
                             for key, entry in value.items()}}
    raise NotImplementedError(
        f"the robust mode's state holds a {type(value).__name__}, which this "
        "checkpoint cannot represent; extend checkpoint._encode rather than drop it")


def _decode(value, handle):
    if isinstance(value, list):
        return [_decode(entry, handle) for entry in value]
    if isinstance(value, dict):
        if "__array__" in value:
            array = np.array(handle[value["__array__"]])
            return jnp.asarray(array) if value["jax"] else array
        if "__tuple__" in value:
            return tuple(_decode(entry, handle) for entry in value["__tuple__"])
        return {key: _decode(entry, handle) for key, entry in value["__dict__"].items()}
    return value


def save_supervisor(path, supervisor, damping, hamiltonian_in, mixer,
                    iteration: int, pair=None) -> Path:
    """Write ``mixing_mode = 'robust'``'s loop state beside the mixer's history.

    What a resume needs and neither the state file nor the mixer file holds:
    every evolving field of the :class:`~defuqumat.scf.robust.Supervisor` (the
    kept input and the inner mixer's proposal from it, of which the next trial
    is a fraction; the windows the acceptance test and the stall are judged
    over; the rung; the step scale); the
    :class:`~defuqumat.scf.robust.HamiltonianDamping` of the bottom rung with
    its kept Hamiltonian and residual; ``hamiltonian_in``, the Hamiltonian the
    next iteration diagonalises on that rung, which is not a function of the
    saved density; and the mixer's ``beta`` and ``condition_limit``, which
    ``save_mixer`` treats as settings and the supervisor changes (an LDOS rung
    bakes the ``beta`` of its moment into the preconditioner). Every field of
    both dataclasses is written except :data:`_SUPERVISOR_DERIVED`, so a field
    added to either is carried, or raises here, and is never dropped.

    ``pair`` is the stamp of the state and mixer written just before
    (:func:`save_state_and_mixer`). The supervisor is written after their two
    moves, so a kill in between leaves the previous supervisor beside a new
    pair, which the iteration alone does not always tell apart; the driver
    compares the stamp too.
    """
    path = Path(path)
    payload = {}
    meta = {
        "format": FORMAT_VERSION,
        "iteration": int(iteration),
        "pair": pair,
        "supervisor": {f.name: _encode(getattr(supervisor, f.name), payload)
                       for f in dataclasses.fields(supervisor)
                       if f.name not in _SUPERVISOR_DERIVED},
        "damping": (None if damping is None else
                    {f.name: _encode(getattr(damping, f.name), payload)
                     for f in dataclasses.fields(damping)}),
        "hamiltonian_in": _encode(hamiltonian_in, payload),
        "mixer_beta": _encode(getattr(mixer, "beta", None), payload),
        "condition_limit": _encode(getattr(mixer, "condition_limit", None), payload),
    }
    payload["__meta__"] = np.frombuffer(json.dumps(meta).encode("utf-8"),
                                        dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    written = _scratch(path)
    np.savez(written, **payload)
    written.replace(path)
    return path


def load_supervisor(path) -> dict:
    """Read what :func:`save_supervisor` wrote.

    Returns a dict: ``supervisor`` (field name to value, to be set on a
    supervisor built the normal way), ``damping`` (a rebuilt
    :class:`~defuqumat.scf.robust.HamiltonianDamping`, or ``None``),
    ``hamiltonian_in``, ``mixer_beta``, ``condition_limit`` and ``iteration``.
    """
    from defuqumat.scf.robust import HamiltonianDamping

    path = Path(path)
    with np.load(path, allow_pickle=False) as handle:
        meta = json.loads(bytes(handle["__meta__"]).decode("utf-8"))
        if meta.get("format") != FORMAT_VERSION:
            raise ValueError(
                f"{path} is checkpoint format {meta.get('format')}, and this is "
                f"version {FORMAT_VERSION}")
        fields = {name: _decode(value, handle)
                  for name, value in meta["supervisor"].items()}
        damping = None
        if meta["damping"] is not None:
            damping = HamiltonianDamping()
            for name, value in meta["damping"].items():
                setattr(damping, name, _decode(value, handle))
        return {"supervisor": fields, "damping": damping,
                "hamiltonian_in": _decode(meta["hamiltonian_in"], handle),
                "mixer_beta": meta["mixer_beta"],
                "condition_limit": meta["condition_limit"],
                "iteration": int(meta["iteration"]),
                "pair": meta.get("pair")}
