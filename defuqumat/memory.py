"""How many bytes this process may use, and a check of each step against it.

Phase 2 of ``plans/memory-management.md``, built as a **warning**. The user has
not yet decided whether a step over the budget is refused, on a CPU or on a
card ("Decisions that are yours" in the plan), so the default of both is
``'warn'`` and the refusal is one line: :data:`CPU_MEMORY_CHECK` or
:data:`CARD_MEMORY_CHECK` set to ``'refuse'``. Nothing here moves a dial, a chunk
size or a recorded choice on any platform; the check reads the dials a step
was already given and compares.

**The limit** (:func:`memory_limit`) is the first finite of, in order:

1. ``DEFUQUMAT_MEMORY_LIMIT``, in bytes, with ``K``, ``M``, ``G`` or ``T``
   accepted as powers of 1024 (``32G``). It is **this process's** limit and is
   not divided among pools.
2. The cgroup's limit. cgroup v2: the path in ``/proc/self/cgroup`` is walked
   **up** from the process's own leaf to the first finite ``memory.max``. On
   Triton the leaf reads ``max`` and the cap of ``--mem`` sits on an ancestor
   (job 21982661, batch-csl, ``--mem=32G``, 2026-12-01), so reading the leaf
   alone finds no limit. cgroup v1: ``memory.limit_in_bytes`` walked the same
   way, its "no limit" sentinel (2^63 rounded down to a page) ignored.
3. Slurm: ``SLURM_MEM_PER_NODE`` (MB), or ``SLURM_MEM_PER_CPU`` (MB) times
   ``SLURM_CPUS_ON_NODE``; without the latter, times ``SLURM_CPUS_PER_TASK``,
   which is then this process's figure and not the node's.
4. ``MemAvailable`` of ``/proc/meminfo`` plus this process's resident set,
   which is what the machine could still give it.

**Per node, then divided among pools.** The cgroup, ``SLURM_MEM_PER_NODE``,
``SLURM_MEM_PER_CPU x SLURM_CPUS_ON_NODE`` and ``MemAvailable`` describe a node.
With ``DEFUQUMAT_POOLS`` above one, several processes of one calculation sit in
that one node (one Slurm cgroup), so each process's share is the node's figure
divided by the processes on the node (:func:`processes_on_node`). A budget that
gave each pool the whole node would let every pool pass a check that the node
as a whole fails (``plans/memory-management-review.md`` finding 8).

**What is compared** is one step's estimate against the limit minus the
resident set read at that step (:func:`available_bytes`), and never the limit
alone: most of what a CPU process holds -- the Python and JAX runtime, the
loaded executables, the cached SCF state beside a band step -- is in no
estimate (review finding 3). The estimate is :func:`~defuqumat.sizing.estimate_size`
at the dials the step runs at, which on a CPU are the preset's own
(``k_batch = 1``, ``band_batch = 1``, the store the step will use): the choosers
of :mod:`defuqumat.sizing` are not called, because given room they return the
whole block and would replace QE's loop (:func:`step_estimate`).

**On a card** the check is the choosers' own verdict. Where
:func:`~defuqumat.scf.driver.resolve_band_batch_for` and
:func:`~defuqumat.scf.driver.resolve_k_batch_for` asked the card and the answer
was "does not fit" (``fits=False``), the :class:`~defuqumat.scf.driver.Calculation`
keeps the record (``card_fits``) and the step check warns or refuses from it,
with what they chose unchanged.

**The headroom is 1.0 and is not measured yet.** :data:`CPU_HEADROOM` multiplies
the estimate; the plan sets it from the slope of the measured peak against the
estimate on Triton (``notes/memory-budget/slope.py``), on cells where the
estimate dominates. Until then a step is over when its estimate alone passes
what is left, and the estimate is a floor (:mod:`defuqumat.sizing`).

**Under pools the decision is collective**: every pool computes it, rank 0's is
broadcast with :meth:`~defuqumat.parallel.Pools.broadcast_flag`, only rank 0
warns, and under ``'refuse'`` every pool raises, so no pool waits in a
collective for one that has stopped.

**Which ``get_*`` have a size line** (Phase 4 of the plan) is
:data:`SIZED_GET`, and every other public ``get_*`` of the facade is on
:data:`UNSIZED_GET` with its reason; ``tests/unit/test_memory_registry.py`` fails
when a method is in neither, and when the unsized count moves off its constant. The reading
behind both is ``notes/memory-inventory.md``.

No state is kept here: every call reads the files and the environment again,
which is a handful of small reads.
"""

from __future__ import annotations

import importlib
import os
import re
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from types import MappingProxyType

__all__ = [
    "MEMORY_CHECKS", "CPU_MEMORY_CHECK", "CARD_MEMORY_CHECK", "CPU_HEADROOM",
    "MemoryBudgetWarning", "MemoryBudgetExceeded", "MemoryLimit", "StepBudget",
    "parse_bytes", "memory_limit", "resident_bytes", "available_bytes",
    "processes_on_node", "resolve_memory_check", "step_estimate", "check_step",
    "StepSize", "SIZED_GET", "UNSIZED_GET", "entry_point", "facade_registry_problems",
    "kpm_conductivity_estimate",
]

#: The values of ``memory_check`` and ``DEFUQUMAT_MEMORY_CHECK``.
MEMORY_CHECKS = ("warn", "off", "refuse")

#: **The policy on a CPU, and the one line that turns the warning into a
#: refusal.** ``'warn'`` until the user decides (``plans/memory-management.md``,
#: "Decisions that are yours"); the keyword and the environment beat it.
CPU_MEMORY_CHECK = "warn"

#: The same on a card, a separate decision of the user's: the estimate there
#: reads up to 1.6x low (review finding 10), so a refusal would stop runs that
#: fit as well as runs that die.
CARD_MEMORY_CHECK = "warn"

#: The factor the CPU estimate is multiplied by before it is compared with what
#: is left. **1.0, unmeasured**: the plan fits ``RSS = baseline + slope x
#: estimate`` on Triton and sets this from the slope.
CPU_HEADROOM = 1.0

#: cgroup v1 writes "no limit" as ``2^63`` rounded down to a page; any value
#: this large is no limit.
_UNLIMITED = 2**62

_SUFFIXES = {"": 1, "K": 2**10, "M": 2**20, "G": 2**30, "T": 2**40}


class MemoryBudgetWarning(UserWarning):
    """A step's estimated working set passes what this process has left."""


class MemoryBudgetExceeded(MemoryError):
    """The same, under ``memory_check = 'refuse'``: raised before the step starts."""


@dataclass(frozen=True)
class MemoryLimit:
    """How many bytes this process may use, and where the number came from."""

    #: This process's share, bytes.
    bytes: int
    #: Where it was read: ``DEFUQUMAT_MEMORY_LIMIT``, ``cgroup v2 memory.max
    #: <path>``, ``SLURM_MEM_PER_NODE``, ``MemAvailable + resident``, ...
    source: str
    #: The figure as read, before the division among pools.
    read: int = 0
    #: How many processes of this node the figure was divided among.
    processes: int = 1

    def describe(self) -> str:
        text = f"{_size(self.bytes)} from {self.source}"
        if self.processes > 1:
            text += (f" ({_size(self.read)} for the node, divided among "
                     f"{self.processes} pools)")
        return text


@dataclass(frozen=True)
class StepBudget:
    """The outcome of one check: the numbers, and whether the step is over."""

    step: str
    over: bool
    mode: str
    #: The step's estimate, bytes (already times :data:`CPU_HEADROOM` on a CPU).
    estimate: int = 0
    #: What the process has left, bytes; ``None`` on a card, where it is the
    #: chooser's own figure inside :attr:`message`.
    available: int | None = None
    limit: MemoryLimit | None = None
    message: str = ""
    #: The largest lines of the estimate, ``name -> bytes``.
    lines: dict = field(default_factory=dict)


def parse_bytes(text) -> int:
    """``"32G"`` -> bytes; ``K``/``M``/``G``/``T`` are powers of 1024, ``B``/``iB`` optional."""
    match = re.fullmatch(r"\s*([0-9]*\.?[0-9]+)\s*([KMGT]?)(?:I?B)?\s*", str(text),
                         flags=re.IGNORECASE)
    if match is None:
        raise ValueError(
            f"cannot read {text!r} as a number of bytes; write e.g. 34359738368, "
            "32768M or 32G")
    amount = float(match.group(1))
    if amount <= 0:
        raise ValueError(f"a memory limit must be positive, got {text!r}")
    return int(amount * _SUFFIXES[match.group(2).upper()])


def _path(root: str, *parts: str) -> str:
    return os.path.join(root, *(part.lstrip("/") for part in parts))


def _read(path: str) -> str | None:
    try:
        with open(path) as handle:
            return handle.read()
    except OSError:
        return None


def _finite(text: str | None) -> int | None:
    if text is None:
        return None
    text = text.strip()
    if not text or text == "max":
        return None
    try:
        value = int(text)
    except ValueError:
        return None
    return value if 0 < value < _UNLIMITED else None


def _walk_up(base: str, leaf: str, name: str) -> tuple[int, str] | None:
    """The first finite ``name`` from ``base/leaf`` up to ``base``, with its path."""
    leaf = "/" + leaf.strip("/")
    while True:
        directory = _path(base, leaf)
        value = _finite(_read(os.path.join(directory, name)))
        if value is not None:
            return value, os.path.join(leaf, name)
        if leaf == "/":
            return None
        leaf = os.path.dirname(leaf) or "/"


def _cgroup_limit(root: str) -> tuple[int, str] | None:
    """The cgroup's memory limit, walking up from this process's own cgroup."""
    table = _read(_path(root, "proc/self/cgroup"))
    if not table:
        return None
    for line in table.splitlines():
        parts = line.strip().split(":", 2)
        if len(parts) != 3:
            continue
        hierarchy, controllers, leaf = parts
        if hierarchy == "0" and controllers == "":
            found = _walk_up(_path(root, "sys/fs/cgroup"), leaf, "memory.max")
            if found is not None:
                return found[0], f"cgroup v2 memory.max at {found[1]}"
        elif "memory" in controllers.split(","):
            found = _walk_up(_path(root, "sys/fs/cgroup/memory"), leaf,
                             "memory.limit_in_bytes")
            if found is not None:
                return found[0], f"cgroup v1 memory.limit_in_bytes at {found[1]}"
    return None


def _slurm_limit(environ) -> tuple[int, str, bool] | None:
    """``(bytes, source, per_node)`` from the Slurm variables, or ``None``."""
    def number(name):
        text = (environ.get(name) or "").strip()
        try:
            return int(text) if text else None
        except ValueError:
            return None

    per_node = number("SLURM_MEM_PER_NODE")
    if per_node:
        return per_node * 2**20, "SLURM_MEM_PER_NODE", True
    per_cpu = number("SLURM_MEM_PER_CPU")
    if per_cpu:
        cpus = number("SLURM_CPUS_ON_NODE")
        if cpus:
            return per_cpu * cpus * 2**20, "SLURM_MEM_PER_CPU x SLURM_CPUS_ON_NODE", True
        cpus = number("SLURM_CPUS_PER_TASK") or 1
        return per_cpu * cpus * 2**20, "SLURM_MEM_PER_CPU x SLURM_CPUS_PER_TASK", False
    return None


def _meminfo_available(root: str) -> int | None:
    text = _read(_path(root, "proc/meminfo"))
    if not text:
        return None
    for line in text.splitlines():
        if line.startswith("MemAvailable:"):
            fields = line.split()
            return int(fields[1]) * 1024
    return None


def resident_bytes(root: str = "/") -> int:
    """This process's resident set, ``VmRSS`` of ``/proc/self/status``, bytes.

    Read from the file rather than through ``psutil``, which the Triton venv
    does not have. 0 where the file cannot be read.
    """
    text = _read(_path(root, "proc/self/status"))
    for line in (text or "").splitlines():
        if line.startswith("VmRSS:"):
            fields = line.split()
            return int(fields[1]) * 1024
    return 0


def _tasks_per_node(text: str, node: int) -> int | None:
    """``SLURM_TASKS_PER_NODE`` (``"2(x3),1"``) read at node ``node``."""
    counts = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "(x" in part:
            value, repeat = part.split("(x")
            counts += [int(value)] * int(repeat.rstrip(")"))
        else:
            counts.append(int(part))
    return counts[node] if 0 <= node < len(counts) else None


def processes_on_node(environ=None) -> int:
    """How many pools of this calculation share this node's memory.

    1 without ``DEFUQUMAT_POOLS`` above one. Otherwise the Slurm task count of
    this node (``SLURM_NTASKS_PER_NODE``, else ``SLURM_TASKS_PER_NODE`` at
    ``SLURM_NODEID``), else the pools spread evenly over ``SLURM_JOB_NUM_NODES``
    (``SLURM_NNODES``), else every pool on this node, which is how pools run
    outside Slurm. Never more than the pool count.
    """
    environ = os.environ if environ is None else environ
    try:
        pools = int((environ.get("DEFUQUMAT_POOLS") or "1").strip())
    except ValueError:
        return 1
    if pools <= 1:
        return 1
    try:
        explicit = (environ.get("SLURM_NTASKS_PER_NODE") or "").strip()
        if explicit:
            return max(1, min(pools, int(explicit)))
        listed = (environ.get("SLURM_TASKS_PER_NODE") or "").strip()
        if listed:
            here = _tasks_per_node(listed, int((environ.get("SLURM_NODEID") or "0").strip()))
            if here:
                return max(1, min(pools, here))
        nodes = (environ.get("SLURM_JOB_NUM_NODES") or environ.get("SLURM_NNODES")
                 or "").strip()
        if nodes:
            return max(1, min(pools, -(-pools // max(1, int(nodes)))))
    except ValueError:
        pass
    return pools


def memory_limit(environ=None, root: str = "/") -> MemoryLimit:
    """The bytes this process may use, and their source; see the module docstring.

    ``environ`` (a mapping, default ``os.environ``) and ``root`` (the directory
    ``/proc`` and ``/sys/fs/cgroup`` are read under, default ``/``) are there
    so a test can point the reader at a fake tree.
    """
    environ = os.environ if environ is None else environ
    explicit = (environ.get("DEFUQUMAT_MEMORY_LIMIT") or "").strip()
    if explicit:
        value = parse_bytes(explicit)
        return MemoryLimit(value, "DEFUQUMAT_MEMORY_LIMIT", value, 1)

    share = processes_on_node(environ)

    def divided(value, source, per_node=True):
        count = share if per_node else 1
        return MemoryLimit(int(value // count), source, int(value), count)

    cgroup = _cgroup_limit(root)
    if cgroup is not None:
        return divided(*cgroup)
    slurm = _slurm_limit(environ)
    if slurm is not None:
        return divided(*slurm)
    free = _meminfo_available(root)
    if free is not None:
        return divided(free + resident_bytes(root), "MemAvailable + resident")
    raise OSError(
        f"no memory limit could be read under {root!r}: set DEFUQUMAT_MEMORY_LIMIT")


def available_bytes(environ=None, root: str = "/") -> tuple[int, MemoryLimit]:
    """``(limit - resident, limit)``: what this process has left right now."""
    limit = memory_limit(environ, root)
    return int(limit.bytes - resident_bytes(root)), limit


def resolve_memory_check(requested=None, platform: str = "cpu", environ=None) -> str:
    """``'warn'``, ``'off'`` or ``'refuse'``: the keyword, the environment, the policy.

    ``None`` (or ``'default'``) is "nothing was said". ``platform`` picks the
    policy constant, :data:`CPU_MEMORY_CHECK` on ``'cpu'`` and
    :data:`CARD_MEMORY_CHECK` otherwise.
    """
    environ = os.environ if environ is None else environ
    if requested is None or requested == "default":
        requested = (environ.get("DEFUQUMAT_MEMORY_CHECK") or "").strip() or None
        where = "DEFUQUMAT_MEMORY_CHECK"
    else:
        where = "memory_check"
    if requested is None:
        return CPU_MEMORY_CHECK if platform == "cpu" else CARD_MEMORY_CHECK
    value = str(requested).strip().lower()
    if value not in MEMORY_CHECKS:
        raise ValueError(f"{where} must be one of {MEMORY_CHECKS}, got {requested!r}")
    return value


#: The :attr:`~defuqumat.sizing.SizeEstimate.arrays` lines a built
#: :class:`~defuqumat.scf.driver.Calculation` already holds, by prefix: the
#: constructor (or ``at_kpoints``) allocated them before any step, so they are
#: in the resident set the check subtracts, and counting them again would put
#: them in twice. Everything else -- the wavefunctions, the density and the
#: fields, the eigensolver's blocks, a rebuilt projector chunk -- is the step's.
#: A line this list does not know is counted as the step's, which errs high.
_BUILT_LINES = (
    "projector core", "projectors vkb", "per-k basis tables", "symmetry maps",
    "Hubbard projectors", "augmentation", "PAW one-centre tables",
)


def step_estimate(calculation, nbnd: int, wfc_store: str, *, keep_states: bool = True,
                  mixer: dict | None = None, rows: int | None = None) -> tuple[int, dict]:
    """``(bytes, lines)`` a step adds to a built ``calculation`` on a CPU.

    :func:`~defuqumat.sizing.estimate_size` at the calculation's own k-set and
    dials (``k_batch``, ``band_batch``, projector storage, ``david``), at
    ``nbnd`` bands and the store ``wfc_store`` the step uses. From it: the
    lines a built calculation does not already hold (:data:`_BUILT_LINES`),
    plus the largest of its moments (the eigensolver's buffer with the solve's
    starting block, or the start), plus on a CPU what the device lines leave
    out because they live in host memory, which on a CPU is the same memory:
    the mixer's history when ``mixer`` is given (``run_scf``'s mixing
    arguments), and a streamed store of ``rows`` k-points (all of them by
    default) when the states are kept. The setup's transient is not counted:
    it was spent when the calculation was built.

    **What this cannot see** is what :mod:`defuqumat.sizing` cannot see: XLA's
    scratch beyond the eigensolver's fit, a compile's transient, the loaded
    executables, an autodiff tape. It is a floor, and the headroom
    (:data:`CPU_HEADROOM`) is where the measured slope will go.
    """
    from defuqumat.sizing import _COMPLEX_BYTES, estimate_size

    mixer = mixer or {}
    estimate = estimate_size(
        calculation.system, calculation.pseudos, nbnd=int(nbnd),
        k_batch=calculation.k_batch, davidson_basis=calculation.david,
        band_batch=calculation.band_batch,
        projectors=getattr(calculation, "projector_storage", "default"),
        wfc_store=wfc_store,
        mixing_mode=mixer.get("mixing_mode"), mixing_ndim=mixer.get("mixing_ndim"),
        mixing_space=mixer.get("mixing_space"),
    )
    lines = {name: int(size) for name, size in estimate.arrays.items()
             if name not in estimate._SUPERSEDED
             and not name.startswith(_BUILT_LINES)}
    moment = max(estimate.eigensolver_buffer + estimate.solve_block,
                 estimate.start_buffer)
    lines["eigensolver buffer and starting block (or the start)"] = int(moment)
    if mixer:
        lines.update({name: int(size) for name, size in estimate.host_arrays.items()})
    if wfc_store == "stream" and keep_states:
        held = estimate.nk if rows is None else int(rows)
        spin = 2 if estimate.nspin == 2 else 1
        zc = _COMPLEX_BYTES.get(estimate.precision, 16)
        lines["wavefunction store in host memory (nspin,nk,nbnd,ndim)"] = int(
            spin * held * estimate.nbnd * estimate.npwx * estimate.npol * zc)
    return int(sum(lines.values())), lines


def kpm_conductivity_estimate(calculation, *, ndir: int, n_moments: int, chunk,
                              variate: bool, batch=None) -> tuple[int, dict]:
    """``(bytes, lines)`` the KPM conductivity's step adds to a built ``calculation``.

    The step of :func:`~defuqumat.kpm.conductivity.run_kpm_conductivity` after
    its setup, on the whole grid the conductivity runs on. With ``c`` the
    k-points whose tables are alive at once (``chunk``, or ``nk`` on the whole
    route), ``c_b`` their basis rows (``2 c`` on a spin spiral), ``k`` the
    k-points in one step of the recursion, ``ndim = npol npwx`` and ``zc`` the
    complex item size. ``k`` is what the route runs at: a walked chunk sums its
    k-points at ``moment_chunk(c, c)``, the whole route at ``moment_chunk(batch,
    nk)`` with ``batch`` the run's k dial
    (:func:`~defuqumat.kpm.conductivity.moment_chunk`), the whole axis when it
    returns ``None``. The terms:

    * the moving projectors and one tangent per direction,
      ``(1 + ndir) c_b npwx nkb zc``, with ``|k+G|^2`` and its tangents,
      ``(1 + ndir) c_b npwx`` reals;
    * a stored projector table of the chunk, ``c_b npwx nkb zc``, when the
      calculation stores its projectors and the route walks (the whole route
      reuses the calculation's own, already resident);
    * the Chebyshev families, ``(ndir + 2) N ndim zc`` per k-point in flight,
      and the moment blocks, ``3 ndir^2 N^2 zc`` per k-point in flight (the
      scan carry, the step's block and the stacked output, as
      :func:`~defuqumat.kpm.conductivity.moment_chunk` counts them);
    * with the control variate, the chunk's atomic orbitals, ``c natw ndim zc``.

    Peak = the sum, at ``c`` = the chunk: it does not grow with ``nk`` on the
    walked route, and grows as ``(1 + ndir) nk npwx nkb zc`` on the whole one.
    What it leaves out, as every estimate here: XLA's scratch inside the build
    of the tables (the radial transforms at ``k + G``), a compile's transient
    and the loaded executables. A floor.
    """
    import numpy as np

    from defuqumat.kpm.conductivity import moment_chunk

    system = calculation.system
    nk = int(system.kpoints.nk)
    c = nk if chunk is None else min(int(chunk), nk)
    rows = 2 * c if getattr(calculation, "spiral", False) else c
    npwx = int(calculation.basis.planewaves.npwx)
    npol = int(system.npol)
    ndim = npol * npwx
    nkb = int(calculation.projectors.nkb)
    zc = int(np.dtype(system.cell.precision.complex).itemsize)
    real = zc // 2
    if chunk is None:
        inner = moment_chunk(batch, nk, ndir, n_moments, zc)
        flight = nk if inner is None else int(inner)
    else:
        inner = moment_chunk(c, c, ndir, n_moments, zc)
        flight = c if inner is None else int(inner)
    lines = {
        "velocity tables: moving projectors and one tangent per direction "
        "(1+ndir, c_b, npwx, nkb)": (1 + ndir) * rows * npwx * nkb * zc,
        "|k+G|^2 and its tangents (1+ndir, c_b, npwx)": (1 + ndir) * rows * npwx * real,
        "Chebyshev families (k, ndir+2, N, ndim)": flight * (ndir + 2) * n_moments * ndim * zc,
        "moment blocks (3, k, ndir, ndir, N, N)": 3 * flight * ndir * ndir * n_moments**2 * zc,
    }
    if chunk is not None and getattr(calculation, "projector_storage", "store") == "store":
        lines["the chunk's stored projectors (c_b, npwx, nkb)"] = rows * npwx * nkb * zc
    if variate:
        from defuqumat.projwfc.projections import calculation_channels

        natw = len(calculation_channels(calculation))  # one column per channel
        lines["the chunk's atomic orbitals (c, natw, ndim)"] = c * natw * ndim * zc
    return int(sum(lines.values())), {name: int(size) for name, size in lines.items()}


@dataclass(frozen=True)
class StepSize:
    """A ``Calculator.get_*`` whose peak is a step that :func:`check_step` sizes.

    ``estimate`` is the size function (:func:`step_estimate`), ``site`` the
    entry point the facade method calls, as ``module:function``, which passes
    its ``memory_check`` to the checked step, and ``step`` what that step is.
    """

    estimate: Callable
    site: str
    step: str


#: **The ``get_*`` methods of** :class:`~defuqumat.calculator.Calculator`
#: **that have a size line** (Phase 4 of ``plans/memory-management.md``). A
#: method is here only when its peak is the step :func:`check_step` sizes
#: before it starts: the SCF in ``run_scf``, a fixed-density solve in
#: ``fixed_density_states`` whose caller keeps nothing larger after it, or a
#: step with a size function of its own (:func:`kpm_conductivity_estimate`,
#: passed to :func:`check_step` as its ``estimator``). The
#: twenty other callers of ``fixed_density_states`` reach the check too, but
#: each forms something after the solve that no line counts, so they are on
#: :data:`UNSIZED_GET`. ``notes/memory-inventory.md`` has the reading behind
#: every entry. Keyed by name, so this module does not import the calculator.
SIZED_GET = MappingProxyType({
    "get_scf": StepSize(
        step_estimate, "defuqumat.scf.driver:run_scf",
        "the SCF, checked at its start with the mixer's history and the store"),
    "get_bands": StepSize(
        step_estimate, "defuqumat.workflows.bands:run_bands",
        "an energies-only fixed-density solve on the path, checked per block "
        "(fixed_density_bands); on a CPU it stacks the states of every point"),
    "get_nscf": StepSize(
        step_estimate, "defuqumat.workflows.nscf:run_nscf",
        "an energies-only fixed-density solve, then the occupations of the "
        "(nspin, nk, nbnd) energies"),
    "get_dos": StepSize(
        step_estimate, "defuqumat.workflows.dos:run_dos",
        "run_nscf's solve, then a DOS walked over energies in blocks "
        "(SMEARING_CHUNK_BYTES, ENERGY_CHUNK), small beside the solve"),
    "get_kpm_conductivity": StepSize(
        kpm_conductivity_estimate, "defuqumat.kpm.conductivity:run_kpm_conductivity",
        "the velocity tables of one k-chunk (walked_moments), the Chebyshev "
        "families and the moment blocks, checked after the setup, on a card "
        "against the card's free memory"),
})


#: **Every other public ``get_*``, with the reason it has no size line.** The
#: test ``tests/unit/test_memory_registry.py`` fails when a public ``get_*`` is
#: in neither mapping, when a name here is no longer a method, and when the
#: length of this list is not the count the test holds (78 on 2026-12-01, after
#: the KPM conductivity was walked and sized). A
#: landing that sizes a route moves its name to :data:`SIZED_GET` and lowers
#: that count.
UNSIZED_GET = MappingProxyType({
    # -- no step: a file is read into one density -----------------------------
    "get_elk_seed": "reads Elk's STATE.OUT onto the dense grid, host numpy; no "
                    "k axis and no step to check",
    "get_qe_seed": "reads a pw.x save directory onto the dense grid; no k axis "
                   "and no step to check",
    # -- the checked solve, then something no line counts --------------------
    "get_pdos": "kept states (the SCF's, or a checked re-solve with keep_states) "
                "plus atomic orbitals in 16 MiB blocks and the (nspin, nk, nproj, "
                "nbnd) table; no line for the orbitals or the table",
    "get_band_projections": "a checked kept-states solve on the path, then the "
                            "projection; the path is not walked in kset_blocks "
                            "and no line counts the orbitals or the weights",
    "get_qpi_bands": "its peak is the checked kept-states solve "
                     "(whole_grid_states), but the entry point takes no "
                     "memory_check, so the caller cannot switch the check",
    "get_tunnelling_states": "its peak is the checked kept-states solve, but "
                             "whole_grid_states takes no memory_check",
    "get_nesting": "an energies-only checked solve, but run_nesting takes no "
                   "memory_check and builds two Calculations beside the facade's "
                   "(OPEN Part XXIII item 14)",
    "get_stm": "kept states (checked on a re-solve only), then one tunnelling "
               "density on the dense grid; the density step is not counted",
    "get_sts": "kept states, then per-energy weights and samples on the tip "
               "points; only the re-solve is checked",
    "get_qpi": "kept states, then tip samples (nk, nwindow, m1 m2) and a map "
               "stack (nspin, nE, nr, m1 m2); no line for either",
    "get_vertical_transport": "kept states, then per-k overlaps and amplitudes "
                              "in pixel blocks; only the re-solve is checked",
    "get_momentum_transport": "kept states, then Gram matrices (nk, nbnd, nbnd) "
                              "per plane; only the re-solve is checked",
    "get_ultracell": "the folded states (blocks, nk0, N, nbnd, npol npwx) put on "
                     "the device whole, then N nbnd square matrices per k0; only "
                     "the folded solve is checked",
    "get_ultracell_stm": "reads the cached ultracell states and forms one density "
                         "grid by a loop over k0; no step is checked",
    "get_ultracell_sts": "the cached ultracell states and one k0 block of "
                         "N^2 nbnd npwx npol; no step is checked",
    "get_ultracell_transport": "the cached ultracell states and the per-k0 "
                               "transport buffers; no step is checked",
    "get_structure_factors": "one dense-grid density and its transform, or with "
                             "a window a sum over the SCF's states; no step is "
                             "checked",
    "get_angular_momenta": "the SCF's states and (nk, nbnd, natomwfc) "
                           "coefficients, the projectors built in 16 MiB k-blocks; "
                           "no line for the coefficients",
    # -- solves that do not pass check_step ----------------------------------
    "get_wannier": "DFTSource.states diagonalizes its own whole mesh at once "
                   "(topology.py:412), with no check and no stream branch",
    "get_exchange": "two run_wannier solves with their states kept, one per "
                    "channel; no check",
    "get_berry_curvature": "the states of the whole plane on a CPU "
                           "(DFTSource.streams is False there); no check",
    "get_chern": "an alias of get_berry_curvature(...).chern_number",
    "get_orbital_magnetization": "the states of the whole volume mesh with the "
                                 "Hamiltonians on a CPU; no check",
    "get_polarization": "one Berry string's states at a time, on a Calculation "
                        "of its own; no check",
    "get_z2": "one Wilson loop's states at a time; no check",
    "get_z2_3d": "one Wilson loop's states at a time over six planes; no check",
    "get_landau_levels": "the Peierls route runs get_wannier and host matrices "
                         "per kappa; the ultracell route stacks a solve of its "
                         "own; no check",
    "get_magnetic_bands": "its own gate (blochgrid.estimate_bytes, MEMORY_LIMIT) "
                          "and not check_step: a separate size line, not wired in",
    "get_magnetizability": "route-P SCFs under blochgrid's own gate, not "
                           "check_step",
    # -- KPM: per-k tables and moments, no solve -----------------------------
    "get_kpm_dos": "per-k Hamiltonians, S^(-1/2) tables on US/PAW and, with the "
                   "control variate, the atomic orbitals of every k at once; no check",
    "get_kpm_pdos": "the atomic orbitals of the whole grid and their S^(-1/2) "
                    "images, (nk, natw, ndim) twice; no check",
    "get_kpm_ldos": "point vectors of every k (nk, npoints npol, ndim) and the "
                    "moments; no check",
    "get_kpm_unfolded": "the moments of every k (nk, width, N) and per-k start "
                        "blocks; no check",
    # -- several SCFs, or an SCF and a derivative ----------------------------
    "get_relax": "an SCF per step (checked), then the force's reverse tape, and "
                 "the stress's in a vc-relax; no line for a tape",
    "get_hubbard_u": "a supercell SCF per (atom, alpha) beside the supercell's "
                     "ground state; each SCF is checked, the held ground state is "
                     "not in its estimate",
    "get_spiral_scan": "an SCF per q (checked, sized on the unshifted list, "
                       "MEMORY-AUDIT D2) and with gradients the dE/dq tape",
    "get_frozen_spiral_landscape": "a one-iteration SCF per q beside the cached "
                                   "ground state; checked but sized as D2 says",
    "get_spiral_relaxation": "an SCF per step, then the dE/dq tape; no line for "
                             "the tape",
    "get_magnetoelectric_tensor": "six SCFs under a field (each checked) and three "
                                  "Berry-phase runs after each, unchecked",
    "get_relaxed_anisotropy": "a constrained SCF per direction (checked) beside the "
                              "facade's cached ground state, which no estimate holds",
    "get_relaxed_sublattice_angle": "a constrained SCF per secant step (checked) "
                                    "beside the previous result kept as its seed",
    "get_piezoelectric_kmesh_ladder": "an SCF per rung (checked), then the "
                                      "piezoelectric response, with every rung's "
                                      "tensor and its field internals kept",
    # -- derivatives: a reverse or forward tape -------------------------------
    "get_forces": "the reverse tape of the frozen energy, walked in k-chunks in "
                  "memory mode and whole in speed mode; sized only by "
                  "tools/gpu/force_memory.py, compile only",
    "get_stress": "the reverse tape of the strained energy (whole with terms=True); "
                  "sized only by tools/gpu/stress_memory.py, compile only",
    "get_elastic_constants": "the cached strain response and a forward-over-"
                             "reverse tape, whole-k on US/PAW and metals",
    "get_exchange_torque": "one v_of_rho on the dense grid from the cached ground "
                           "state; no step is checked",
    "get_torque": "a kept-states solve (checked), then a jvp over a sum over k "
                  "with the store crossing whole; no line for the tangent",
    "get_orientation_torque": "a kept-states solve (checked), then three jvp over "
                              "a sum over k; tools/gpu/torque_tape.py is a probe, "
                              "not a size line",
    "get_relaxed_orientation": "up to thirty orientation-torque one-shots, each a "
                               "checked solve and three jvp",
    "get_first_order_soc": "its peak is the checked kept-states solve, but "
                           "frozen_expectation takes no memory_check and builds a "
                           "Calculation per call (OPEN Part XXIII item 14)",
    "get_spiral_spin_orbit_energy": "its peak is the checked kept-states solve, but "
                                    "spiral_spin_orbit_energy takes no memory_check",
    "get_force_theorem": "a solve per direction (checked), and with projected=True "
                         "the atomic spinors of every k (nk, 2 natw, 2 npwx)",
    "get_anisotropy": "a solve per direction (checked), and with projected=True "
                      "the atomic spinors of every k",
    # -- the linear-response stack: per-perturbation stores, D6 ---------------
    "get_dielectric_tensor": "the field's bare and first-order states, 6 x "
                             "(nspin, nk, nocc, ndim), whole in memory on a CPU even "
                             "when the solve walks; no response estimator "
                             "(MEMORY-AUDIT D6)",
    "get_born_charges": "an alias of get_dielectric_tensor(born_charges=True)",
    "get_phonons": "6 nat state sets of (nspin, nk, nocc, ndim), bare and "
                   "first-order; whole-k for a sawtooth, nspin = 2, an overlap "
                   "metal, and a spinor that is fully relativistic PAW, a metal, "
                   "on a card or an atoms= subset; D6",
    "get_phonons_at_q": "the states at k+q (an unchecked solve) and 6 nat state "
                        "sets at k+q; D6",
    "get_electron_phonon": "get_phonons_at_q's stores kept as internals, then g of "
                           "(nat, 3, nspin, nk, nbnd, nbnd); D6",
    "get_raman_tensors": "refined states, the field's 6 sets and the displacements' "
                         "6 nat sets; a spinor walks since P229, whole-k on a card "
                         "or fully relativistic PAW; D6",
    "get_vibrational_spectrum": "get_raman_tensors' peak with the displacement "
                                "response kept for the dynamical matrix; D6",
    "get_strain_response": "12 state sets (6 bare, 6 first-order) cached on the "
                           "Calculator; whole-k for a metal; D6",
    "get_piezoelectric_tensor": "refined states and the field's sets, kept on the "
                                "returned tensor as its dielectric internals; D6",
    "get_electrostriction": "refined states, the field's 6 sets, the strain "
                            "response's 12 and the elastic tape; whole-k for a "
                            "spinor or a metal; D6",
    # -- sum over states: a checked solve, then the assembly ------------------
    "get_absorption": "a checked kept-states solve at 3 nocc bands, then chi_0 "
                      "(nw, nm, nm), the Dyson solve and a static field response",
    "get_optical_conductivity": "a checked solve at nbnd + 1, then a band slice "
                                "that is a second state set on a device store",
    "get_shift_current": "a checked solve at nbnd + 1, then a band slice that is a "
                         "second state set on a device store",
    "get_shg": "a checked solve at nbnd + 1, then a band slice that is a second "
               "state set on a device store",
    "get_quantum_metric": "kubo: a checked solve and a band-slice copy; overlap: "
                          "DFTSource.states over a whole mesh, unchecked",
    "get_band_velocities": "the states and two jvp tangents of the same shape per "
                           "direction (MEMORY-AUDIT A14's tail), formed after the "
                           "check",
    "get_effective_mass": "the velocity route of get_band_velocities on its "
                          "stencil, on a Calculation built per call",
    "get_spin_susceptibility": "a checked kept-states solve, then the transverse "
                               "chi_0 (nw, nm, nm); D6",
    "get_magnon_dispersion": "one checked kept-states solve held across every q, "
                             "and a transverse chi_0 per q; D6",
    # -- real-time propagation -----------------------------------------------
    "get_realtime": "a checked solve copied to the host, then the propagation; "
                    "the updated potential holds the whole set on the device",
    "get_realtime_dielectric": "get_realtime's peak, or a first-order tower of the "
                               "states per chunk",
    "get_hhg": "get_realtime's peak and its spectrum",
    "get_harmonic_orders": "a checked solve, then 2^order copies of each chunk's "
                           "states in nested jvp",
    "get_third_harmonic": "two get_harmonic_orders runs at order 3, the first "
                          "kept while the second solves",
    "get_nonlinear_spectrum": "every computed band kept on the host, then the "
                              "hierarchy per chunk; block shapes not determined",
})


def entry_point(site: str) -> Callable:
    """The function a :class:`StepSize` names, ``module:function``, imported."""
    module, _, name = site.partition(":")
    return getattr(importlib.import_module(module), name)


def facade_registry_problems(names, sized=SIZED_GET, unsized=UNSIZED_GET) -> tuple:
    """What is wrong with the registry against the facade's ``get_*`` ``names``.

    One message per problem: a method in neither mapping, a name in either
    that is not a method any more, a name in both, an unsized entry with no
    reason. Empty when the registry covers the facade exactly.
    """
    names = set(names)
    problems = []
    for name in sorted(names - set(sized) - set(unsized)):
        problems.append(f"Calculator.{name} is in neither memory.SIZED_GET nor "
                        "memory.UNSIZED_GET: give it a size line, or a reason")
    for where, mapping in (("SIZED_GET", sized), ("UNSIZED_GET", unsized)):
        for name in sorted(set(mapping) - names):
            problems.append(f"memory.{where} names {name}, which is no longer a "
                            "public get_* of Calculator")
    for name in sorted(set(sized) & set(unsized)):
        problems.append(f"{name} is in both memory.SIZED_GET and memory.UNSIZED_GET")
    for name, reason in unsized.items():
        if not isinstance(reason, str) or not reason.strip():
            problems.append(f"memory.UNSIZED_GET gives {name} no reason")
    return tuple(problems)


def _size(n) -> str:
    """Bytes in GiB, or in MiB below one GiB, so a small step does not read 0.00."""
    return f"{n / 2**30:.2f} GiB" if abs(n) >= 2**30 else f"{n / 2**20:.1f} MiB"


def _device_available() -> int | None:
    """``bytes_limit - bytes_in_use`` of the first device, or ``None`` without statistics."""
    import jax

    stats = jax.local_devices()[0].memory_stats()
    if not stats:
        return None
    return int(stats["bytes_limit"]) - int(stats["bytes_in_use"])


def _decide(over: bool, pools) -> bool:
    """Rank 0's verdict on every pool; the identity with one pool."""
    if pools is None or pools.size <= 1:
        return over
    # Every pool reaches this whenever the check is on, so the barrier and the
    # broadcast are matched on every pool whatever its own verdict is.
    pools.barrier("memory_check")
    return pools.broadcast_flag(over)


def check_step(calculation, step: str, *, nbnd: int | None = None,
               wfc_store: str | None = None,
               keep_states: bool = True, mixer: dict | None = None,
               rows: int | None = None, hint: str = "", memory_check=None,
               pools=None, environ=None, root: str = "/",
               estimator: Callable | None = None) -> StepBudget | None:
    """Warn, or refuse, **before** ``step`` when it would not fit; ``None`` when off.

    On a CPU, :func:`step_estimate` times :data:`CPU_HEADROOM` against
    :func:`available_bytes`. On a card, the record ``calculation.card_fits``
    left by the choosers. ``hint`` names the dials to turn for this step; the
    message adds the switch. Under pools the verdict is rank 0's
    (:func:`_decide`). An estimate that cannot be made (a regime
    :func:`~defuqumat.sizing.estimate_size` does not size), or a machine with
    no limit to read, is no verdict: the step runs, with a
    :class:`MemoryBudgetWarning` that says the check was not made and why, so
    a check that silently did nothing cannot pass for one that passed. A
    ``DEFUQUMAT_MEMORY_LIMIT`` that is not a number raises: it is the caller's
    own setting, and a check against a limit it did not mean is worse than none.

    ``estimator`` replaces :func:`step_estimate` for a step that is not a solve
    of ``nbnd`` bands: a callable taking ``calculation`` and returning
    ``(bytes, lines)`` (:func:`kpm_conductivity_estimate`, bound to its step's
    sizes); ``nbnd`` and ``wfc_store`` are then not read, and without it both
    are required (``TypeError``). **On a card a step with an estimator is
    compared with the card's own free memory** (``bytes_limit -
    bytes_in_use``), since ``card_fits`` is the SCF's verdict on the SCF.
    """
    from defuqumat import batching

    if estimator is None and (nbnd is None or wfc_store is None):
        raise TypeError("check_step needs nbnd and wfc_store, or an estimator")
    platform = batching._backend()
    environ = os.environ if environ is None else environ
    mode = resolve_memory_check(memory_check, platform, environ)
    if mode == "off":
        return None
    switch = ("memory_check='off' (or DEFUQUMAT_MEMORY_CHECK=off) silences this, "
              "'refuse' stops the run here")
    estimate, available, limit, lines = 0, None, None, {}
    if platform == "cpu":
        # A misspelt DEFUQUMAT_MEMORY_LIMIT raises here, on every pool alike.
        explicit = (environ.get("DEFUQUMAT_MEMORY_LIMIT") or "").strip()
        if explicit:
            parse_bytes(explicit)
        try:
            available, limit = available_bytes(environ, root)
            if estimator is not None:
                raw, lines = estimator(calculation)
            else:
                raw, lines = step_estimate(calculation, nbnd, wfc_store,
                                           keep_states=keep_states, mixer=mixer, rows=rows)
        except Exception as error:     # no estimate is no verdict, see above
            if pools is None or pools.rank == 0:
                warnings.warn(
                    f"{step}: the memory check could not be made "
                    f"({type(error).__name__}: {error}); the step runs unchecked",
                    MemoryBudgetWarning, stacklevel=3)
            _decide(False, pools)
            return None
        estimate = int(CPU_HEADROOM * raw)
        over = estimate > available
        largest = sorted(lines.items(), key=lambda kv: -kv[1])[:3]
        message = (
            f"{step}: the estimated working set is {_size(estimate)} "
            f"(k_batch={calculation.k_batch}, band_batch={calculation.band_batch}, "
            + (f"wfc_store={wfc_store!r}, nbnd={int(nbnd)}, " if estimator is None else "")
            + f"{calculation.system.kpoints.nk} k-points; largest: "
            + ", ".join(f"{name} {_size(size)}" for name, size in largest)
            + f"), and this process has {_size(available)} left: the limit is "
            f"{limit.describe()}, minus {_size(limit.bytes - available)} resident. "
            f"{hint + ' ' if hint else ''}The estimate is a floor (defuqumat.sizing), "
            f"so a run this close may still die. {switch}.")
    elif estimator is not None and _device_available() is not None:
        # A step with its own size function is sized against the card itself,
        # not by the SCF's verdict (``card_fits``), which is about the SCF.
        available = _device_available()
        raw, lines = estimator(calculation)
        estimate = int(raw)
        over = estimate > available
        largest = sorted(lines.items(), key=lambda kv: -kv[1])[:3]
        message = (
            f"{step}: the estimated working set is {_size(estimate)} (largest: "
            + ", ".join(f"{name} {_size(size)}" for name, size in largest)
            + f"), and the device has {_size(available)} left. "
            f"{hint + ' ' if hint else ''}The estimate is a floor (defuqumat.sizing). "
            f"{switch}.")
    else:
        failed = [(what, choice) for what, choice in getattr(calculation, "card_fits", ())
                  if not choice.fits]
        over = bool(failed)
        message = (
            f"{step}: the device does not hold this run at the smallest "
            + " or ".join(f"{what} ({choice.describe()})" for what, choice in failed)
            + "; it is expected to die in its first large allocation. "
            f"{hint + ' ' if hint else ''}The estimate can read up to 1.6x low on a "
            f"card (plans/memory-management-review.md finding 10). {switch}."
        ) if failed else ""
    over = _decide(over, pools)
    if not over:
        return StepBudget(step, False, mode, estimate, available, limit, "", lines)
    rank = 0 if pools is None else pools.rank
    if rank != 0 and not message:
        message = f"{step}: rank 0 found this step over the memory budget; see its message"
    if mode == "refuse":
        raise MemoryBudgetExceeded(message)
    if rank == 0:
        warnings.warn(message, MemoryBudgetWarning, stacklevel=3)
    return StepBudget(step, True, mode, estimate, available, limit, message, lines)
