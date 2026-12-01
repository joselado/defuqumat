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

No state is kept here: every call reads the files and the environment again,
which is a handful of small reads.
"""

from __future__ import annotations

import os
import re
import warnings
from dataclasses import dataclass, field

__all__ = [
    "MEMORY_CHECKS", "CPU_MEMORY_CHECK", "CARD_MEMORY_CHECK", "CPU_HEADROOM",
    "MemoryBudgetWarning", "MemoryBudgetExceeded", "MemoryLimit", "StepBudget",
    "parse_bytes", "memory_limit", "resident_bytes", "available_bytes",
    "processes_on_node", "resolve_memory_check", "step_estimate", "check_step",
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


def _size(n) -> str:
    """Bytes in GiB, or in MiB below one GiB, so a small step does not read 0.00."""
    return f"{n / 2**30:.2f} GiB" if abs(n) >= 2**30 else f"{n / 2**20:.1f} MiB"


def _decide(over: bool, pools) -> bool:
    """Rank 0's verdict on every pool; the identity with one pool."""
    if pools is None or pools.size <= 1:
        return over
    # Every pool reaches this whenever the check is on, so the barrier and the
    # broadcast are matched on every pool whatever its own verdict is.
    pools.barrier("memory_check")
    return pools.broadcast_flag(over)


def check_step(calculation, step: str, *, nbnd: int, wfc_store: str,
               keep_states: bool = True, mixer: dict | None = None,
               rows: int | None = None, hint: str = "", memory_check=None,
               pools=None, environ=None, root: str = "/") -> StepBudget | None:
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
    """
    from defuqumat import batching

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
            f"wfc_store={wfc_store!r}, nbnd={int(nbnd)}, "
            f"{calculation.system.kpoints.nk} k-points; largest: "
            + ", ".join(f"{name} {_size(size)}" for name, size in largest)
            + f"), and this process has {_size(available)} left: the limit is "
            f"{limit.describe()}, minus {_size(limit.bytes - available)} resident. "
            f"{hint + ' ' if hint else ''}The estimate is a floor (defuqumat.sizing), "
            f"so a run this close may still die. {switch}.")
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
