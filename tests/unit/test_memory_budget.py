"""The memory budget and the check before a step (Phase 2 of ``plans/memory-management.md``).

The limit reader is checked on fake ``/proc`` and ``/sys/fs/cgroup`` trees and
fake Slurm variables, since that is where the bugs of a reader live
(``plans/memory-management-review.md`` finding 4). The check is checked on a
two-atom silicon path with the **available bytes injected**, not a limit, and
with the eigensolver patched to record what had been warned when it was first
called, so "before the solve" is asserted rather than assumed. No SCF runs
here: the estimate is arithmetic on the calculation's shapes.
"""

from __future__ import annotations

import functools
import types
import warnings

import numpy as np
import pytest

from defuqumat import memory
from defuqumat.memory import (MemoryBudgetExceeded, MemoryBudgetWarning, MemoryLimit,
                              available_bytes, memory_limit, parse_bytes,
                              processes_on_node, resident_bytes, resolve_memory_check)

pytestmark = pytest.mark.unit

GIB = 2**30


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    for name in ("DEFUQUMAT_MEMORY_CHECK", "DEFUQUMAT_MEMORY_LIMIT", "DEFUQUMAT_POOLS"):
        monkeypatch.delenv(name, raising=False)


def _tree(root, files: dict):
    for path, text in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    return str(root)


# ---------------------------------------------------------------------------
# the limit, on fake trees
# ---------------------------------------------------------------------------

def test_a_cgroup_v2_leaf_at_max_takes_the_ancestors_limit(tmp_path):
    # Triton, job 21982661: the task's leaf reads max, the job's cgroup the cap.
    root = _tree(tmp_path, {
        "proc/self/cgroup": "0::/system.slice/job_7/step_0/user/task_0\n",
        "sys/fs/cgroup/system.slice/job_7/step_0/user/task_0/memory.max": "max\n",
        "sys/fs/cgroup/system.slice/job_7/step_0/user/memory.max": "max\n",
        "sys/fs/cgroup/system.slice/job_7/step_0/memory.max": "max\n",
        "sys/fs/cgroup/system.slice/job_7/memory.max": f"{32 * GIB}\n",
        "sys/fs/cgroup/system.slice/memory.max": f"{512 * GIB}\n",
    })
    limit = memory_limit({}, root)
    assert limit.bytes == 32 * GIB
    assert "cgroup v2" in limit.source and "/system.slice/job_7/memory.max" in limit.source


def test_a_cgroup_v2_tree_with_no_finite_limit_falls_through_to_slurm(tmp_path):
    root = _tree(tmp_path, {
        "proc/self/cgroup": "0::/a/b\n",
        "sys/fs/cgroup/a/b/memory.max": "max\n",
        "sys/fs/cgroup/a/memory.max": "max\n",
    })
    limit = memory_limit({"SLURM_MEM_PER_NODE": "32768"}, root)
    assert (limit.bytes, limit.source) == (32 * GIB, "SLURM_MEM_PER_NODE")


def test_the_cgroup_v1_no_limit_sentinel_is_ignored(tmp_path):
    sentinel = "9223372036854771712\n"
    root = _tree(tmp_path, {
        "proc/self/cgroup": "5:cpuacct,cpu:/slurm/job_3\n4:memory:/slurm/job_3/step_0\n",
        "sys/fs/cgroup/memory/slurm/job_3/step_0/memory.limit_in_bytes": sentinel,
        "sys/fs/cgroup/memory/slurm/job_3/memory.limit_in_bytes": sentinel,
        "sys/fs/cgroup/memory/memory.limit_in_bytes": sentinel,
    })
    limit = memory_limit({"SLURM_MEM_PER_NODE": "1024"}, root)
    assert (limit.bytes, limit.source) == (GIB, "SLURM_MEM_PER_NODE")
    # ... and a finite ancestor is taken.
    (tmp_path / "sys/fs/cgroup/memory/slurm/job_3/memory.limit_in_bytes").write_text(
        f"{8 * GIB}\n")
    limit = memory_limit({"SLURM_MEM_PER_NODE": "1024"}, root)
    assert limit.bytes == 8 * GIB and "cgroup v1" in limit.source


def test_slurm_per_node_and_per_cpu(tmp_path):
    root = str(tmp_path)        # no cgroup, no meminfo
    assert memory_limit({"SLURM_MEM_PER_NODE": "2048"}, root).bytes == 2 * GIB
    node = memory_limit({"SLURM_MEM_PER_CPU": "1000", "SLURM_CPUS_ON_NODE": "4"}, root)
    assert node.bytes == 4000 * 2**20
    assert node.source == "SLURM_MEM_PER_CPU x SLURM_CPUS_ON_NODE"
    task = memory_limit({"SLURM_MEM_PER_CPU": "1000", "SLURM_CPUS_PER_TASK": "3"}, root)
    assert task.bytes == 3000 * 2**20
    assert task.source == "SLURM_MEM_PER_CPU x SLURM_CPUS_PER_TASK"


def test_the_environment_variable_wins_and_takes_suffixes(tmp_path):
    root = _tree(tmp_path, {
        "proc/self/cgroup": "0::/job\n",
        "sys/fs/cgroup/job/memory.max": f"{32 * GIB}\n",
    })
    limit = memory_limit({"DEFUQUMAT_MEMORY_LIMIT": "2G", "SLURM_MEM_PER_NODE": "4096"},
                         root)
    assert (limit.bytes, limit.source) == (2 * GIB, "DEFUQUMAT_MEMORY_LIMIT")
    assert parse_bytes("512M") == 512 * 2**20
    assert parse_bytes("1.5G") == int(1.5 * GIB)
    assert parse_bytes("4GiB") == parse_bytes("4gb") == parse_bytes("4 G") == 4 * GIB
    assert parse_bytes("1T") == 2**40 and parse_bytes("2K") == 2048
    assert parse_bytes("1024") == 1024
    for bad in ("abc", "-1G", "0", "12X"):
        with pytest.raises(ValueError):
            parse_bytes(bad)


def test_memavailable_plus_the_resident_set_is_the_last_source(tmp_path):
    root = _tree(tmp_path, {
        "proc/meminfo": "MemTotal: 9000 kB\nMemFree: 100 kB\nMemAvailable: 1000 kB\n",
        "proc/self/status": "Name: python\nVmPeak: 900 kB\nVmRSS: 500 kB\n",
    })
    limit = memory_limit({}, root)
    assert (limit.bytes, limit.source) == (1500 * 1024, "MemAvailable + resident")
    # What is left is the machine's MemAvailable, by construction.
    assert available_bytes({}, root)[0] == 1000 * 1024


def test_resident_bytes_reads_vmrss(tmp_path):
    root = _tree(tmp_path, {"proc/self/status": "VmHWM:\t 9 kB\nVmRSS:\t  123456 kB\n"})
    assert resident_bytes(root) == 123456 * 1024
    assert resident_bytes(str(tmp_path / "nowhere")) == 0
    assert resident_bytes() > 0       # this process, on Linux


def test_no_source_at_all_is_an_error_that_names_the_variable(tmp_path):
    with pytest.raises(OSError, match="DEFUQUMAT_MEMORY_LIMIT"):
        memory_limit({}, str(tmp_path))


def test_pools_on_one_node_share_the_nodes_limit(tmp_path):
    root = _tree(tmp_path, {
        "proc/self/cgroup": "0::/job\n",
        "sys/fs/cgroup/job/memory.max": f"{32 * GIB}\n",
    })
    environ = {"DEFUQUMAT_POOLS": "4", "SLURM_TASKS_PER_NODE": "3,1", "SLURM_NODEID": "0"}
    limit = memory_limit(environ, root)
    assert (limit.bytes, limit.read, limit.processes) == (32 * GIB // 3, 32 * GIB, 3)
    assert "divided among 3 pools" in limit.describe()
    assert processes_on_node({**environ, "SLURM_NODEID": "1"}) == 1
    assert processes_on_node({"DEFUQUMAT_POOLS": "4", "SLURM_TASKS_PER_NODE": "2(x2)"}) == 2
    assert processes_on_node({"DEFUQUMAT_POOLS": "4", "SLURM_JOB_NUM_NODES": "2"}) == 2
    assert processes_on_node({"DEFUQUMAT_POOLS": "4"}) == 4
    assert processes_on_node({}) == 1
    # A per-task Slurm figure and the explicit limit are this process's own.
    assert memory_limit({**environ, "DEFUQUMAT_MEMORY_LIMIT": "8G"}, root).bytes == 8 * GIB
    task = memory_limit({"DEFUQUMAT_POOLS": "4", "SLURM_MEM_PER_CPU": "1024",
                         "SLURM_CPUS_PER_TASK": "2"}, str(tmp_path / "empty"))
    assert (task.bytes, task.processes) == (2 * GIB, 1)


def test_the_switch_keyword_beats_the_environment_beats_the_policy():
    assert resolve_memory_check(None, "cpu", {}) == memory.CPU_MEMORY_CHECK == "warn"
    assert resolve_memory_check(None, "gpu", {}) == memory.CARD_MEMORY_CHECK == "warn"
    assert resolve_memory_check(None, "cpu", {"DEFUQUMAT_MEMORY_CHECK": "off"}) == "off"
    assert resolve_memory_check("refuse", "cpu", {"DEFUQUMAT_MEMORY_CHECK": "off"}) == "refuse"
    with pytest.raises(ValueError, match="memory_check"):
        resolve_memory_check("never", "cpu", {})
    with pytest.raises(ValueError, match="DEFUQUMAT_MEMORY_CHECK"):
        resolve_memory_check(None, "cpu", {"DEFUQUMAT_MEMORY_CHECK": "loud"})


# ---------------------------------------------------------------------------
# the check before a fixed-density solve, on a CPU
# ---------------------------------------------------------------------------

SILICON = """
 &control
    calculation = 'scf'
 /
 &system
    ibrav = 2, celldm(1) = 10.2, nat = 2, ntyp = 1,
    ecutwfc = 12.0, nosym = .true.
 /
 &electrons
    conv_thr = 1.0d-8
 /
ATOMIC_SPECIES
 Si 28.086 Si.pz-vbc.UPF
ATOMIC_POSITIONS crystal
 Si 0.00 0.00 0.00
 Si 0.25 0.25 0.25
K_POINTS (automatic)
 2 2 2 0 0 0
"""

NBND, NPATH = 16, 40


class _Reached(Exception):
    """The eigensolver was called; the test stops the solve there."""


@pytest.fixture(scope="module")
def silicon_path(pseudo_dir):
    from defuqumat.calculator import Calculator
    from defuqumat.scf.driver import Calculation
    from defuqumat.system.kpoints import KPoints

    calculator = Calculator.from_text(SILICON, pseudo_dir, announce=False)
    path = KPoints.from_cartesian(np.linspace([0.0, 0.0, 0.0], [0.5, 0.5, 0.5], NPATH),
                                  np.full(NPATH, 1.0 / NPATH))
    calculation = Calculation(calculator.system, calculator.pseudos).at_kpoints(path)
    density = np.zeros((1, *calculation.basis.dense.grid))
    return calculator, calculation, density


@pytest.fixture
def solver_calls(monkeypatch):
    """Every eigensolver route of ``fixed_density_states``, patched to record and stop.

    Each records the :class:`MemoryBudgetWarning` s caught so far at the moment
    it is called, so a test can say whether the warning came first.
    """
    from defuqumat.scf import streaming
    from defuqumat.scf.driver import Calculation
    from defuqumat.workflows import nscf

    calls, caught = [], {"record": []}

    def stop(name):
        def route(*args, **kwargs):
            calls.append((name, [w for w in caught["record"]
                                 if issubclass(w.category, MemoryBudgetWarning)]))
            raise _Reached(name)
        return route

    monkeypatch.setattr(Calculation, "diagonalize", stop("diagonalize"))
    monkeypatch.setattr(streaming, "stream_eigenvalues", stop("stream_eigenvalues"))
    monkeypatch.setattr(streaming, "stream_states", stop("stream_states"))
    # The Hamiltonians are built just before the solve; their potential is not
    # what is tested, and the routes above never read them.
    monkeypatch.setattr(nscf, "fixed_density_hamiltonians", lambda *a, **k: ())
    return calls, caught


def _budgets(monkeypatch):
    """Record every :func:`memory.check_step` verdict, so a silent pass is seen to be a pass."""
    seen = []
    real = memory.check_step

    @functools.wraps(real)
    def recording(*args, **kwargs):
        seen.append(real(*args, **kwargs))
        return seen[-1]

    monkeypatch.setattr(memory, "check_step", recording)
    return seen


def _inject(monkeypatch, available):
    """What the process has left, injected; the limit's source says so."""
    limit = MemoryLimit(available + GIB, "an injected test limit", available + GIB, 1)
    monkeypatch.setattr(memory, "available_bytes",
                        lambda environ=None, root="/": (int(available), limit))


def _solve(silicon_path, caught, **options):
    from defuqumat.workflows.nscf import fixed_density_states

    calculator, calculation, density = silicon_path
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        # The solver stubs read this same list when they are called.
        caught["record"] = record
        return fixed_density_states(
            calculation.system, calculator.pseudos, density, nbnd=NBND,
            calculation=calculation, **options)


def _between(silicon_path):
    """Available bytes above the walked solve's estimate and below the stacked one's."""
    _, calculation, _ = silicon_path
    stacked, _ = memory.step_estimate(calculation, NBND, "device", keep_states=True)
    walked, _ = memory.step_estimate(calculation, NBND, "stream", keep_states=False)
    assert walked < stacked / 3, (walked, stacked)
    return int((walked * stacked) ** 0.5), stacked, walked


def test_the_stacked_set_is_in_the_estimate(silicon_path):
    # The line that decides a kept-states solve is (nspin, nk, nbnd, npwx), and
    # the solve's starting block beside it: two copies of the set.
    _, calculation, _ = silicon_path
    stacked, lines = memory.step_estimate(calculation, NBND, "device")
    npwx = int(calculation.basis.planewaves.npwx)
    one_set = NPATH * NBND * npwx * 16
    assert lines["wavefunctions (nspin,nk,nbnd,ndim)"] == one_set
    assert stacked >= 2 * one_set
    # Built tables are the calculation's and are not counted again.
    assert not any(name.startswith("projector core") for name in lines)


def test_a_kept_states_solve_over_the_budget_warns_before_the_solver(
        silicon_path, solver_calls, monkeypatch):
    calls, caught = solver_calls
    available, stacked, _ = _between(silicon_path)
    _inject(monkeypatch, available)
    with pytest.raises(_Reached):
        _solve(silicon_path, caught, keep_states=True)
    assert len(calls) == 1
    name, warned_before = calls[0]
    assert name == "diagonalize"
    assert len(warned_before) == 1, "the warning must come before the eigensolver"
    message = str(warned_before[0].message)
    assert "keep_states=False" in message and "an injected test limit" in message
    assert f"is {memory._size(stacked)}" in message
    assert f"{memory._size(available)} left" in message


def test_an_energies_only_walk_on_the_same_budget_does_not_warn(
        silicon_path, solver_calls, monkeypatch):
    calls, caught = solver_calls
    available, _, walked = _between(silicon_path)
    _inject(monkeypatch, available)
    seen = _budgets(monkeypatch)
    with pytest.raises(_Reached):
        _solve(silicon_path, caught, keep_states=False, wfc_store="stream")
    assert [name for name, _ in calls] == ["stream_eigenvalues"]
    assert calls[0][1] == []
    # The check ran and passed, at the walked estimate: a check that never ran
    # would leave nothing here.
    assert len(seen) == 1 and seen[0] is not None
    assert not seen[0].over and seen[0].estimate == walked < available


def test_on_a_cpu_the_default_energies_only_route_walks_and_is_sized_as_a_walk(
        silicon_path, solver_calls, monkeypatch):
    # Phase 1 (1f17def4, merged with bands-robust): a solve that keeps no
    # states is streamed whatever the store says, so on a CPU, where the store
    # is 'device', it walks the k-points, and the check sizes that walk. A
    # check still sized on the store would read the stacked set and warn here.
    calls, caught = solver_calls
    available, _, walked = _between(silicon_path)
    _inject(monkeypatch, available)
    seen = _budgets(monkeypatch)
    with pytest.raises(_Reached):
        _solve(silicon_path, caught, keep_states=False)
    assert [name for name, _ in calls] == ["stream_eigenvalues"]
    assert calls[0][1] == []
    assert len(seen) == 1 and seen[0] is not None
    assert not seen[0].over and seen[0].estimate == walked < available


def test_refuse_raises_and_the_solver_is_never_called(silicon_path, solver_calls,
                                                     monkeypatch):
    calls, caught = solver_calls
    available, _, _ = _between(silicon_path)
    _inject(monkeypatch, available)
    with pytest.raises(MemoryBudgetExceeded, match="keep_states=False"):
        _solve(silicon_path, caught, keep_states=True, memory_check="refuse")
    monkeypatch.setenv("DEFUQUMAT_MEMORY_CHECK", "refuse")
    with pytest.raises(MemoryBudgetExceeded):
        _solve(silicon_path, caught, keep_states=True)
    assert calls == []


def test_off_silences_and_the_keyword_beats_the_environment(silicon_path, solver_calls,
                                                           monkeypatch):
    calls, caught = solver_calls
    available, _, _ = _between(silicon_path)
    _inject(monkeypatch, available)
    with pytest.raises(_Reached):
        _solve(silicon_path, caught, keep_states=True, memory_check="off")
    assert calls[-1][1] == []
    monkeypatch.setenv("DEFUQUMAT_MEMORY_CHECK", "off")
    with pytest.raises(_Reached):
        _solve(silicon_path, caught, keep_states=True)
    assert calls[-1][1] == []
    # The keyword beats the environment, both ways.
    with pytest.raises(_Reached):
        _solve(silicon_path, caught, keep_states=True, memory_check="warn")
    assert len(calls[-1][1]) == 1
    monkeypatch.setenv("DEFUQUMAT_MEMORY_CHECK", "refuse")
    with pytest.raises(_Reached):
        _solve(silicon_path, caught, keep_states=True, memory_check="warn")
    assert len(calls[-1][1]) == 1
    assert len(calls) == 4


# ---------------------------------------------------------------------------
# the check at the start of the SCF
# ---------------------------------------------------------------------------

def test_the_scf_is_checked_before_its_start(silicon_path, monkeypatch):
    from defuqumat.scf.driver import Calculation, run_scf

    calculator, calculation, _ = silicon_path
    # The mixer's history is host memory, and on a CPU that is the same memory.
    _, lines = memory.step_estimate(calculation, NBND, "device",
                                    mixer=dict(mixing_mode="anderson"))
    assert any(name.startswith("mixer history") for name in lines)
    calls = []
    monkeypatch.setattr(Calculation, "starting_wavefunctions",
                        lambda *a, **k: calls.append(1) or (_ for _ in ()).throw(_Reached()))
    monkeypatch.setattr(Calculation, "diagonalize",
                        lambda *a, **k: calls.append(2) or (_ for _ in ()).throw(_Reached()))
    _inject(monkeypatch, 1024)
    with pytest.raises(MemoryBudgetExceeded, match="the SCF") as refused:
        run_scf(calculator.system, calculator.pseudos, memory_check="refuse")
    assert calls == []
    assert "the SCF: the estimated working set" in str(refused.value)
    assert "an injected test limit" in str(refused.value)
    _inject(monkeypatch, 64 * GIB)
    seen = _budgets(monkeypatch)
    with pytest.raises(_Reached):
        run_scf(calculator.system, calculator.pseudos, memory_check="refuse")
    assert len(seen) == 1 and not seen[0].over and calls == [1]


# ---------------------------------------------------------------------------
# the calculator: the option is forwarded and is not in the SCF key
# ---------------------------------------------------------------------------

def test_memory_check_is_shared_and_out_of_the_scf_cache_key(pseudo_dir, monkeypatch):
    from defuqumat import calculator as calculator_module
    from defuqumat.calculator import SCF_ONLY_OPTIONS, SHARED_OPTIONS, Calculator
    from defuqumat.workflows import bands

    assert "memory_check" in SHARED_OPTIONS and "memory_check" not in SCF_ONLY_OPTIONS
    runs, band_calls = [], []
    real_scf, real_bands = calculator_module.run_scf, bands.run_bands

    @functools.wraps(real_scf)
    def fake_scf(system, pseudos, **kwargs):
        runs.append(kwargs)
        return types.SimpleNamespace(
            require_converged=lambda quantity: result, converged=True,
            density=np.zeros(1), fermi_energy=0.0, homo=0.0)

    @functools.wraps(real_bands)
    def fake_bands(*args, **kwargs):
        band_calls.append(kwargs)
        return "bands"

    result = None
    monkeypatch.setattr(calculator_module, "run_scf", fake_scf)
    monkeypatch.setattr(bands, "run_bands", fake_bands)
    calc = Calculator.from_text(SILICON, pseudo_dir, announce=False, memory_check="warn")
    result = calc.get_scf()
    assert runs[-1]["memory_check"] == "warn"
    assert calc.get_scf(memory_check="off") is result
    assert calc.get_bands("G-X", memory_check="refuse") == "bands"
    assert band_calls[-1]["memory_check"] == "refuse"
    assert len(runs) == 1
    # The guard: an option that is in the key does rerun.
    calc.get_scf(conv_thr=1e-9)
    assert len(runs) == 2


# ---------------------------------------------------------------------------
# on a card: the choosers' verdict, and the collective decision
# ---------------------------------------------------------------------------

def test_a_card_chooser_that_does_not_fit_is_recorded_and_the_choice_kept(monkeypatch,
                                                                       silicon_path):
    from defuqumat import batching, sizing
    from defuqumat.scf import driver

    calculator, _, _ = silicon_path
    monkeypatch.setattr(batching, "_backend", lambda: "gpu")
    full = sizing.KBatchChoice(k_batch=1, fits=False, estimate=40 * GIB,
                               available=10 * GIB)
    monkeypatch.setattr(sizing, "choose_k_batch", lambda *a, **k: full)
    verdicts = []
    chosen = driver.resolve_k_batch_for("fit", "memory", calculator.system,
                                        calculator.pseudos, band_batch=None,
                                        verdicts=verdicts)
    assert chosen == 1 and verdicts == [("k chunk", full)]
    assert driver.resolve_k_batch_for("fit", "memory", calculator.system,
                                      calculator.pseudos, band_batch=None) == 1

    held = types.SimpleNamespace(card_fits=tuple(verdicts))
    with pytest.warns(MemoryBudgetWarning, match="k chunk.*40.00 GiB"):
        budget = memory.check_step(held, "a solve", nbnd=8, wfc_store="stream")
    assert budget.over
    with pytest.raises(MemoryBudgetExceeded):
        memory.check_step(held, "a solve", nbnd=8, wfc_store="stream",
                          memory_check="refuse")
    fits = types.SimpleNamespace(card_fits=(("k chunk", sizing.KBatchChoice(
        k_batch=None, fits=True, estimate=GIB, available=10 * GIB)),))
    with warnings.catch_warnings():
        warnings.simplefilter("error", MemoryBudgetWarning)
        assert not memory.check_step(fits, "a solve", nbnd=8, wfc_store="stream").over


class _Pools:
    """Two pools, seen from ``rank``; the broadcast gives rank 0's flag."""

    size = 2

    def __init__(self, rank, rank0_over):
        self.rank, self.rank0_over, self.barriers = rank, rank0_over, 0

    def barrier(self, name):
        self.barriers += 1

    def broadcast_flag(self, value):
        return bool(value) if self.rank == 0 else self.rank0_over


def test_under_pools_rank_zero_decides_and_every_pool_refuses(monkeypatch):
    monkeypatch.setattr(memory, "step_estimate", lambda *a, **k: (100, {"x": 100}))
    _inject(monkeypatch, 1000)
    held = types.SimpleNamespace(k_batch=1, band_batch=1,
                                 system=types.SimpleNamespace(
                                     kpoints=types.SimpleNamespace(nk=4)))
    # Rank 1 fits on its own numbers; rank 0 did not.
    pools = _Pools(rank=1, rank0_over=True)
    with pytest.raises(MemoryBudgetExceeded):
        memory.check_step(held, "the SCF", nbnd=8, wfc_store="stream",
                          memory_check="refuse", pools=pools)
    assert pools.barriers == 1
    # Under 'warn' only rank 0 speaks, and every pool knows the verdict.
    with warnings.catch_warnings():
        warnings.simplefilter("error", MemoryBudgetWarning)
        assert memory.check_step(held, "the SCF", nbnd=8, wfc_store="stream",
                                 pools=_Pools(rank=1, rank0_over=True)).over
    # Rank 0 over, rank 1's own figure ignored: rank 0 warns.
    _inject(monkeypatch, 10)
    with pytest.warns(MemoryBudgetWarning):
        memory.check_step(held, "the SCF", nbnd=8, wfc_store="stream",
                          pools=_Pools(rank=0, rank0_over=None))


def test_a_band_batch_that_does_not_fit_is_recorded_and_still_warned(monkeypatch,
                                                                    silicon_path):
    from defuqumat import batching, sizing
    from defuqumat.scf import driver

    calculator, _, _ = silicon_path
    monkeypatch.setattr(batching, "_backend", lambda: "gpu")
    monkeypatch.delenv("DEFUQUMAT_BAND_BATCH", raising=False)
    full = sizing.BandBatchChoice(band_batch=1, fits=False, estimate=40 * GIB,
                                  available=10 * GIB)
    monkeypatch.setattr(sizing, "choose_band_batch", lambda *a, **k: full)
    verdicts = []
    with pytest.warns(RuntimeWarning, match="does not fit even one band"):
        chosen = driver.resolve_band_batch_for("default", "memory", calculator.system,
                                               calculator.pseudos, k_batch=1,
                                               verdicts=verdicts)
    assert chosen == 1 and verdicts == [("band batch", full)]


def test_an_estimate_that_cannot_be_made_says_so_and_the_step_runs(
        silicon_path, solver_calls, monkeypatch):
    # A check that raised inside and passed in silence would read as a pass.
    calls, caught = solver_calls

    def broken(*args, **kwargs):
        raise KeyError("a line sizing.py does not have")

    monkeypatch.setattr(memory, "step_estimate", broken)
    _inject(monkeypatch, 64 * GIB)
    with pytest.raises(_Reached):
        _solve(silicon_path, caught, keep_states=True)
    assert len(calls) == 1 and len(calls[0][1]) == 1
    assert "could not be made (KeyError" in str(calls[0][1][0].message)


def test_a_limit_that_is_not_a_number_raises_before_the_solver(silicon_path, solver_calls,
                                                              monkeypatch):
    calls, caught = solver_calls
    monkeypatch.setenv("DEFUQUMAT_MEMORY_LIMIT", "32 gigs")
    with pytest.raises(ValueError, match="32 gigs"):
        _solve(silicon_path, caught, keep_states=True)
    assert calls == []
