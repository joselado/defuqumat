"""k-point pools (``defuqumat.parallel``): the split, the store, the collectives, the SCF.

The multi-process tests start real processes over a localhost coordinator, one
per pool, each with a hard timeout: a collective that one rank never reaches
hangs the others, and a test must fail rather than hang the gate.

The SCF invariance test is the ``k_batch`` rule extended to pools: the number
of pools must not be visible in any result beyond round-off, since the pools
change only the order the k contributions are added in. It runs at
``conv_thr = 1e-12`` and asserts 1e-10 Ry, and the starting states are drawn
with one fixed key per k-point (``Calculation.starting_wavefunctions``), so the
split cannot change where the SCF starts. Its guard, removing the all-reduce,
must move the energy by far more than that, which is what shows the invariance
test can see a pool that sums only its own share.

Every test that starts processes is ``slow``: each pays a process start, the
distributed handshake and a cold compile, 15 to 30 s, and none is a number
against a reference code, which is the gate's rule (the ``test-runs`` skill).
The split, the store and the refusals stay in the gate.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import numpy as np
import pytest

from defuqumat.parallel import PoolStore, Pools, SerialCommunicator

REPO = Path(__file__).resolve().parents[2]

SILICON_8K = """\
&control
  calculation = 'scf'
/
&system
  ibrav = 2, celldm(1) = 10.2, nat = 2, ntyp = 1, ecutwfc = 12.0,
  nosym = .true., noinv = .true.
/
&electrons
/
ATOMIC_SPECIES
 Si 28.086 Si.pz-vbc.UPF
ATOMIC_POSITIONS alat
 Si 0.00 0.00 0.00
 Si 0.25 0.25 0.25
K_POINTS automatic
 2 2 2 0 0 0
"""

# The regime the pools are for: a noncollinear magnet (so no time reversal),
# ultrasoft, smeared, without symmetry -- benchmarks/fe-mag-1k.in on a 2x2x2 grid.
IRON_NONCOLLINEAR_8K = (REPO / "benchmarks" / "fe-mag-1k.in").read_text()
IRON_NONCOLLINEAR_8K = IRON_NONCOLLINEAR_8K[: IRON_NONCOLLINEAR_8K.upper().index("K_POINTS")] \
    + "K_POINTS automatic\n 2 2 2 0 0 0\n"
IRON_NONCOLLINEAR_8K = IRON_NONCOLLINEAR_8K.replace(
    "&system", "&system\n  nosym = .true., noinv = .true.,", 1)


class _FakeCommunicator:
    def __init__(self, size, rank):
        self.size, self.rank = size, rank


def test_counts_and_rows_are_contiguous_blocks():
    """``divide_et_impera``'s split: contiguous, the remainder to the first pools."""
    pools = [Pools(_FakeCommunicator(3, rank)) for rank in range(3)]
    assert pools[0].counts(10) == [4, 3, 3]
    rows = [p.rows(10) for p in pools]
    assert [list(r) for r in rows] == [[0, 1, 2, 3], [4, 5, 6], [7, 8, 9]]
    assert np.array_equal(np.concatenate(rows), np.arange(10))


def test_serial_pools_are_the_identity():
    pools = Pools(SerialCommunicator())
    local = np.arange(12.0).reshape(1, 3, 4)
    assert pools.size == 1 and pools.rank == 0
    assert np.array_equal(pools.gather_k(local, 3), local)
    tree = (np.ones(3), (), None)
    assert pools.allreduce_sum(tree) is tree
    assert pools.broadcast_flag(True) is True


def test_a_pool_store_cannot_be_read_as_the_whole_set():
    """The whole point of the type: a whole-set consumer must fail, not misread."""
    store = PoolStore(np.zeros((1, 2, 3, 4), complex), [5, 6], nk=9)
    with pytest.raises(TypeError, match="one k-point pool's share"):
        np.asarray(store)
    with pytest.raises(ValueError):
        PoolStore(np.zeros((1, 2, 3, 4)), [5], nk=9)


def test_refusals_name_what_pools_do_not_cover():
    from types import SimpleNamespace

    from defuqumat.scf.driver import _refuse_under_pools

    pools = Pools(_FakeCommunicator(2, 0))
    calculation = SimpleNamespace(system=SimpleNamespace(kpoints=SimpleNamespace(nk=8),
                                                         occupations="fixed"),
                                  spiral=False)
    quiet = dict(checkpointing=False, residual_solver=None, rotate_moments=False,
                 field=None)
    _refuse_under_pools(pools, calculation, **quiet)
    _refuse_under_pools(pools, calculation, **{**quiet, "checkpointing": True})
    _refuse_under_pools(pools, calculation, **{**quiet, "field": object()})
    _refuse_under_pools(pools, calculation, **{**quiet, "rotate_moments": True})
    # The residual solver runs under pools with its default Jacobian, the
    # central difference; the two that differentiate stay refused.
    _refuse_under_pools(pools, calculation,
                        **{**quiet, "residual_solver": "finite-difference"})
    for name, value, words in [
            ("residual_solver", "autodiff", "residual scf_solver with jvp='autodiff'"),
            ("residual_solver", "sternheimer",
             "residual scf_solver with jvp='sternheimer'")]:
        with pytest.raises(NotImplementedError, match=words):
            _refuse_under_pools(pools, calculation, **{**quiet, name: value})
    few = SimpleNamespace(system=SimpleNamespace(kpoints=SimpleNamespace(nk=1),
                                                 occupations="fixed"), spiral=False)
    with pytest.raises(NotImplementedError, match="2 pools for 1 k-points"):
        _refuse_under_pools(pools, few, **quiet)
    # Two pairs that crashed instead (audit 2026-11-15, ``driver-c`` F1, F2).
    mixed = SimpleNamespace(**vars(calculation), switch_precision=object())
    with pytest.raises(NotImplementedError, match="band_precision='mixed'"):
        _refuse_under_pools(pools, mixed, **quiet)
    with pytest.raises(NotImplementedError, match="Newton-Krylov warm-up"):
        _refuse_under_pools(pools, calculation,
                            **{**quiet, "residual_solver": "finite-difference"}, warmup=6,
                            warmup_mixing="ldos")
    # the kerker warm-up takes the pooled step and runs; plain mixing has none
    _refuse_under_pools(pools, calculation,
                        **{**quiet, "residual_solver": "finite-difference"}, warmup=6)
    _refuse_under_pools(pools, calculation, **quiet, warmup=6)


@pytest.mark.parametrize("scheme", ["tetrahedra", "tetrahedra_opt", "from_input"])
def test_a_pooled_residual_refuses_tetrahedra_before_any_collective(scheme):
    """The occupations ``F`` has no form for stop every rank before the protocol (I53).

    Raised inside ``PooledScfResidual._evaluate`` instead, after the eigenvalue
    gather, they hung a two-pool run until the heartbeat (D22, Si 8k
    tetrahedra: both ranks exit -6 after 315 s, rank 0's traceback never
    printed). So the entry guard refuses them for any residual solver on every
    rank; mixing is not refused. ``make_residual`` no longer refuses them, since
    on one process a residual solver takes both (I71); the pooled pair is the
    one left unmeasured.
    """
    from types import SimpleNamespace

    from defuqumat.scf.driver import _refuse_under_pools
    from defuqumat.scf.residual import make_residual

    pools = Pools(_FakeCommunicator(2, 1))
    system = SimpleNamespace(kpoints=SimpleNamespace(nk=8), occupations=scheme,
                             spiral_q=None)
    calculation = SimpleNamespace(system=system, spiral=False, magnetic_field=None)
    quiet = dict(checkpointing=False, residual_solver=None, rotate_moments=False,
                 field=None)
    _refuse_under_pools(pools, calculation, **quiet)
    for jvp in ("finite-difference", "autodiff"):
        with pytest.raises(NotImplementedError,
                           match=f"occupations={scheme!r} has no pooled form"):
            _refuse_under_pools(pools, calculation, **{**quiet, "residual_solver": jvp})
    # The sibling refusals of ``make_residual`` still fire on their own.
    fixed = SimpleNamespace(kpoints=system.kpoints, occupations="fixed", spiral_q=None)
    # A held field runs since I73 and a feedback field since its feedback
    # round; a decaying field (reducebf < 1) is what stays refused.
    decaying = SimpleNamespace(constraint="none", reducebf=0.9, atomic=None)
    with pytest.raises(NotImplementedError, match="reducebf"):
        make_residual(SimpleNamespace(system=fixed, magnetic_field=decaying), 4, 1e-10)
    # A plain spiral is admitted on one process since I72, and a norm-conserving
    # one with a Hubbard U since its complex ``ns`` is packed as pairs
    # (``notes/incompat/residual-spinor-u.md``); the ultrasoft spiral with a U
    # is a refusal that stays (``tests/unit/test_residual_spiral.py``).
    spiral = SimpleNamespace(kpoints=system.kpoints, occupations="fixed",
                             spiral_q=(0.0, 0.0, 0.1))
    with pytest.raises(NotImplementedError, match="spiral with a Hubbard U on an ultrasoft"):
        make_residual(SimpleNamespace(system=spiral, magnetic_field=None,
                                      spiral=True, noncolin=True, is_hubbard=True,
                                      is_paw=False, is_ultrasoft=True), 4, 1e-10)



def test_a_pooled_residual_refuses_the_jacobians_that_differentiate():
    """``PooledScfResidual`` (I53) has only the central difference; the other two raise.

    The entry refusal (above) stops ``autodiff`` and ``sternheimer`` before a
    pooled residual exists; this is the second line, on the object itself, and
    the check that only rank 0 may open an evaluation.
    """
    from defuqumat.scf.residual import PooledScfResidual, ScfResidual

    serial = ScfResidual(None, 4, 1e-10, ((1, 2, 2, 2),), 8)
    pooled = PooledScfResidual.of(serial, Pools(_FakeCommunicator(2, 0)), [0, 1], None)
    x = np.zeros(8)
    with pytest.raises(NotImplementedError, match="jvp='autodiff' is not available"):
        pooled.jvp(x, x, 0)
    with pytest.raises(NotImplementedError, match="jvp='sternheimer' is not available"):
        pooled.sternheimer_jacobian(x, 0)
    other = PooledScfResidual.of(serial, Pools(_FakeCommunicator(2, 1)), [2, 3], None)
    with pytest.raises(RuntimeError, match="only rank 0 drives"):
        other.step(x, None)


# ----------------------------------------------------------------- processes


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("localhost", 0))
        return sock.getsockname()[1]


def _start_pools(script: str, size: int, *args, timeout: float = 300.0,
                 env_extra: dict | None = None) -> list[tuple[int, str, str]]:
    """Run ``script`` as ``size`` pools; ``(returncode, stdout, stderr)`` per rank."""
    port = _free_port()
    base = {k: v for k, v in os.environ.items()
            if not k.startswith(("DEFUQUMAT_POOL", "DEFUQUMAT_COORDINATOR"))}
    base.update(JAX_PLATFORMS="cpu", DEFUQUMAT_THREADS="2",
                PYTHONPATH=str(REPO) + os.pathsep + base.get("PYTHONPATH", ""))
    base.update(env_extra or {})
    # Each rank writes to files rather than pipes. With pipes only the rank being
    # waited on is drained, so a later rank whose output passes the 64 KiB pipe
    # buffer blocks in its write, never reaches the shutdown barrier, and rank 0
    # aborts there (``Shutdown barrier has failed ... 1/2``, exit -6): what a
    # DOS curve in the JSON did on D22.
    processes, files = [], []
    with tempfile.TemporaryDirectory() as scratch:
        try:
            for rank in range(size):
                env = dict(base)
                if size > 1:
                    env.update(DEFUQUMAT_POOLS=str(size), DEFUQUMAT_POOL_RANK=str(rank),
                               DEFUQUMAT_COORDINATOR=f"localhost:{port}",
                               DEFUQUMAT_POOL_TIMEOUT="120")
                out = open(Path(scratch) / f"out{rank}", "w+")
                err = open(Path(scratch) / f"err{rank}", "w+")
                files.append((out, err))
                processes.append(subprocess.Popen(
                    [sys.executable, "-c", script, *map(str, args)], env=env, cwd=REPO,
                    stdout=out, stderr=err, text=True))
            outcomes = []
            for process, (out, err) in zip(processes, files):
                process.wait(timeout=timeout)
                out.seek(0)
                err.seek(0)
                outcomes.append((process.returncode, out.read(), err.read()))
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
            for out, err in files:
                out.close()
                err.close()
    return outcomes


def _run_pools(script: str, size: int, *args, timeout: float = 300.0,
               env_extra: dict | None = None) -> list[dict]:
    """Run ``script`` as ``size`` pools; each rank's last stdout line is JSON."""
    results = []
    for code, out, err in _start_pools(script, size, *args, timeout=timeout,
                                       env_extra=env_extra):
        assert code == 0, err[-2000:]
        results.append(json.loads(out.strip().splitlines()[-1]))
    return results


COMMUNICATOR_SCRIPT = textwrap.dedent("""
    import hashlib, json
    import numpy as np
    import defuqumat
    from defuqumat.parallel import current_pools
    p = current_pools()
    r = p.rank
    real = np.full((2, 3), r + 1.0)
    cplx = np.full((4,), (r + 1.0) + 1j * (r + 1.0))
    reduced = p.allreduce_sum((real, (), None, (cplx,)))
    local = np.full((1, 3 if r == 0 else 2, 5), float(r))
    gathered = p.gather_k(local, 5)
    told = p.broadcast_scalar(10.0 + r)
    flag = p.broadcast_flag(r == 0)
    digest = hashlib.sha256(np.asarray(reduced[0]).tobytes()
                            + np.asarray(reduced[3][0]).tobytes()).hexdigest()
    print(json.dumps({"rank": r, "real": np.asarray(reduced[0]).tolist(),
                      "cplx": [complex(z).real for z in np.asarray(reduced[3][0])],
                      "cplx_im": [complex(z).imag for z in np.asarray(reduced[3][0])],
                      "empty": reduced[1] == (), "none": reduced[2] is None,
                      "gathered": gathered[0, :, 0].tolist(), "told": told,
                      "flag": flag, "digest": digest}))
""")


@pytest.mark.slow
def test_the_facade_refuses_what_is_not_pool_aware(monkeypatch):
    """Every ``get_*`` outside ``POOL_AWARE`` refuses under pools, by name."""
    import inspect

    import defuqumat.parallel as parallel
    from defuqumat.calculator import POOL_AWARE, Calculator

    guarded = {name for name, method in vars(Calculator).items()
               if name.startswith("get_") and inspect.isfunction(method)
               and hasattr(method, "__wrapped__")}
    getters = {name for name, method in vars(Calculator).items()
               if name.startswith("get_") and inspect.isfunction(method)}
    assert guarded == getters - POOL_AWARE
    assert POOL_AWARE <= getters
    monkeypatch.setattr(parallel, "_CURRENT", Pools(_FakeCommunicator(2, 0)))
    assert {"get_bands", "get_nscf", "get_dos"} <= POOL_AWARE
    for name in ("get_pdos", "get_dielectric_tensor", "get_polarization"):
        with pytest.raises(NotImplementedError, match=f"{name} is not available"):
            getattr(Calculator, name)(object())


def test_the_writers_refuse_under_pools_and_write_on_one(monkeypatch):
    """``write_qe_save`` and ``write_elk_state`` refuse under pools (audit 2026-11-20 #36, #42).

    Neither writer has a rank check, so under ``DEFUQUMAT_POOLS`` every rank
    truncated and rewrote the same files at once. The io writers are stood in
    by recorders, so the test sees whether they are reached; with one pool they
    still are, with the arguments passed through.
    """
    from types import SimpleNamespace

    import defuqumat.io.elk_allelectron as elk_allelectron
    import defuqumat.io.qe_density as qe_density
    import defuqumat.parallel as parallel
    from defuqumat.calculator import Calculator

    calls = []
    monkeypatch.setattr(qe_density, "write_qe_save",
                        lambda *args, **kwargs: calls.append(("qe", args)))
    monkeypatch.setattr(elk_allelectron, "write_elk_state_from",
                        lambda *args, **kwargs: calls.append(("elk", args)))
    stand_in = SimpleNamespace(calculation="calculation")
    state = object()

    monkeypatch.setattr(parallel, "_CURRENT", Pools(_FakeCommunicator(2, 0)))
    with pytest.raises(NotImplementedError, match="write_qe_save is not available"):
        Calculator.write_qe_save(stand_in, "out/pwscf.save", result=state)
    with pytest.raises(NotImplementedError, match="write_elk_state is not available"):
        Calculator.write_elk_state(stand_in, "elk/", "elk/", result=state)
    assert calls == []

    monkeypatch.setattr(parallel, "_CURRENT", Pools(SerialCommunicator()))
    Calculator.write_qe_save(stand_in, "out/pwscf.save", result=state)
    Calculator.write_elk_state(stand_in, "elk/", "elk/", result=state)
    assert calls == [("qe", ("out/pwscf.save", state, "calculation")),
                     ("elk", ("elk/", state, "calculation", "elk/"))]


@pytest.mark.slow
def test_collectives_over_two_processes():
    results = _run_pools(COMMUNICATOR_SCRIPT, 2)
    for result in results:
        assert np.allclose(result["real"], 3.0)
        assert np.allclose(result["cplx"], 3.0) and np.allclose(result["cplx_im"], 3.0)
        assert result["empty"] and result["none"]
        # rank 0 owns rows 0-2 (value 0), rank 1 rows 3-4 (value 1)
        assert result["gathered"] == [0.0, 0.0, 0.0, 1.0, 1.0]
        assert result["told"] == 10.0 and result["flag"] is True
    # Every rank holds the same bits of the reduced sum.
    assert results[0]["digest"] == results[1]["digest"]


SCF_SCRIPT = textwrap.dedent("""
    import json, sys, tempfile, warnings
    warnings.simplefilter("ignore")
    from pathlib import Path
    import numpy as np
    import defuqumat
    from defuqumat.parallel import Pools, current_pools
    from defuqumat.io.pwin import read_pw_input
    from defuqumat.pseudo import read_upf
    from defuqumat.scf.driver import run_scf
    from defuqumat.system import build_system
    text, drop_reduce = sys.argv[1], sys.argv[2] == "1"
    iterations = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    if drop_reduce:
        Pools.allreduce_sum = lambda self, tree: tree
    with tempfile.NamedTemporaryFile("w", suffix=".in", delete=False) as f:
        f.write(text)
    system = build_system(read_pw_input(Path(f.name)))
    pseudos = tuple(read_upf(Path("tests/data/pseudo") / s.pseudo_file)
                    for s in system.structure.species)
    result = run_scf(system, pseudos, conv_thr=1e-12 if iterations == 100 else 1e-16,
                     max_iterations=iterations)
    forces = stress = None
    if len(sys.argv) > 4 and sys.argv[4] == "forces":
        from defuqumat.forces import compute_forces
        from defuqumat.scf.driver import Calculation
        from defuqumat.stress import compute_stress
        calculation = Calculation(system, pseudos)
        result = run_scf(system, pseudos, conv_thr=1e-12, calculation=calculation)
        forces = np.asarray(compute_forces(calculation, result).forces).tolist()
        stress = np.asarray(compute_stress(calculation, result).tensor).tolist()
    print(json.dumps({"rank": current_pools().rank, "energy": float(result.total_energy),
                      "forces": forces, "stress": stress,
                      "iterations": result.iterations,
                      "eigenvalues": np.asarray(result.eigenvalues).ravel().tolist(),
                      "store": type(result.wavefunctions).__name__}))
""")


@pytest.fixture(scope="module")
def serial_silicon():
    return _run_pools(SCF_SCRIPT, 1, SILICON_8K, 0)[0]


@pytest.mark.slow
def test_two_pools_reproduce_one(serial_silicon):
    pooled = _run_pools(SCF_SCRIPT, 2, SILICON_8K, 0)
    for result in pooled:
        assert abs(result["energy"] - serial_silicon["energy"]) < 1e-10
        assert result["iterations"] == serial_silicon["iterations"]
        assert np.allclose(result["eigenvalues"], serial_silicon["eigenvalues"], atol=1e-10)
        assert result["store"] == "PoolStore"
    assert pooled[0]["energy"] == pooled[1]["energy"]


@pytest.mark.slow
def test_three_pools_split_unevenly_and_reproduce_one(serial_silicon):
    pooled = _run_pools(SCF_SCRIPT, 3, SILICON_8K, 0)
    for result in pooled:
        assert abs(result["energy"] - serial_silicon["energy"]) < 1e-10


@pytest.mark.slow
def test_the_invariance_test_sees_a_missing_reduction(serial_silicon):
    """The guard: pools that each sum only their own share must fail the test above."""
    broken = _run_pools(SCF_SCRIPT, 2, SILICON_8K, 1)
    assert abs(broken[0]["energy"] - serial_silicon["energy"]) > 1e-3


@pytest.mark.slow
def test_pools_reproduce_one_on_a_noncollinear_magnet():
    """Iron with a noncollinear moment, ultrasoft, smeared, 8 k-points, no symmetry.

    Compared after eight iterations rather than at convergence: the pools do the
    same arithmetic up to the order of the k sums, so a pool defect shows at any
    iteration, and this SCF converges slowly. Measured 1.2e-13 Ry at 1, 2 and 3
    pools. The four-atom cobalt helix with spin-orbit coupling
    (``tests/data/qe/co-helix4-soc.in``) is *not* usable here: its early SCF is
    unstable enough that one pool with a different k-sum order parts by 8.7e-5 Ry
    at iteration 6, so only its first three iterations (3.1e-12 across pools)
    test anything, and it is too slow to converge in a test.
    """
    serial = _run_pools(SCF_SCRIPT, 1, IRON_NONCOLLINEAR_8K, 0, 8)[0]
    pooled = _run_pools(SCF_SCRIPT, 2, IRON_NONCOLLINEAR_8K, 0, 8)
    for result in pooled:
        assert abs(result["energy"] - serial["energy"]) < 1e-10
        assert result["iterations"] == serial["iterations"] == 8


LDOS_SCRIPT = SCF_SCRIPT.replace("max_iterations=iterations)",
                                 "max_iterations=iterations, mixing_mode='ldos')")


@pytest.mark.slow
def test_pools_reproduce_one_under_the_ldos_mixer():
    """``mixing_mode = 'ldos'`` on the noncollinear iron: the LDOS at ``e_F`` comes out
    of each pool's share of the density pass and is all-reduced with it, so a pool
    that dropped or double-counted it would mix differently from the first step.
    One process takes the whole-set pass (``Calculation.density_and_ldos``) and two
    take the streamed one, so this also pins the two passes to each other."""
    assert LDOS_SCRIPT != SCF_SCRIPT
    serial = _run_pools(LDOS_SCRIPT, 1, IRON_NONCOLLINEAR_8K, 0, 8)[0]
    pooled = _run_pools(LDOS_SCRIPT, 2, IRON_NONCOLLINEAR_8K, 0, 8)
    for result in pooled:
        assert abs(result["energy"] - serial["energy"]) < 1e-10
        assert result["iterations"] == serial["iterations"] == 8


NEWTON_SCRIPT = SCF_SCRIPT.replace(
    "max_iterations=iterations)",
    "max_iterations=iterations, scf_solver='newton-krylov',\n"
    "                     scf_solver_options={'forcing': 0.5, 'warmup': 3})",
).replace(
    '"store": type(result.wavefunctions).__name__}',
    '"store": type(result.wavefunctions).__name__,\n'
    '                      "steps": result.solver.steps, "newton": result.solver.iterations,\n'
    '                      "solved": bool(result.solver.converged),\n'
    '                      "accuracy": float(result.solver.accuracy)}',
)

SILICON_SMEARED_8K = SILICON_8K.replace(
    "nosym = .true., noinv = .true.",
    "nosym = .true., noinv = .true.,\n  occupations = 'smearing', smearing = 'mv', degauss = 0.02")

# The augmented cells: ``becsum`` is part of the residual's state vector there,
# and its sum over k is all-reduced with the density's.
SILICON_US_8K = SILICON_8K.replace("ecutwfc = 12.0", "ecutwfc = 20.0, ecutrho = 160.0").replace(
    "Si.pz-vbc.UPF", "Si.pz-n-rrkjus_psl.0.1.UPF")
SILICON_PAW_8K = SILICON_US_8K.replace("Si.pz-n-rrkjus_psl.0.1.UPF", "Si.pz-n-kjpaw_psl.0.1.UPF")


@pytest.mark.slow
@pytest.mark.parametrize("text, sizes", [(SILICON_8K, (2, 3)), (SILICON_SMEARED_8K, (2,)),
                                         (SILICON_US_8K, (2,)), (SILICON_PAW_8K, (2,))],
                         ids=["insulator", "smeared", "ultrasoft", "paw"])
def test_newton_krylov_under_pools_reproduces_one_pool(text, sizes):
    """``scf_solver = 'newton-krylov'`` at 1 pool against 2 and 3 (I53).

    One pool is the whole-set residual (``ScfResidual.step``); several are the
    pooled one, each pool solving its rows and rank 0 running the solver while
    the others serve it (``PooledScfResidual``). The smeared cell is the one
    whose ``F`` needs the gathered eigenvalues, for its Fermi level. The two
    routes start Davidson differently on the first evaluation (QE's random
    guess against the atomic start of ``stream_start``), so the 1-against-N
    figure is the converged energy, not the bits, and the pooled runs
    against each other are compared too. The ultrasoft and PAW cells carry
    ``becsum`` in the state. The guard drops the all-reduce: a Newton solve on
    each pool's own share must not pass.
    """
    assert NEWTON_SCRIPT != SCF_SCRIPT
    serial = _run_pools(NEWTON_SCRIPT, 1, text, 0, timeout=900)[0]
    assert serial["solved"] and serial["store"] != "PoolStore"
    runs = {}
    for size in sizes:
        pooled = _run_pools(NEWTON_SCRIPT, size, text, 0, timeout=900)
        runs[size] = pooled
        print(f"pools={size}: dE = {pooled[0]['energy'] - serial['energy']:.3e} Ry, "
              f"F evaluations {pooled[0]['steps']} against {serial['steps']}, "
              f"newton {pooled[0]['newton']} against {serial['newton']}")
        for result in pooled:
            assert result["solved"] and result["store"] == "PoolStore"
            assert abs(result["energy"] - serial["energy"]) < 1e-10
            assert result["energy"] == pooled[0]["energy"]
            # The count of F evaluations is what tells a right pooled F from one
            # whose reduce is missing inside the evaluation alone: there the
            # mixing tail still lands on the energy and Newton does not solve.
            assert result["steps"] == pooled[0]["steps"] == serial["steps"]
    if len(sizes) > 1:
        a, b = (runs[size][0] for size in sizes[:2])
        assert abs(a["energy"] - b["energy"]) < 1e-10
    if text is SILICON_8K:
        broken = _start_pools(NEWTON_SCRIPT, 2, text, 1, timeout=900)
        energies = [json.loads(out.strip().splitlines()[-1])["energy"]
                    for code, out, _ in broken if code == 0 and out.strip()]
        # Both broken ranks must finish, or the check below passes on nothing.
        assert len(energies) == 2, [err[-2000:] for _, _, err in broken]
        assert all(abs(e - serial["energy"]) > 1e-3 for e in energies)


TETRAHEDRA_8K = SILICON_8K.replace(
    "nosym = .true., noinv = .true.",
    "nosym = .true., noinv = .true., occupations = 'tetrahedra'")


@pytest.mark.slow
def test_a_pooled_newton_run_refuses_tetrahedra_on_every_rank():
    """Tetrahedra with ``scf_solver = 'newton-krylov'`` at 2 pools (I53).

    Before the refusal moved ahead of the protocol, this input hung both ranks
    until the heartbeat (exit -6 after 315 s on D22) and rank 0 never printed
    the reason; now every rank raises the same error at once.
    """
    outcomes = _start_pools(NEWTON_SCRIPT, 2, TETRAHEDRA_8K, 0, timeout=200)
    for code, _, err in outcomes:
        assert code == 1, err[-2000:]
        assert "occupations='tetrahedra' has no pooled form" in err


SILICON_DISPLACED_8K = SILICON_8K.replace(" Si 0.25 0.25 0.25", " Si 0.27 0.25 0.24")


@pytest.mark.slow
def test_pooled_forces_and_stress_reproduce_one_pool():
    """One pool takes the single-pass gradient; two walk their rows and reduce.

    Two routes that share nothing but the energy expression, which agreed to
    every printed digit when measured: forces to 1e-12 Ry/bohr, stress to 1e-10.
    """
    serial = _run_pools(SCF_SCRIPT, 1, SILICON_DISPLACED_8K, 0, 100, "forces")[0]
    pooled = _run_pools(SCF_SCRIPT, 2, SILICON_DISPLACED_8K, 0, 100, "forces")
    assert np.abs(np.asarray(serial["forces"])).max() > 1e-2, "a force worth testing"
    for result in pooled:
        assert np.allclose(result["forces"], serial["forces"], atol=1e-10)
        assert np.allclose(result["stress"], serial["stress"], atol=1e-9)


FIXED_DENSITY_SCRIPT = textwrap.dedent("""
    import json, sys, warnings
    warnings.simplefilter("ignore")
    import numpy as np
    import defuqumat
    from defuqumat import Calculator
    from defuqumat.parallel import Pools, current_pools
    from defuqumat.scf.driver import _k_costs
    from defuqumat.system.kpoints import KPoints
    calculator = Calculator.from_text(sys.argv[1], "tests/data/pseudo", announce=False)
    calculator.get_scf(conv_thr=1e-12)
    if sys.argv[2] == "1":
        # The defect the check has to see: a gather that forgets the layout
        # puts each pool's rows back as contiguous blocks. Set after the SCF,
        # whose own gather of the eigenvalues it would break as well.
        original = Pools.gather_k
        def forgetful(self, local, nk, axis=1, rows=None, layout=None):
            return original(self, local, nk, axis=axis)
        Pools.gather_k = forgetful
    path = KPoints.band_path([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, 0.0, 0.5]],
                             [4, 2, 1], calculator.system.cell, crystal=True)
    bands = calculator.get_bands(kpoints=path, nbnd=8)
    nscf = calculator.get_nscf(nbnd=8)
    dos = calculator.get_dos(grid=(3, 3, 3), nbnd=8)
    states = calculator.dos_states
    pools = current_pools()
    layout = [r.tolist() for r in pools.layout(
        path.nk, costs=_k_costs(calculator.calculation.at_kpoints(path)))]
    # A sibling that is not pool-aware must still refuse under real pools.
    refused = None
    if pools.size > 1:
        try:
            calculator.get_pdos(grid=(2, 2, 2))
        except NotImplementedError as error:
            refused = str(error)
    print(json.dumps({"rank": pools.rank, "layout": layout, "refused": refused,
                      "bands": np.asarray(bands.eigenvalues).tolist(),
                      "nscf": np.asarray(nscf.eigenvalues).tolist(),
                      "nscf_homo": float(nscf.homo),
                      "dos_eigenvalues": np.asarray(states.eigenvalues).tolist(),
                      "dos_nk": int(states.kpoints.nk),
                      "dos_homo": float(states.homo), "dos_lumo": float(states.lumo),
                      "energies": np.asarray(dos.energies).tolist(),
                      "dos": np.asarray(dos.dos).tolist()}))
""")


@pytest.fixture(scope="module")
def serial_fixed_density():
    return _run_pools(FIXED_DENSITY_SCRIPT, 1, SILICON_8K, 0, timeout=900)[0]


@pytest.mark.slow
@pytest.mark.parametrize("size", [2, 3])
def test_pooled_bands_nscf_and_dos_reproduce_one_pool(serial_fixed_density, size):
    """``get_bands``, ``get_nscf`` and ``get_dos`` under pools against one pool.

    Each pool solves its own rows of the fixed-density set and the eigenvalues
    are gathered, so the pool count must not be visible beyond round-off: the
    7-point path, the SCF's own 8 points and a 27-point ``nosym`` DOS grid,
    then the HOMO, the LUMO and the DOS curve built on the gathered set.
    """
    serial = serial_fixed_density
    pooled = _run_pools(FIXED_DENSITY_SCRIPT, size, SILICON_8K, 0, timeout=900)
    for result in pooled:
        spread = {key: float(np.abs(np.subtract(result[key], serial[key])).max())
                  for key in ("bands", "nscf", "dos_eigenvalues", "energies", "dos")}
        print(f"pools {size} rank {result['rank']}: {spread}")
        for key in ("bands", "nscf", "dos_eigenvalues", "energies"):
            assert spread[key] < 1e-10, (key, spread)
        # The curve is a sum of Gaussians of width DeltaE, whose slope turns a
        # round-off in an eigenvalue into a far larger one in the value, so it
        # is held relative to its peak.
        assert spread["dos"] < 1e-10 * np.abs(serial["dos"]).max(), spread
        assert result["dos_nk"] == serial["dos_nk"] == 27
        for key in ("nscf_homo", "dos_homo", "dos_lumo"):
            assert abs(result[key] - serial[key]) < 1e-10, key
        assert "get_pdos is not available" in result["refused"]
    assert pooled[0]["bands"] == pooled[-1]["bands"]


@pytest.mark.slow
def test_the_pooled_bands_check_sees_a_misplaced_gather(serial_fixed_density):
    """The guard: at three pools the longest-first layout is not contiguous blocks
    (the Gamma point counts twice), so a gather that drops the layout puts rows
    at the wrong k-points, and the comparison above must see it."""
    broken = _run_pools(FIXED_DENSITY_SCRIPT, 3, SILICON_8K, 1, timeout=900)[0]
    blocks = [list(r) for r in Pools(_FakeCommunicator(3, 0)).layout(7)]
    assert broken["layout"] != blocks
    assert np.abs(np.asarray(broken["bands"]) - np.asarray(serial_fixed_density["bands"])).max() > 1e-3


RELAX_SCRIPT = textwrap.dedent("""
    import json, sys, tempfile, warnings
    warnings.simplefilter("ignore")
    from pathlib import Path
    import numpy as np
    import defuqumat
    from defuqumat import Calculator
    from defuqumat.parallel import current_pools
    import defuqumat.workflows.relax as relax
    # Pools start every step from atomic orbitals; one pool would carry the
    # previous step's states, so it is held to the same start here.
    relax._carries_states = lambda scf_options, pools: False
    with tempfile.NamedTemporaryFile("w", suffix=".in", delete=False) as f:
        f.write(sys.argv[1])
    calculator = Calculator.from_file(f.name, pseudo_dir="tests/data/pseudo")
    result = calculator.get_relax(conv_thr=1e-10)
    print(json.dumps({"rank": current_pools().rank,
                      "energies": [s.total_energy for s in result.steps],
                      "positions": np.asarray(result.steps[-1].positions).tolist(),
                      "converged": bool(result.converged)}))
""")


@pytest.mark.slow
def test_a_pooled_relaxation_takes_the_same_steps():
    """Rank 0's energy and forces drive every pool's optimizer.

    Measured: four ionic steps both ways, the energies equal to 1e-10 Ry and
    the final positions to 1e-8 bohr.

    **Both arms start every step from atomic orbitals.** A one-pool relaxation
    hands each step the previous step's states (``relax._carries_states``) and a
    pooled one does not, so with the default the two follow different
    trajectories inside the run's thresholds: on 2026-10-04 the step counts and
    the energies still agreed to 1e-9 Ry and the final positions did not to
    1e-7 bohr. The script switches the carry off in both, which leaves the
    pools' own start unchanged.
    """
    serial = _run_pools(RELAX_SCRIPT, 1, SILICON_DISPLACED_8K, timeout=900)[0]
    pooled = _run_pools(RELAX_SCRIPT, 2, SILICON_DISPLACED_8K, timeout=900)
    for result in pooled:
        assert result["converged"] and len(result["energies"]) == len(serial["energies"])
        assert np.allclose(result["energies"], serial["energies"], atol=1e-9)
        assert np.allclose(result["positions"], serial["positions"], atol=1e-7)


@pytest.mark.slow
def test_gloo_can_be_routed_through_a_named_interface():
    """``DEFUQUMAT_POOL_INTERFACE`` reaches gloo; a name the machine lacks fails at start.

    On Triton the hostname resolves to ``eth0`` and gloo ran at about 100 MB/s
    between nodes; the interface is how ``ib0`` is chosen instead. A wrong name
    must stop the run at start-up rather than fall back silently.
    """
    for result in _run_pools(COMMUNICATOR_SCRIPT, 2,
                             env_extra={"DEFUQUMAT_POOL_INTERFACE": "lo"}):
        assert np.allclose(result["real"], 3.0)
    outcomes = _start_pools(COMMUNICATOR_SCRIPT, 2, timeout=120,
                            env_extra={"DEFUQUMAT_POOL_INTERFACE": "nosuchif0"})
    for code, _, err in outcomes:
        assert code != 0 and "nosuchif0" in err


DEAD_POOL_SCRIPT = textwrap.dedent("""
    import os, time
    import numpy as np
    import defuqumat
    from defuqumat.parallel import current_pools
    p = current_pools()
    for step in range(20):
        if p.rank == p.size - 1 and step == 3:
            os._exit(3)
        p.allreduce_sum(np.ones(8))
    print('{"survived": true}')
""")


@pytest.mark.slow
def test_a_dead_pool_takes_the_others_down_within_the_heartbeat():
    """One pool leaving must end the run, not hang it.

    Measured: the survivors block in their all-reduce until the coordination
    service misses the dead rank's heartbeat and aborts them, 23 s after the
    death at a 20 s heartbeat. A hang would show here as the harness's timeout.
    """
    import time

    start = time.perf_counter()
    outcomes = _start_pools(DEAD_POOL_SCRIPT, 3, timeout=150,
                            env_extra={"DEFUQUMAT_POOL_HEARTBEAT": "15"})
    elapsed = time.perf_counter() - start
    assert outcomes[-1][0] == 3
    for code, out, _ in outcomes[:-1]:
        assert code != 0 and "survived" not in out
    assert elapsed < 120


SPIRAL_SCRIPT = SCF_SCRIPT.replace(
    "text, drop_reduce = sys.argv[1], sys.argv[2] == \"1\"",
    "text, drop_reduce = Path(sys.argv[1]).read_text(), sys.argv[2] == \"1\"")


@pytest.mark.slow
@pytest.mark.parametrize("name, iterations", [("h-chain-spiral.in", 6),
                                              ("o-chain-spiral-us.in", 5)])
def test_pools_reproduce_one_on_a_spin_spiral(name, iterations):
    """A spiral's k row carries two basis rows, and the pools need nothing more.

    The up component lives at ``k + q/2`` and the down at ``k - q/2``, each on
    its own sphere, and the streamed passes hand the kernels global k rows that
    the spiral's Hamiltonian, ``becsum`` and density map to both. Measured at a
    fixed iteration count: 5e-15 Ry at 1, 2 and 3 pools on the hydrogen chain,
    7e-14 at 1 and 2 on the ultrasoft oxygen chain, whose augmentation charge is
    the table displaced by ``q``. The dropped reduction must move the energy.
    """
    path = str(REPO / "tests" / "data" / "qe" / name)
    serial = _run_pools(SPIRAL_SCRIPT, 1, path, 0, iterations, timeout=900)[0]
    pooled = _run_pools(SPIRAL_SCRIPT, 2, path, 0, iterations, timeout=900)
    for result in pooled:
        assert abs(result["energy"] - serial["energy"]) < 1e-10
        assert result["store"] == "PoolStore"
    if name.startswith("h-chain"):
        broken = _run_pools(SPIRAL_SCRIPT, 2, path, 1, iterations, timeout=900)
        assert abs(broken[0]["energy"] - serial["energy"]) > 1e-4


SPIRAL_FORCE_SCRIPT = textwrap.dedent("""
    import json, sys, warnings
    warnings.simplefilter("ignore")
    import numpy as np
    import defuqumat
    from defuqumat.forces import compute_forces
    from defuqumat.io.pwin import parse_pw_input
    from defuqumat.parallel import current_pools
    from defuqumat.pseudo import read_upf
    from defuqumat.scf import Calculation, run_scf
    from defuqumat.scf import driver
    from defuqumat.stress import compute_stress
    from defuqumat.system import build_system
    from pathlib import Path
    text, wrong = sys.argv[1], sys.argv[2] == "1"
    if wrong:
        # The pools' at_rows takes the up rows for both spinor components.
        original_at_rows = driver.Calculation.at_rows
        original_basis_rows = driver.Calculation.basis_rows
        def up_for_down(self, rows):
            rows = np.asarray(rows)
            return np.concatenate([rows, rows])
        def at_rows(self, rows):
            driver.Calculation.basis_rows = up_for_down
            try:
                return original_at_rows(self, rows)
            finally:
                driver.Calculation.basis_rows = original_basis_rows
        driver.Calculation.at_rows = at_rows
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(Path("tests/data/pseudo") / s.pseudo_file)
                    for s in system.structure.species)
    calculation = Calculation(system, pseudos)
    result = run_scf(system, pseudos, calculation=calculation, max_iterations=5,
                     conv_thr=1e-16)
    print(json.dumps({"rank": current_pools().rank,
                      "store": type(result.wavefunctions).__name__,
                      "energy": float(result.total_energy),
                      "forces": np.asarray(compute_forces(calculation, result).forces).tolist(),
                      "stress": np.asarray(compute_stress(calculation, result).tensor).tolist()}))
""")


@pytest.mark.slow
def test_pooled_spiral_forces_and_stress_reproduce_one_process():
    """Two pools walk a spiral's rows through ``at_rows``; one process takes the single pass.

    The hydrogen chain with two atoms a cell and ``U = 4`` eV (no projectors, so
    the Hubbard term and the two spheres are what is checked), five SCF
    iterations on both sides. Measured 2026-11-27
    (``notes/incompat/spiral-at-rows.md``): 9.9e-17 Ry/bohr on forces of 2.0e-2
    and 5.9e-18 Ry/bohr^3 on stresses of 2.6e-4; with the up rows taken for both
    components the pools miss by 4.3e-2 and 7.6e-4.
    """
    text = (REPO / "tests" / "data" / "qe" / "h2-chain-spiral.in").read_text()
    text += "HUBBARD {atomic}\nU H-1s 4.0\n"
    serial = _run_pools(SPIRAL_FORCE_SCRIPT, 1, text, 0, timeout=900)[0]
    pooled = _run_pools(SPIRAL_FORCE_SCRIPT, 2, text, 0, timeout=900)
    assert np.abs(np.asarray(serial["forces"])).min() > 1e-3, "a force worth testing"
    for result in pooled:
        assert result["store"] == "PoolStore"
        assert np.allclose(result["forces"], serial["forces"], rtol=0, atol=1e-13)
        assert np.allclose(result["stress"], serial["stress"], rtol=0, atol=1e-14)
    broken = _run_pools(SPIRAL_FORCE_SCRIPT, 2, text, 1, timeout=900)
    assert np.abs(np.asarray(broken[0]["forces"]) - serial["forces"]).max() > 1e-3


CONTINUE_SCRIPT = textwrap.dedent("""
    import json, sys, tempfile, warnings
    warnings.simplefilter("ignore")
    from pathlib import Path
    import defuqumat
    from defuqumat.parallel import Pools, SerialCommunicator, current_pools
    from defuqumat.io.pwin import read_pw_input
    from defuqumat.pseudo import read_upf
    from defuqumat.scf.driver import Calculation, run_scf
    from defuqumat.system import build_system
    with tempfile.NamedTemporaryFile("w", suffix=".in", delete=False) as f:
        f.write(sys.argv[1])
    system = build_system(read_pw_input(Path(f.name)))
    pseudos = tuple(read_upf(Path("tests/data/pseudo") / s.pseudo_file)
                    for s in system.structure.species)
    calculation = Calculation(system, pseudos)
    first = run_scf(system, pseudos, calculation=calculation, conv_thr=1e-12)
    again = run_scf(system, pseudos, calculation=calculation, conv_thr=1e-12,
                    starting_from=first)
    serial = run_scf(system, pseudos, calculation=calculation, conv_thr=1e-12,
                     pools=Pools(SerialCommunicator()))
    from_serial = run_scf(system, pseudos, calculation=calculation, conv_thr=1e-12,
                          starting_from=serial)
    print(json.dumps({"rank": current_pools().rank,
                      "first": float(first.total_energy), "first_it": first.iterations,
                      "again": float(again.total_energy), "again_it": again.iterations,
                      "serial": float(serial.total_energy),
                      "from_serial": float(from_serial.total_energy),
                      "from_serial_it": from_serial.iterations,
                      "seed_store": type(first.wavefunctions).__name__,
                      "serial_store": type(serial.wavefunctions).__name__}))
""")


@pytest.mark.slow
def test_a_pooled_run_continues_from_a_pooled_or_a_whole_set_seed():
    """Both seeds a pool can meet: its own rows, and a whole set sliced to them.

    A continuation from a converged state must land on the same energy in one
    or two iterations; restarting from the atomic orbitals instead (what a span
    dropped for the wrong k count does, behind a warning) takes the full count.
    """
    for result in _run_pools(CONTINUE_SCRIPT, 2, SILICON_8K, timeout=900):
        assert result["seed_store"] == "PoolStore" and result["serial_store"] != "PoolStore"
        assert abs(result["again"] - result["first"]) < 1e-10
        assert abs(result["from_serial"] - result["serial"]) < 1e-10
        assert abs(result["serial"] - result["first"]) < 1e-10
        assert result["again_it"] <= 2 and result["from_serial_it"] <= 2
        assert result["first_it"] > 4


def test_a_span_from_another_pool_layout_is_refused_by_name():
    """A pool's span holding other rows must not be read by position."""
    from defuqumat.io.pwin import read_pw_input
    from defuqumat.pseudo import read_upf
    from defuqumat.scf.driver import Calculation
    from defuqumat.system import build_system

    with tempfile.NamedTemporaryFile("w", suffix=".in", delete=False) as handle:
        handle.write(SILICON_8K)
    system = build_system(read_pw_input(Path(handle.name)))
    pseudos = tuple(read_upf(REPO / "tests" / "data" / "pseudo" / s.pseudo_file)
                    for s in system.structure.species)
    calculation = Calculation(system, pseudos)
    hamiltonians = calculation.hamiltonian(
        calculation.potential(calculation.starting_density()).v_scf)
    npwx = calculation.basis.npwx
    span = PoolStore(np.ones((1, 2, 4, npwx), complex), [0, 1], nk=8)
    taken = calculation.starting_wavefunctions(hamiltonians, 4, span=span, rows=[1])
    assert np.shape(taken)[1] == 1
    with pytest.raises(NotImplementedError, match="different k-point pool layout"):
        calculation.starting_wavefunctions(hamiltonians, 4, span=span, rows=[2, 3])



class _ThreadCommunicator:
    """``size`` pools as threads of one process, meeting at a barrier per all-gather."""

    def __init__(self, size, rank, board, barrier):
        self.size, self.rank, self.board, self.barrier = size, rank, board, barrier
        self.calls = 0

    def allgather(self, array):
        self.calls += 1
        self.board[self.rank] = np.asarray(array).copy()
        self.barrier.wait()
        gathered = np.stack([self.board[pool] for pool in range(self.size)])
        self.barrier.wait()
        return gathered


def _redistribute_in_threads(stores, layout):
    import threading

    size = len(stores)
    board, barrier = [None] * size, threading.Barrier(size)
    results, errors, calls = [None] * size, [None] * size, [0] * size

    def work(rank):
        communicator = _ThreadCommunicator(size, rank, board, barrier)
        try:
            results[rank] = Pools(communicator).redistribute(stores[rank], layout)
        except Exception as error:  # noqa: BLE001 - reported per rank below
            errors[rank] = error
        calls[rank] = communicator.calls

    threads = [threading.Thread(target=work, args=(rank,)) for rank in range(size)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    return results, errors, calls


def test_a_seed_moves_between_pool_layouts_row_for_row():
    """``Pools.redistribute`` (I68): every pool ends with exactly its new rows.

    A seed held as contiguous blocks over three pools, moved into the
    longest-first layout of uneven costs, must hold each global row's bits at
    the row's new position; a layout every pool already covers must move
    nothing past the two small gathers; and a row no pool holds is refused on
    every pool, not on the one that needs it only.
    """
    from defuqumat.parallel import balance

    size, nk = 3, 8
    rng = np.random.default_rng(7)
    whole = rng.normal(size=(2, nk, 3, 5)) + 1j * rng.normal(size=(2, nk, 3, 5))
    blocks = [Pools(_FakeCommunicator(size, rank)).rows(nk) for rank in range(size)]
    stores = [PoolStore(whole[:, rows], rows, nk) for rows in blocks]
    layout = balance(np.array([2.0, 1, 1, 1, 1, 1, 3, 1]), size)
    assert any(set(a) != set(b) for a, b in zip(layout, blocks))
    results, errors, calls = _redistribute_in_threads(stores, layout)
    assert errors == [None] * size
    for rank, moved in enumerate(results):
        assert isinstance(moved, PoolStore) and moved.nk == nk
        assert np.array_equal(moved.rows, layout[rank])
        assert moved.array.dtype == whole.dtype
        assert np.array_equal(moved.array, whole[:, layout[rank]])
    assert calls[0] > 2

    # Already in place, held in another order: re-indexed, no rows sent.
    shuffled = [PoolStore(whole[:, rows[::-1]], rows[::-1], nk) for rows in layout]
    results, errors, calls = _redistribute_in_threads(shuffled, layout)
    assert errors == [None] * size and calls == [2] * size
    for rank, moved in enumerate(results):
        assert np.array_equal(moved.array, whole[:, layout[rank]])

    # Row 7 held by nobody: every pool refuses by name.
    partial = [PoolStore(whole[:, rows[rows != 7]], rows[rows != 7], nk)
               for rows in blocks]
    results, errors, calls = _redistribute_in_threads(partial, layout)
    assert all(isinstance(e, NotImplementedError) and "[7]" in str(e) for e in errors)


CONTINUE_LAYOUT_SCRIPT = textwrap.dedent("""
    import json, os, sys, tempfile, warnings
    warnings.simplefilter("ignore")
    from pathlib import Path
    import defuqumat
    from defuqumat.parallel import current_pools
    from defuqumat.io.pwin import read_pw_input
    from defuqumat.pseudo import read_upf
    from defuqumat.scf.driver import Calculation, run_scf
    from defuqumat.system import build_system
    with tempfile.NamedTemporaryFile("w", suffix=".in", delete=False) as f:
        f.write(sys.argv[1])
    system = build_system(read_pw_input(Path(f.name)))
    pseudos = tuple(read_upf(Path("tests/data/pseudo") / s.pseudo_file)
                    for s in system.structure.species)
    os.environ["DEFUQUMAT_POOL_BALANCE"] = "blocks"
    calculation = Calculation(system, pseudos)
    first = run_scf(system, pseudos, calculation=calculation, conv_thr=1e-12)
    os.environ.pop("DEFUQUMAT_POOL_BALANCE")
    again = run_scf(system, pseudos, calculation=calculation, conv_thr=1e-12,
                    starting_from=first)
    print(json.dumps({"rank": current_pools().rank,
                      "first_rows": first.wavefunctions.rows.tolist(),
                      "again_rows": again.wavefunctions.rows.tolist(),
                      "first": float(first.total_energy), "first_it": first.iterations,
                      "again": float(again.total_energy), "again_it": again.iterations}))
""")


@pytest.mark.slow
def test_a_pooled_run_continues_from_a_seed_held_under_another_layout():
    """I68: a seed held as contiguous blocks, continued under the longest-first shares.

    The two layouts must differ on some pool (else the test proves nothing),
    and the continuation must land on the seed's energy in one or two
    iterations, the bar of the same-layout continuation above; before
    ``Pools.redistribute`` this run refused with "a different k-point pool
    layout".
    """
    for result in _run_pools(CONTINUE_LAYOUT_SCRIPT, 2, SILICON_8K, timeout=900):
        assert result["first_rows"] != result["again_rows"]
        assert abs(result["again"] - result["first"]) < 1e-10
        assert result["again_it"] <= 2 and result["first_it"] > 4

CHECKPOINT_SCRIPT = textwrap.dedent("""
    import json, sys, tempfile, warnings
    warnings.simplefilter("ignore")
    from pathlib import Path
    import defuqumat
    from defuqumat.parallel import current_pools
    from defuqumat.io.pwin import read_pw_input
    from defuqumat.pseudo import read_upf
    from defuqumat.scf.driver import run_scf
    from defuqumat.system import build_system
    text, directory, mode = sys.argv[1], sys.argv[2], sys.argv[3]
    with tempfile.NamedTemporaryFile("w", suffix=".in", delete=False) as f:
        f.write(text)
    system = build_system(read_pw_input(Path(f.name)))
    pseudos = tuple(read_upf(Path("tests/data/pseudo") / s.pseudo_file)
                    for s in system.structure.species)
    if mode == "resume-drop":
        # What a span dropped for the wrong k count does: the density and the
        # mixer come back and the states restart from the atomic orbitals.
        import defuqumat.scf.continuation as continuation
        continuation.promote_wavefunctions = lambda result, calculation: None
    options = {"whole": {}, "stop": {"max_iterations": 4, "checkpoint_dir": directory,
                                     "checkpoint_every": 2},
               "resume": {"checkpoint_dir": directory},
               "resume-drop": {"checkpoint_dir": directory}}[mode]
    result = run_scf(system, pseudos, conv_thr=1e-12, **options)
    print(json.dumps({"rank": current_pools().rank, "energy": float(result.total_energy),
                      "iterations": result.iterations, "converged": bool(result.converged),
                      "history": [(h["iteration"], h["total_energy"])
                                  for h in result.history],
                      "files": sorted(p.name for p in Path(directory).glob("*"))}))
""")


@pytest.mark.slow
def test_a_pooled_checkpoint_resumes_at_any_pool_count(tmp_path):
    """Written by two pools, resumed by two, by three and by one process.

    The resumed run must converge in the same total number of iterations as the
    uninterrupted one and to the same energy, which is the serial restart test's
    bar (``test_scf_restart.py``); a store that came back with the wrong rows or
    from the atomic orbitals would cost iterations. Only one iteration's rows
    files may be left beside the state file, and only after it is written.
    """
    import shutil

    whole = _run_pools(CHECKPOINT_SCRIPT, 2, SILICON_8K, tmp_path / "unused", "whole",
                       timeout=900)[0]
    stopped_dir = tmp_path / "stopped"
    stopped = _run_pools(CHECKPOINT_SCRIPT, 2, SILICON_8K, stopped_dir, "stop",
                         timeout=900)[0]
    assert not stopped["converged"] and stopped["iterations"] == 4
    rows_files = [name for name in stopped["files"] if ".rows" in name]
    assert len(rows_files) == 2 and all(".it000004." in name for name in rows_files)
    assert "scf_iteration.npz" in stopped["files"] and "scf_mixer.npz" in stopped["files"]
    energies = dict(whole["history"])
    for size in (2, 3, 1):
        directory = tmp_path / f"resume{size}"
        shutil.copytree(stopped_dir, directory)
        for result in _run_pools(CHECKPOINT_SCRIPT, size, SILICON_8K, directory,
                                 "resume", timeout=900):
            assert result["converged"]
            assert result["iterations"] == whole["iterations"], size
            assert abs(result["energy"] - whole["energy"]) < 1e-10, size
            # It resumed rather than restarted: ``iterations`` is absolute, so a
            # fresh start would pass the two lines above. The first iteration
            # back is iteration 5, and it is the uninterrupted run's iteration 5
            # to round-off, which it can only be if the states came back too.
            first, energy = result["history"][0]
            assert first == 5 and len(result["history"]) == whole["iterations"] - 4
            assert abs(energy - energies[5]) < 1e-11, (size, energy - energies[5])
    # The witness fires: states dropped behind the restored density leave
    # iteration 5 somewhere else.
    directory = tmp_path / "dropped"
    shutil.copytree(stopped_dir, directory)
    dropped = _run_pools(CHECKPOINT_SCRIPT, 2, SILICON_8K, directory, "resume-drop",
                         timeout=900)[0]
    assert abs(dict(dropped["history"])[5] - energies[5]) > 1e-9
    # A rows file missing is refused by name, not a store with a hole.
    directory = tmp_path / "holed"
    shutil.copytree(stopped_dir, directory)
    next(directory.glob("*.rows*.npz")).unlink()
    for code, _, err in _start_pools(CHECKPOINT_SCRIPT, 2, SILICON_8K, directory,
                                     "resume", timeout=900):
        assert code != 0 and "could not be read by every k-point pool" in err
    assert any("no rows file of that iteration holds" in err
               for _, _, err in _start_pools(CHECKPOINT_SCRIPT, 2, SILICON_8K, directory,
                                             "resume", timeout=900))


RELAX_CHECKPOINT_SCRIPT = textwrap.dedent("""
    import json, sys, tempfile, warnings
    warnings.simplefilter("ignore")
    from pathlib import Path
    import numpy as np
    import defuqumat
    from defuqumat.io.pwin import read_pw_input
    from defuqumat.parallel import current_pools
    from defuqumat.pseudo import read_upf
    from defuqumat.system import build_system
    from defuqumat.workflows.relax import run_relax
    text, directory, nstep = sys.argv[1], sys.argv[2], int(sys.argv[3])
    with tempfile.NamedTemporaryFile("w", suffix=".in", delete=False) as f:
        f.write(text)
    system = build_system(read_pw_input(Path(f.name)))
    pseudos = tuple(read_upf(Path("tests/data/pseudo") / s.pseudo_file)
                    for s in system.structure.species)
    result = run_relax(system, pseudos, nstep=nstep, conv_thr=1e-10,
                       checkpoint_dir=None if directory == "-" else directory)
    print(json.dumps({"rank": current_pools().rank, "steps": len(result.steps),
                      "converged": bool(result.converged),
                      "energy": float(result.scf.total_energy),
                      "positions": np.asarray(result.system.structure.positions).tolist(),
                      "files": sorted(p.name for p in Path(directory).glob("*"))
                               if directory != "-" else []}))
""")


@pytest.mark.slow
def test_a_pooled_relaxation_checkpoint_resumes_where_it_stopped(tmp_path):
    """Rank 0 writes the step, the optimizer and a state without the states.

    The serial test's bar: stopping at step 2 and resuming costs the same total
    number of ionic steps as not stopping, which only holds if the optimizer's
    history crossed the file, and the resumed geometry and energy are the
    uninterrupted run's.
    """
    whole = _run_pools(RELAX_CHECKPOINT_SCRIPT, 2, SILICON_DISPLACED_8K, "-", 20,
                       timeout=1500)[0]
    stopped = _run_pools(RELAX_CHECKPOINT_SCRIPT, 2, SILICON_DISPLACED_8K,
                         tmp_path, 2, timeout=1500)[0]
    assert not stopped["converged"] and stopped["steps"] == 2
    assert set(stopped["files"]) == {"scf_state.npz", "optimizer.npz", "relax_step.json"}
    resumed = _run_pools(RELAX_CHECKPOINT_SCRIPT, 2, SILICON_DISPLACED_8K,
                         tmp_path, 20, timeout=1500)
    for result in resumed:
        assert whole["converged"] and result["converged"]
        assert stopped["steps"] + result["steps"] == whole["steps"]
        assert abs(result["energy"] - whole["energy"]) < 1e-9
        assert np.allclose(result["positions"], whole["positions"], atol=1e-5)


SIGTERM_SCRIPT = textwrap.dedent("""
    import json, os, signal, sys, tempfile, warnings
    warnings.simplefilter("ignore")
    from pathlib import Path
    import defuqumat
    from defuqumat.parallel import current_pools
    from defuqumat.io.pwin import read_pw_input
    from defuqumat.pseudo import read_upf
    from defuqumat.scf.driver import Calculation, run_scf
    from defuqumat.system import build_system
    text, directory, victim = sys.argv[1], sys.argv[2], int(sys.argv[3])
    SIGNAL_AT, PAUSE = 5, 0.1
    with tempfile.NamedTemporaryFile("w", suffix=".in", delete=False) as f:
        f.write(text)
    system = build_system(read_pw_input(Path(f.name)))
    pseudos = tuple(read_upf(Path("tests/data/pseudo") / s.pseudo_file)
                    for s in system.structure.species)
    calculation = Calculation(system, pseudos)
    run_scf(system, pseudos, calculation=calculation, max_iterations=2, verbose=False)
    pools = current_pools()
    # The victim sends the notice from inside its fifth poll of the loop, and
    # every pool pauses PAUSE seconds at each poll. The agreed stop is set by
    # wall time, not by steps: unpaused on D22-0161 it landed 0.15 to 1.0 s
    # after a notice at the fifth poll, 8 to 44 iterations in ten runs, while
    # the whole 63-iteration SCF takes 1.5 s once compiled, so a notice from a
    # 1 s timer (the test as first written) converged first in one run of
    # three. With the pause, ten runs stopped at 4 to 11 iterations and the
    # unsignalled SCF took 7.8 s to its 63.
    import time
    import defuqumat.scf.driver as driver
    from defuqumat.parallel import poll_stop
    polls = []
    def poll_and_signal():
        polls.append(None)
        if pools.rank == victim and len(polls) == SIGNAL_AT:
            os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(PAUSE)
        return poll_stop()
    driver.poll_stop = poll_and_signal
    # With a checkpoint the stop is CheckpointedOnSignal on every pool (step 3c
    # of the memory plan), raised after the write; a run that converged returns.
    from defuqumat.scf.checkpoint import CheckpointedOnSignal
    try:
        result = run_scf(system, pseudos, calculation=calculation, conv_thr=1e-30,
                         max_iterations=400, checkpoint_dir=directory,
                         checkpoint_every=1000, verbose=False)
        iterations, converged = result.iterations, bool(result.converged)
    except CheckpointedOnSignal as stop:
        iterations, converged = stop.iterations, False
    print(json.dumps({"rank": pools.rank, "iterations": iterations,
                      "converged": converged,
                      "files": sorted(p.name for p in Path(directory).glob("*"))}))
""")


@pytest.mark.slow
@pytest.mark.parametrize("victim", [0, 1])
def test_a_sigterm_stops_every_pool_at_the_same_iteration(tmp_path, victim):
    """JAX's preemption service catches the signal; the pools agree where to stop.

    Whichever pool is signalled, every pool leaves the loop at the same
    iteration, long before its iteration budget, exits cleanly and leaves the
    checkpoint of that iteration, which is what a Slurm ``--signal=TERM@`` lead
    buys a job at its wall clock.

    **``not converged`` is the witness, and it was checked to fire.** Unsignalled,
    this SCF converges at iteration 63 even at ``conv_thr = 1e-30``, because its
    residual reaches exactly zero; with the poll disabled the signalled pools did
    the same, 63 iterations and converged, so a pool that ignored the notice
    fails here.
    """
    results = _run_pools(SIGTERM_SCRIPT, 2, SILICON_8K, tmp_path, victim, timeout=600)
    assert results[0]["iterations"] == results[1]["iterations"] < 400
    for result in results:
        assert not result["converged"]
        stamp = f".it{result['iterations']:06d}."
        assert "scf_iteration.npz" in result["files"]
        assert sum(stamp in name for name in result["files"]) == 2


IRON_FSM_8K = (REPO / "tests" / "data" / "qe" / "fe-fsm.in").read_text()
IRON_FSM_8K = IRON_FSM_8K[: IRON_FSM_8K.upper().index("K_POINTS")] \
    + "K_POINTS automatic\n 2 2 2 0 0 0\n"

FIELD_SCRIPT = SCF_SCRIPT.replace(
    'print(json.dumps({"rank": current_pools().rank, "energy": float(result.total_energy),',
    'print(json.dumps({"rank": current_pools().rank, "energy": float(result.total_energy),\n'
    '                  "field": np.asarray(result.magnetic_field.uniform).tolist(),\n'
    '                  "moment": float(result.magnetization),')


@pytest.mark.slow
def test_pools_reproduce_one_under_a_fixed_spin_moment_constraint():
    """Iron driven to 2 Bohr magnetons by Elk's feedback, at 8 k-points.

    ``fsm_update = 'elk'`` steps the field after every iteration from the output
    density, which each pool finishes itself; rank 0's field is everyone's after
    the step. After eight iterations the energy, the moment and the driven field
    must be one pool's, and identical on both pools.
    """
    serial = _run_pools(FIELD_SCRIPT, 1, IRON_FSM_8K, 0, 8, timeout=900)[0]
    pooled = _run_pools(FIELD_SCRIPT, 2, IRON_FSM_8K, 0, 8, timeout=900)
    assert np.abs(serial["field"]).max() > 1e-4, "a field that was driven"
    for result in pooled:
        assert abs(result["energy"] - serial["energy"]) < 1e-10
        assert abs(result["moment"] - serial["moment"]) < 1e-9
        assert np.allclose(result["field"], serial["field"], atol=1e-10)
    assert pooled[0]["field"] == pooled[1]["field"]


ROTATE_SCRIPT = textwrap.dedent("""
    import json, sys, tempfile, warnings
    warnings.simplefilter("ignore")
    from pathlib import Path
    import numpy as np
    import defuqumat
    from defuqumat.parallel import current_pools
    from defuqumat.io.pwin import read_pw_input
    from defuqumat.pseudo import read_upf
    from defuqumat.scf.driver import run_scf
    from defuqumat.system import build_system
    text, iterations, turn = sys.argv[1], int(sys.argv[2]), sys.argv[3] == "1"
    start = float(sys.argv[4])
    with tempfile.NamedTemporaryFile("w", suffix=".in", delete=False) as f:
        f.write(text)
    system = build_system(read_pw_input(Path(f.name)))
    pseudos = tuple(read_upf(Path("tests/data/pseudo") / s.pseudo_file)
                    for s in system.structure.species)
    result = run_scf(system, pseudos, conv_thr=1e-16, max_iterations=iterations,
                     rotate_moments=turn, rotation_start=start, verbose=False)
    print(json.dumps({"rank": current_pools().rank,
                      "energy": float(result.total_energy),
                      "moment": list(map(float, result.magnetization_vector)),
                      "torque": (None if result.orientation_torque is None
                                 else list(map(float, result.orientation_torque)))}))
""")

COBALT_OBLIQUE = (REPO / "tests" / "data" / "qe" / "co-tetragonal-relaxed-mae.in").read_text(
    ).replace("angle1(1) = 0.0, angle2(1) = 0.0,", "angle1(1) = 45.0, angle2(1) = 0.0,")

# The PAW anisotropy cell at 45 degrees, at a cutoff and a mesh a test can
# afford. It is far from converged in a few iterations, so the stepper is told
# to start at once (``rotation_start = 1``): the turn of the PAW states, and the
# ``becsum`` and density rebuilt from them, are what this case is for.
NICKEL_PAW_OBLIQUE = (REPO / "tests" / "data" / "qe" / "ni-tetragonal-relaxed-mae-paw.in"
                      ).read_text().replace(
    "angle1(1) = 0.0, angle2(1) = 0.0,", "angle1(1) = 45.0, angle2(1) = 0.0,").replace(
    "ecutwfc = 75.0, ecutrho = 480.0,", "ecutwfc = 45.0, ecutrho = 360.0,").replace(
    "3 3 2 0 0 0", "2 2 2 0 0 0")


@pytest.mark.slow
@pytest.mark.parametrize("text, iterations, start", [(COBALT_OBLIQUE, 10, 1e-5),
                                                     (NICKEL_PAW_OBLIQUE, 5, 1.0)],
                         ids=["ultrasoft-cobalt", "paw-nickel"])
def test_pools_reproduce_one_when_the_moments_are_turned(text, iterations, start):
    """``rotate_moments``: the torque is rank 0's, the turns are each pool's rows.

    The stepper keeps a quasi-Newton history of the torques it is handed and
    turns the states and, on PAW, rebuilds ``becsum`` and the density from the
    turned states, all of which are per k-point work reduced across the pools.
    After a fixed number of iterations with the moments turned, one pool and two
    must agree; a run that does not turn must land somewhere else, which is what
    shows the stepper acted.
    """
    serial = _run_pools(ROTATE_SCRIPT, 1, text, iterations, 1, start, timeout=1500)[0]
    still = _run_pools(ROTATE_SCRIPT, 1, text, iterations, 0, start, timeout=1500)[0]
    assert abs(serial["energy"] - still["energy"]) > 1e-8
    pooled = _run_pools(ROTATE_SCRIPT, 2, text, iterations, 1, start, timeout=1500)
    for result in pooled:
        # Relative, at 1e-11: the total is a sum of terms of order 1e3 Ry, and
        # the reduction order is not the same with two pools. Measured on the
        # PAW nickel case under the rho_ddot fit (P146): energy 1.04e-9 Ry
        # (2.3e-12 relative) while the moment agrees to 1.4e-12 and the torque
        # to 5.6e-12, so the states are the same and the total's round-off is
        # what moved; the cobalt case reads 4.4e-12.
        assert abs(result["energy"] - serial["energy"]) < 1e-11 * abs(serial["energy"])
        assert np.allclose(result["moment"], serial["moment"], atol=1e-9)
        assert np.allclose(result["torque"], serial["torque"], atol=1e-10)


def test_the_balanced_assignment_covers_every_row_once_and_evens_the_load():
    """Longest first: the Gamma point, counted twice, takes fewer others."""
    from defuqumat.parallel import balance

    costs = np.array([2.0] + [1.0] * 7)
    sets = balance(costs, 3)
    assert np.array_equal(np.sort(np.concatenate(sets)), np.arange(8))
    assert [len(s) for s in sets] == [2, 3, 3] and 0 in sets[0]
    loads = [costs[s].sum() for s in sets]
    assert max(loads) - min(loads) <= 1.0
    # Equal costs and a pool count that divides: equal shares, like the blocks.
    assert [len(s) for s in balance(np.ones(12), 4)] == [3, 3, 3, 3]
    # Every pool computes every pool's rows from the same numbers.
    pools = [Pools(_FakeCommunicator(3, rank)) for rank in range(3)]
    assert all(np.array_equal(p.rows(8, costs=costs), sets[p.rank]) for p in pools)


class _ReplayCommunicator:
    """One rank of an in-process pool layout, for the gather's count and placement.

    The first pass records what each rank hands to each ``allgather`` (and
    returns copies of its own, which is all a call whose payload does not
    depend on the answer needs); the second returns, for call ``i``, every
    rank's ``i``-th payload stacked in rank order, which is what the transport
    does.
    """

    def __init__(self, size, rank, recorded=None):
        self.size, self.rank, self.recorded, self.handed = size, rank, recorded, []

    def allgather(self, array):
        array = np.asarray(array)
        call = len(self.handed)
        self.handed.append(array)
        if self.recorded is None:
            return np.stack([array] * self.size)
        return np.stack([self.recorded[pool][call] for pool in range(self.size)])


def test_the_eigenvalue_gather_is_one_all_gather_with_the_layout_known():
    """``OPEN.md`` Part XXIII item 26: every pool knows every pool's rows, so the
    eigenvalues, the step counts and the unsettled counts cross in one all-gather
    of their bytes, where each used to take three (shares, data, positions)."""
    from defuqumat.parallel import balance

    size, nk = 3, 7
    costs = np.array([2.0, 1.0, 1.0, 1.0, 3.0, 1.0, 1.0])
    layout = balance(costs, size)
    rng = np.random.default_rng(3)
    whole = (rng.normal(size=(2, nk, 4)),
             rng.integers(0, 50, size=(2, nk)).astype(np.int32),
             rng.integers(0, 3, size=(2, nk)))
    local = [tuple(array[:, rows] for array in whole) for rows in layout]

    recorders = [_ReplayCommunicator(size, rank) for rank in range(size)]
    for rank in range(size):
        Pools(recorders[rank]).gather_k(local[rank], nk, layout=layout)
    recorded = [r.handed for r in recorders]
    for rank in range(size):
        replay = _ReplayCommunicator(size, rank, recorded)
        pools = Pools(replay)
        assert np.array_equal(pools.layout(nk, costs=costs)[rank], layout[rank])
        gathered = pools.gather_k(local[rank], nk, layout=layout)
        assert len(replay.handed) == 1
        for got, expected in zip(gathered, whole):
            assert got.dtype == expected.dtype and np.array_equal(got, expected)
    # One array without a layout or rows: the contiguous blocks, still one call.
    blocks = [Pools(_FakeCommunicator(size, rank)).rows(nk) for rank in range(size)]
    recorders = [_ReplayCommunicator(size, rank) for rank in range(size)]
    for rank in range(size):
        Pools(recorders[rank]).gather_k(whole[0][:, blocks[rank]], nk)
    replay = _ReplayCommunicator(size, 1, [r.handed for r in recorders])
    assert np.array_equal(Pools(replay).gather_k(whole[0][:, blocks[1]], nk), whole[0])
    assert len(replay.handed) == 1


GATHER_ROWS_SCRIPT = textwrap.dedent("""
    import json
    import numpy as np
    import defuqumat
    from defuqumat.parallel import balance, current_pools
    p = current_pools()
    rows = balance(np.array([3.0, 1.0, 1.0, 2.0, 1.0]), p.size)[p.rank]
    local = np.asarray(rows, float)[None, :, None] * np.ones((1, 1, 2))
    whole = p.gather_k(local, 5, rows=rows)
    print(json.dumps({"rank": p.rank, "rows": rows.tolist(),
                      "whole": whole[0, :, 0].tolist()}))
""")


@pytest.mark.slow
def test_the_gather_scatters_any_rows_into_global_order():
    for result in _run_pools(GATHER_ROWS_SCRIPT, 2):
        assert result["whole"] == [0.0, 1.0, 2.0, 3.0, 4.0]


# ------------------------------------------- mixing_mode = 'robust' under pools

#: ``mixing_mode = 'robust'`` with its ladder forced (``notes/incompat/I76.md``).
#: ``hamiltonian`` and ``ldos`` shorten the ladder to that rung and declare a stall
#: at every kept input, so the rung is taken at iteration 2 and everything the
#: pooled loop broadcasts for the supervisor (the rescaled ``accuracy``, the mixed
#: Hamiltonian, the LDOS flag) is on the path; ``plain`` is the mode as shipped.
#: ``stop`` writes a checkpoint at every iteration and stops after five;
#: ``resume`` continues it; ``resume-nosup`` does so with the supervisor's file
#: removed, the witness that the resume reads it.
ROBUST_SCRIPT = textwrap.dedent("""
    import json, sys, tempfile, warnings
    warnings.simplefilter("ignore")
    from pathlib import Path
    import defuqumat
    import defuqumat.scf.robust as robust
    from defuqumat.parallel import current_pools
    from defuqumat.io.pwin import read_pw_input
    from defuqumat.pseudo import read_upf
    from defuqumat.scf.driver import SCF_SUPERVISOR, run_scf
    from defuqumat.system import build_system
    text, ladder, directory, mode = sys.argv[1:5]
    if ladder != "plain":
        robust.RUNGS = (ladder,)
        robust.Supervisor.stalled = lambda self: True
    with tempfile.NamedTemporaryFile("w", suffix=".in", delete=False) as f:
        f.write(text)
    system = build_system(read_pw_input(Path(f.name)))
    pseudos = tuple(read_upf(Path("tests/data/pseudo") / s.pseudo_file)
                    for s in system.structure.species)
    if mode == "resume-nosup":
        if current_pools().rank == 0:
            (Path(directory) / SCF_SUPERVISOR).unlink()
        current_pools().barrier("nosup")
    options = {"whole": {},
               "stop": {"max_iterations": 5, "checkpoint_dir": directory,
                        "checkpoint_every": 1},
               "resume": {"checkpoint_dir": directory},
               "resume-nosup": {"checkpoint_dir": directory}}[mode]
    options.setdefault("max_iterations", 200)
    result = run_scf(system, pseudos, conv_thr=1e-10, mixing_mode="robust",
                     **options)
    records = [(h["iteration"], h["supervisor"].get("rung"),
                bool(h["supervisor"].get("kept")), h["supervisor"].get("reason"))
               for h in result.history if "supervisor" in h]
    print(json.dumps({"rank": current_pools().rank, "energy": float(result.total_energy),
                      "iterations": result.iterations, "converged": bool(result.converged),
                      "history": [(h["iteration"], h["total_energy"])
                                  for h in result.history],
                      "records": records,
                      "files": sorted(p.name for p in Path(directory).glob("*"))}))
""")

#: ``SILICON_8K`` smeared, so the LDOS rung applies (the LDOS at ``e_F`` of an
#: insulator is about zero, so this checks that every pool sums what rank 0's
#: preconditioner asks for, not the preconditioner's physics).
SILICON_8K_SMEARED = SILICON_8K.replace(
    "nosym = .true., noinv = .true.",
    "nosym = .true., noinv = .true., nbnd = 8,\n"
    "  occupations = 'smearing', smearing = 'gaussian', degauss = 0.02")


#: fcc aluminium (``tests/data/qe/al-tetrahedra.in``) under a Gaussian smearing on
#: a 2x2x2 grid: a metal, so the LDOS preconditioner is not the identity and a
#: resume that came back without it would read differently.
ALUMINIUM_8K = """\
&control
  calculation = 'scf'
/
&system
  ibrav = 2, celldm(1) = 7.50, nat = 1, ntyp = 1, ecutwfc = 15.0,
  nosym = .true., noinv = .true.,
  occupations = 'smearing', smearing = 'gaussian', degauss = 0.05
/
&electrons
/
ATOMIC_SPECIES
 Al 26.98 Al.pz-vbc.UPF
ATOMIC_POSITIONS alat
 Al 0.00 0.00 0.00
K_POINTS automatic
 2 2 2 0 0 0
"""


def _same_robust_run(a, b, energy=1e-10):
    assert a["converged"] and b["converged"]
    assert a["iterations"] == b["iterations"]
    assert abs(a["energy"] - b["energy"]) < energy
    assert [r[1:] for r in a["records"]] == [r[1:] for r in b["records"]]


@pytest.mark.slow
@pytest.mark.parametrize("ladder,text", [("hamiltonian", SILICON_8K),
                                         ("ldos", SILICON_8K_SMEARED),
                                         ("ldos", ALUMINIUM_8K),
                                         ("plain", SILICON_8K)])
def test_two_pools_take_the_robust_modes_decisions_of_one(ladder, text, tmp_path):
    """I76: rank 0 judges, the others are told; the run is the one-pool run.

    Same iterations, the same energy to 1e-10 Ry and the same sequence of rungs
    and kept or rejected trials, read off rank 0's ``history``. A pool that
    missed the LDOS flag would leave a collective the others are in, and one
    that missed the bottom rung's Hamiltonian would diagonalise another one.
    """
    serial = _run_pools(ROBUST_SCRIPT, 1, text, ladder, tmp_path, "whole",
                        timeout=900)[0]
    pooled = _run_pools(ROBUST_SCRIPT, 2, text, ladder, tmp_path, "whole",
                        timeout=900)
    if ladder != "plain":
        assert ladder in {r[1] for r in serial["records"]}
    _same_robust_run(serial, pooled[0])
    assert pooled[0]["energy"] == pooled[1]["energy"]


@pytest.mark.slow
@pytest.mark.parametrize("ladder,size", [("hamiltonian", 1), ("plain", 1),
                                         ("hamiltonian", 2), ("ldos", 1)])
def test_a_robust_checkpoint_resumes_where_it_stopped(ladder, size, tmp_path):
    """I76: the supervisor crosses the file, so a resume is the uninterrupted run.

    Stopped at iteration 5, which on the forced ladder is inside the bottom
    rung's line search (``damping`` and ``hamiltonian_in`` are in the file), and
    resumed: the same total iteration count, energy and decisions, and the first
    iteration back is the uninterrupted run's to round-off. The witness, on the
    forced ladder: the same resume with the supervisor's file removed reads
    differently.
    """
    import shutil

    # On the LDOS rung the resume must install the preconditioner again.
    text = ALUMINIUM_8K if ladder == "ldos" else SILICON_8K
    whole = _run_pools(ROBUST_SCRIPT, size, text, ladder, tmp_path / "w",
                       "whole", timeout=900)[0]
    stopped_dir = tmp_path / "stopped"
    stopped = _run_pools(ROBUST_SCRIPT, size, text, ladder, stopped_dir,
                         "stop", timeout=900)[0]
    assert not stopped["converged"] and stopped["iterations"] == 5
    assert "scf_supervisor.npz" in stopped["files"]
    directory = tmp_path / "resume"
    shutil.copytree(stopped_dir, directory)
    resumed = _run_pools(ROBUST_SCRIPT, size, text, ladder, directory,
                         "resume", timeout=900)[0]
    _same_robust_run(whole, {**resumed,
                             "records": stopped["records"] + resumed["records"]})
    first, energy = resumed["history"][0]
    assert first == 6 and abs(energy - dict(whole["history"])[6]) < 1e-11
    if ladder == "plain":
        return
    directory = tmp_path / "nosup"
    shutil.copytree(stopped_dir, directory)
    blind = _run_pools(ROBUST_SCRIPT, size, text, ladder, directory,
                       "resume-nosup", timeout=900)[0]
    assert ([r[1:] for r in stopped["records"] + blind["records"]]
            != [r[1:] for r in whole["records"]])
