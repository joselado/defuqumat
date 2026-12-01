"""Only the run that wrote a checkpoint resumes it (Phase 3 step 3a).

``plans/memory-management.md`` Phase 3, review findings 1 and 7, ``OPEN.md``
Part XXXII item 7 (a). The shape fingerprint of ``load_state`` let a directory
named at two runs resume the other run's state wherever the shapes agreed, and
for a magnet the start decides which solution is reached. The checkpoint now
carries a run fingerprint, compared on the resume branch of ``run_scf`` before
anything is loaded; a mismatch warns and starts fresh (``"fresh"``, the default)
or raises (``"raise"``).

Every mismatch test has its control on the same directory, the same input
resuming at the next iteration, so a check that never fires cannot pass here
(the trap "a check whose null result cannot be told from a pass"). The policy
is set through the environment variable rather than the keyword, so that the
mismatch tests fail on master by resuming, not by a ``TypeError``.

The cell is the hydrogen atom of ``test_scf_restart.py`` (one atom, one
k-point, 25 Ry), and the spiral is the hydrogen chain of
``test_spiral_transport.py``.
"""

import os
import signal
import subprocess
import sys
import textwrap
import time
import warnings
from pathlib import Path

import numpy as np
import pytest

from defuqumat.calculator import Calculator
from defuqumat.scf.driver import SCF_CHECKPOINT, SCF_MIXER, run_scf

pytestmark = pytest.mark.unit

#: ``checkpoint.MISMATCH_ENV``, spelled out so this file imports on master.
ENV = "DEFUQUMAT_CHECKPOINT_MISMATCH"
DATA = Path(__file__).resolve().parents[1] / "data"
ATOM = (DATA / "qe" / "h-atom-lsda.in").read_text()
CHAIN = (DATA / "qe" / "h-chain-spiral.in").read_text()


@pytest.fixture(autouse=True)
def _no_policy_from_the_shell(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)


def _calc(text, pseudo_dir):
    return Calculator.from_text(text, pseudo_dir=pseudo_dir, announce=False)


def _run(calc, out, **options):
    options.setdefault("conv_thr", 1.0e-8)
    options.setdefault("checkpoint_every", 1)
    return run_scf(calc.system, calc.pseudos, checkpoint_dir=out,
                   verbose=False, **options)


def _quiet(calc, out, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _run(calc, out, **options)


VARIANTS = {
    "starting_magnetization": ("starting_magnetization(1) = 0.6",
                               "starting_magnetization(1) = 0.3"),
    "structure": (" H 0.0 0.0 0.0", " H 0.05 0.0 0.0"),
}


@pytest.mark.parametrize("key", sorted(VARIANTS))
def test_another_run_in_the_same_directory_is_not_resumed(key, pseudo_dir, tmp_path,
                                                          monkeypatch):
    """One starting moment or one position changed: no resume, under either policy.

    The control first: the same input resumes at iteration 4 from the three of
    the first run. Then the changed input under ``"raise"`` stops naming the
    key and leaves the file alone, and under ``"fresh"`` warns naming it and
    starts at iteration 1, which a resume never does.
    """
    out = tmp_path / "ck"
    base = _calc(ATOM, pseudo_dir)
    old, new = VARIANTS[key]
    assert old in ATOM
    changed = _calc(ATOM.replace(old, new), pseudo_dir)

    first = _quiet(base, out, max_iterations=3)
    assert not first.converged and first.iterations == 3
    control = _quiet(base, out, max_iterations=1)
    assert control.history[0]["iteration"] == 4, "the control did not resume"

    monkeypatch.setenv(ENV, "raise")
    before = (out / SCF_CHECKPOINT).read_bytes()
    with pytest.raises(ValueError, match=key) as caught:
        _quiet(changed, out, max_iterations=1)
    assert key in getattr(caught.value, "keys", ())
    assert (out / SCF_CHECKPOINT).read_bytes() == before, "a refusal wrote a file"

    monkeypatch.setenv(ENV, "fresh")
    with pytest.warns(UserWarning, match=f"another run: .*{key}"):
        fresh = _run(changed, out, max_iterations=1)
    assert fresh.history[0]["iteration"] == 1 and fresh.iterations == 1


def test_the_keyword_wins_over_the_environment_and_the_default_is_fresh(
        pseudo_dir, tmp_path, monkeypatch):
    """``"fresh"`` is the default; the keyword beats the environment variable."""
    from defuqumat.scf.checkpoint import (DEFAULT_MISMATCH, MISMATCH_ENV,
                                          CheckpointMismatch, resolve_mismatch)

    assert MISMATCH_ENV == ENV and DEFAULT_MISMATCH == "fresh"
    assert resolve_mismatch(None) == "fresh"
    monkeypatch.setenv(ENV, "raise")
    assert resolve_mismatch(None) == "raise"
    assert resolve_mismatch("fresh") == "fresh"
    with pytest.raises(ValueError, match="checkpoint_mismatch"):
        resolve_mismatch("maybe")

    out = tmp_path / "ck"
    _quiet(_calc(ATOM, pseudo_dir), out, max_iterations=2)
    moved = _calc(ATOM.replace(" H 0.0 0.0 0.0", " H 0.05 0.0 0.0"), pseudo_dir)
    with pytest.warns(UserWarning, match="structure"):
        result = _run(moved, out, max_iterations=1, checkpoint_mismatch="fresh")
    assert result.history[0]["iteration"] == 1
    monkeypatch.delenv(ENV)
    with pytest.raises(CheckpointMismatch, match="structure"):
        _quiet(_calc(ATOM, pseudo_dir), out, max_iterations=1,
               checkpoint_mismatch="raise")


def test_the_derived_calculator_of_open_item_7_starts_from_its_own_moments(
        pseudo_dir, tmp_path, monkeypatch):
    """``calc.get_scf(checkpoint_dir=ck)``, then ``calc.with_moments(m)`` on ``ck``.

    The example of ``OPEN.md`` Part XXXII item 7. The child is handed its
    parent's converged state as a seed, and a checkpoint used to win over that
    seed by the shapes alone. Now the child warns, keeps its seed, and starts
    its own count; under ``"raise"`` it stops naming the moments.
    """
    import functools

    import defuqumat.calculator as calculator

    out = tmp_path / "ck"
    calc = _calc(ATOM, pseudo_dir)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parent = calc.get_scf(checkpoint_dir=out, conv_thr=1.0e-8)
        child = calc.with_moments([[0.0, 0.0, -0.3]])
    assert parent.converged and (out / SCF_CHECKPOINT).exists()

    # What the facade hands the driver: the seed is the parent's state, which
    # an atomic start at the child's moment could not be told from by the
    # result alone.
    calls = []
    real = calculator.run_scf

    @functools.wraps(real)
    def recording(system, pseudos, **options):
        calls.append(options)
        return real(system, pseudos, **options)

    monkeypatch.setattr(calculator, "run_scf", recording)

    monkeypatch.setenv(ENV, "raise")
    with pytest.raises(ValueError, match="starting_moments"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            child.get_scf(checkpoint_dir=out, conv_thr=1.0e-8)
    assert not calls, "the refusal came after the driver was entered"
    monkeypatch.setenv(ENV, "fresh")
    with pytest.warns(UserWarning, match="another run: .*starting_moments"):
        result = child.get_scf(checkpoint_dir=out, conv_thr=1.0e-8)
    assert calls[-1]["starting_from"] is parent
    assert calls[-1]["magnetization"] == "seed"
    assert result.history[0]["iteration"] == 1
    # It started from its own moment, against the parent's +0.6 start.
    assert result.magnetization < 0.0 < parent.magnetization


def test_a_spiral_at_another_q_stays_a_transported_seed(pseudo_dir, tmp_path,
                                                        monkeypatch):
    """``q`` changed: no resume, and no refusal either, even under ``"raise"``.

    A checkpoint of another wavevector is the seed P216 carries by the
    transport, with no loop state; ``spiral_q`` is left to it. The control is
    the same ``q``, which resumes. Every other key is still compared at
    another ``q``: a starting moment changed as well stops the run, naming the
    moment and not ``spiral_q``.
    """
    from defuqumat.scf.checkpoint import CheckpointMismatch

    out = tmp_path / "ck"
    chain = CHAIN
    base = _calc(chain, pseudo_dir)
    other = _calc(chain.replace("spiral_q(3) = 0.25", "spiral_q(3) = 0.2"),
                  pseudo_dir)
    _quiet(base, out, max_iterations=1)
    assert _quiet(base, out, max_iterations=1).history[0]["iteration"] == 2

    monkeypatch.setenv(ENV, "raise")
    seeded = _quiet(other, out, max_iterations=1)
    assert seeded.history[0]["iteration"] == 1

    # The directory now holds the q = 0.2 file; q = 0.25 with another moment.
    moved = chain.replace("starting_magnetization(1) = 0.6",
                          "starting_magnetization(1) = 0.3")
    assert moved != chain
    with pytest.raises(CheckpointMismatch) as caught:
        _quiet(_calc(moved, pseudo_dir), out, max_iterations=1)
    assert caught.value.keys == ("starting_magnetization",)


def test_a_tighter_conv_thr_alone_still_resumes(pseudo_dir, tmp_path):
    """``conv_thr`` is out of the fingerprint by design, so a tighter rerun continues."""
    out = tmp_path / "ck"
    calc = _calc(ATOM, pseudo_dir)
    _quiet(calc, out, max_iterations=3, conv_thr=1.0e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        again = _run(calc, out, max_iterations=1, conv_thr=1.0e-10)
    assert again.history[0]["iteration"] == 4


def test_a_converged_run_is_on_disk_and_its_rerun_takes_one_iteration(pseudo_dir,
                                                                       tmp_path):
    """A converged run writes its state, so the same command takes one iteration.

    ``SCFResult.iterations`` is absolute across a resume: it reads the first
    run's count plus one, and ``len(history)`` is this submission's, which is 1.
    The two files carry one pair stamp.
    """
    from defuqumat.scf.checkpoint import checkpoint_meta

    out = tmp_path / "ck"
    calc = _calc(ATOM, pseudo_dir)
    first = _quiet(calc, out, checkpoint_every=1000)
    assert first.converged
    meta = checkpoint_meta(out / SCF_CHECKPOINT)
    assert meta["iterations"] == first.iterations
    assert meta["converged"] is True and meta["conv_thr"] == 1.0e-8
    assert meta["pair"] == checkpoint_meta(out / SCF_MIXER)["pair"]

    again = _quiet(calc, out, checkpoint_every=1000)
    assert again.converged
    assert len(again.history) == 1
    assert again.iterations == first.iterations + 1
    assert again.total_energy == pytest.approx(first.total_energy, abs=1.0e-9)


def _strip(path, *keys):
    """Rewrite a state file as the code before this change wrote it."""
    import json

    with np.load(path, allow_pickle=False) as handle:
        payload = {name: np.asarray(handle[name]) for name in handle.files}
    meta = json.loads(bytes(payload["__meta__"]).decode("utf-8"))
    for key in keys:
        meta.pop(key, None)
    payload["__meta__"] = np.frombuffer(json.dumps(meta).encode("utf-8"),
                                        dtype=np.uint8)
    scratch = path.with_name("old.npz")
    np.savez(scratch, **payload)
    scratch.replace(path)


def test_an_old_file_resumes_in_a_named_directory_and_not_when_required(
        pseudo_dir, tmp_path, monkeypatch):
    """A file without the run fingerprint: today's rule, unless the flag says never."""
    from defuqumat.scf.checkpoint import CheckpointMismatch

    calc = _calc(ATOM, pseudo_dir)
    out = tmp_path / "ck"
    _quiet(calc, out, max_iterations=2)
    _strip(out / SCF_CHECKPOINT, "run_fingerprint", "pair")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        resumed = _run(calc, out, max_iterations=1)
    assert resumed.history[0]["iteration"] == 3

    _strip(out / SCF_CHECKPOINT, "run_fingerprint", "pair")
    with pytest.raises(CheckpointMismatch) as caught:
        _quiet(calc, out, max_iterations=1, checkpoint_requires_fingerprint=True,
               checkpoint_mismatch="raise")
    assert caught.value.keys == ("run_fingerprint",)
    with pytest.warns(UserWarning, match="before the run fingerprint existed"):
        fresh = _run(calc, out, max_iterations=1,
                     checkpoint_requires_fingerprint=True)
    assert fresh.history[0]["iteration"] == 1


def test_a_history_of_another_pair_is_dropped_and_the_state_resumes(pseudo_dir,
                                                                    tmp_path):
    """A kill between the two moves of one write: a new state beside an old history.

    Made by hand: the history of the write before is put back beside the state
    of the last one. The resume reads the stamps, drops the history with the
    warning of an unreadable one, and continues from the state.
    """
    out = tmp_path / "ck"
    calc = _calc(ATOM, pseudo_dir)
    _quiet(calc, out, max_iterations=2)
    older = (out / SCF_MIXER).read_bytes()
    _quiet(calc, out, max_iterations=1)
    (out / SCF_MIXER).write_bytes(older)
    with pytest.warns(RuntimeWarning, match="not the history of the state beside it"):
        resumed = _run(calc, out, max_iterations=1)
    assert resumed.history[0]["iteration"] == 4


CHILD = textwrap.dedent("""
    import sys, warnings
    warnings.simplefilter("ignore")
    from defuqumat.calculator import Calculator
    from defuqumat.scf.driver import run_scf
    calc = Calculator.from_file(sys.argv[1], pseudo_dir=sys.argv[2], announce=False)
    # conv_thr out of reach and a large cap: only the kill ends this run.
    run_scf(calc.system, calc.pseudos, conv_thr=1.0e-30, max_iterations=10000,
            checkpoint_dir=sys.argv[3], checkpoint_every=1, verbose=False)
""")


def test_the_same_command_after_a_sigkill_resumes(pseudo_dir, tmp_path):
    """A process killed with SIGKILL after its first write, and the same command again."""
    from defuqumat.scf.checkpoint import checkpoint_meta

    out = tmp_path / "ck"
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ, PYTHONPATH=str(root), JAX_PLATFORMS="cpu",
               MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    child = subprocess.Popen(
        [sys.executable, "-c", CHILD, str(DATA / "qe" / "h-atom-lsda.in"),
         str(pseudo_dir), str(out)], env=env, cwd=root,
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        deadline = time.time() + 120.0
        while not ((out / SCF_CHECKPOINT).exists() and (out / SCF_MIXER).exists()):
            assert child.poll() is None, child.stderr.read().decode()[-2000:]
            assert time.time() < deadline, "no checkpoint within 120 s"
            time.sleep(0.05)
        assert child.poll() is None, "the child ended before it was killed"
        child.send_signal(signal.SIGKILL)
        child.wait(timeout=30)
    finally:
        if child.poll() is None:
            child.kill()
    assert child.returncode == -signal.SIGKILL

    written = checkpoint_meta(out / SCF_CHECKPOINT)["iterations"]
    assert written >= 1
    calc = _calc(ATOM, pseudo_dir)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        resumed = _run(calc, out, max_iterations=1, conv_thr=1.0e-30)
    assert resumed.history[0]["iteration"] == written + 1


def test_a_seed_towards_the_other_solution_does_not_resume(pseudo_dir, tmp_path):
    """The hydrogen atom has two solutions, ``m = +1`` and ``m = -1``.

    A converged run at ``+1`` leaves its file. The same system seeded with the
    density of the ``-1`` solution, on the same directory, used to resume and
    return ``+1``, where without the directory it returns ``-1`` (review of
    ``ea0feef1``). The seed is in the fingerprint now. The control is the same
    seeded line twice: a resubmitted line carries the same seed, so it resumes
    and takes one iteration.
    """
    up = _calc(ATOM, pseudo_dir)
    down = _calc(ATOM.replace("starting_magnetization(1) = 0.6",
                              "starting_magnetization(1) = -0.6"), pseudo_dir)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        other = run_scf(down.system, down.pseudos, conv_thr=1.0e-8, verbose=False)
    assert other.magnetization < -0.99

    out = tmp_path / "ck"
    first = _quiet(up, out)
    assert first.converged and first.magnetization > 0.99
    with pytest.warns(UserWarning, match="another run: .*seeds"):
        seeded = _run(up, out, starting_density=other.density)
    assert seeded.history[0]["iteration"] == 1
    assert seeded.magnetization < -0.99

    again = _quiet(up, out, starting_density=other.density)
    assert len(again.history) == 1 and again.magnetization < -0.99


def test_a_converged_robust_run_leaves_no_line_search_behind(pseudo_dir, tmp_path,
                                                             monkeypatch):
    """The bottom rung of ``mixing_mode = 'robust'`` forced, as in
    ``test_the_bottom_rung_alone_converges_silicon``, on ``si-1k.in``.

    A converged run at 1e-5 used to save the supervisor with the Hamiltonian its
    last iteration diagonalised. The tighter rerun at 1e-8 then diagonalised
    the same Hamiltonian again, read eigensolver noise as its residual and
    stopped after one iteration, 2.5e-7 Ry from the reference where a fresh run
    at 1e-8 is 1.5e-9 off (review of ``ea0feef1``). A converged exit now writes
    no supervisor, and the rerun ends at the reference to the precision of its
    threshold.
    """
    from defuqumat.scf import robust
    from defuqumat.scf.driver import SCF_SUPERVISOR
    from defuqumat.scf.robust import Supervisor

    path = Path(__file__).resolve().parents[2] / "benchmarks" / "si-1k.in"

    def calc():
        return Calculator.from_file(str(path), pseudo_dir=pseudo_dir, announce=False)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reference = calc().get_scf(conv_thr=1.0e-11).total_energy
        monkeypatch.setattr(robust, "RUNGS", ("hamiltonian",))
        monkeypatch.setattr(Supervisor, "stalled", lambda self: True)
        out = tmp_path / "ck"
        first = calc().get_scf(mixing_mode="robust", conv_thr=1.0e-5, max_iterations=300,
                               checkpoint_dir=out, checkpoint_every=1000)
        assert first.converged
        assert not (out / SCF_SUPERVISOR).exists()
        rerun = calc().get_scf(mixing_mode="robust", conv_thr=1.0e-8, max_iterations=300,
                               checkpoint_dir=out, checkpoint_every=1000)
    assert rerun.converged and rerun.history[0]["iteration"] == first.iterations + 1
    assert abs(rerun.total_energy - reference) < 2.0e-8, rerun.total_energy - reference


def test_a_supervisor_of_another_pair_is_not_poured_back(tmp_path, monkeypatch):
    """The supervisor is written after the pair moved, so it carries the stamp.

    The guard on its own: a supervisor file stamped ``a`` and a state stamped
    ``b`` at the same iteration is not used, with the warning; with the same
    stamp it is.
    """
    import defuqumat.scf.driver as driver

    saved = {"iteration": 4, "pair": "a", "supervisor": {}, "damping": "kept",
             "hamiltonian_in": None, "mixer_beta": None, "condition_limit": None}
    monkeypatch.setattr("defuqumat.scf.checkpoint.load_supervisor", lambda path: saved)
    (tmp_path / driver.SCF_SUPERVISOR).write_bytes(b"stand-in")
    with pytest.warns(RuntimeWarning, match="written beside another state"):
        assert driver._restore_supervisor(None, None, tmp_path, 4, None, None, None,
                                          False, pair="b") == (None, None)

    class Rung:
        rung = 0
        smeared = False
        ldos = False
        record = {"rung": None}
        scale = 1.0

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert driver._restore_supervisor(Rung(), object(), tmp_path, 4, None, None,
                                          None, False, pair="a") == ("kept", None)


def test_pool_rows_of_another_run_are_not_read(tmp_path):
    """Rows files are named by the iteration only, so each carries the run's tag.

    The pooled tests are slow; this is the check itself, on a stand-in store.
    """
    from defuqumat.parallel import PoolStore
    from defuqumat.scf.checkpoint import _gather_pool_rows, save_pool_rows

    path = tmp_path / SCF_CHECKPOINT
    array = np.arange(2 * 3 * 2 * 4, dtype=float).reshape(1, 2 * 3, 2, 4)[:, :6]
    save_pool_rows(PoolStore(array[:, :3], [0, 1, 2], 6), path, 7, run="mine")
    save_pool_rows(PoolStore(array[:, 3:], [3, 4, 5], 6), path, 7, run="mine")
    whole = _gather_pool_rows(path, 7, 6, None, run="mine")
    np.testing.assert_array_equal(whole, array)
    with pytest.raises(ValueError, match="no rows file of that iteration holds"):
        _gather_pool_rows(path, 7, 6, None, run="another run")
    # A state file without a tag (older) takes the rows of its iteration.
    np.testing.assert_array_equal(_gather_pool_rows(path, 7, 6, None), array)


def test_an_explicit_starting_from_does_not_ask_about_the_directory(
        pseudo_dir, tmp_path, monkeypatch):
    """A derived calculator handed ``starting_from=`` never resumes, so another
    run's file in its directory is neither warned about nor refused."""
    out = tmp_path / "ck"
    calc = _calc(ATOM, pseudo_dir)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parent = calc.get_scf(checkpoint_dir=out, conv_thr=1.0e-8)
        child = calc.with_moments([[0.0, 0.0, -0.3]])
    monkeypatch.setenv(ENV, "raise")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        result = child.get_scf(checkpoint_dir=out, conv_thr=1.0e-8,
                               starting_from=parent, magnetization="seed",
                               max_iterations=1)
    assert result.history[0]["iteration"] == 1


def test_a_digest_does_not_depend_on_the_process():
    """No address and no set order reach a digest; either would make every
    resubmitted job a fresh start under ``"fresh"``, with only a warning."""
    from defuqumat.scf.checkpoint import _canonical, _digest

    with pytest.raises(TypeError, match="address"):
        _canonical(lambda: None)

    class Opaque:
        __slots__ = ()

    with pytest.raises(TypeError, match="address"):
        _canonical(Opaque())
    assert _digest({"b", "a", "c"}) == _digest({"c", "b", "a"})
    assert _digest(-0.0) == _digest(0.0)
    assert _digest(0.1 + 0.2) == _digest(0.3)
    assert _digest(1.0) != _digest(1.0 + 1.0e-9)


def test_every_system_field_is_in_the_fingerprint_or_excluded_by_name(pseudo_dir):
    """A field added to ``System`` is in the run fingerprint unless excluded here.

    What it can catch: a stale name in ``RUN_EXCLUDED`` (a field renamed or
    removed from ``System``), a key dropped by a later edit of
    ``run_fingerprint``, and the derived keys going missing. What it cannot:
    that a field in the fingerprint is digested in a way that moves when it
    should (that is the business of the mismatch tests and of the variant
    check in the record), or that an excluded field is safe to exclude. The
    coverage itself is true by construction, since ``run_fingerprint`` walks
    ``dataclasses.fields(System)``.
    """
    import dataclasses

    from defuqumat.scf.checkpoint import RUN_EXCLUDED, run_fingerprint
    from defuqumat.system.builder import System

    names = {f.name for f in dataclasses.fields(System)}
    assert set(RUN_EXCLUDED) <= names, set(RUN_EXCLUDED) - names
    printed = run_fingerprint(_calc(ATOM, pseudo_dir).calculation)
    assert names - set(RUN_EXCLUDED) <= set(printed)
    assert not set(RUN_EXCLUDED) & set(printed)
    for key in ("datasets", "quantization_axis", "fft_grid", "npol", "nspin_mag",
                "seeds"):
        assert key in printed
    with pytest.raises(TypeError):
        RUN_EXCLUDED["structure"] = "a caller cannot widen the exclusions"
    for key in ("conv_thr", "mixing_beta", "max_iterations", "nbnd"):
        assert key not in printed
