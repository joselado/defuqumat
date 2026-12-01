"""A folder per value for the scans, and a SIGTERM that writes the state (Phase 3 step 3c).

``plans/memory-management.md`` Phase 3, step 3c, and ``OPEN.md`` Part XXXII
item 7 (b). A workflow that runs one SCF per value -- a spiral ``q``, a
direction of the moment, a field -- gives each SCF a folder of its own,
``<root>/scan-<kind>-<digest>/<value>``, the root being the ``checkpoint_dir``
named in the call or, with the automatic switch on, ``./defuqumat-checkpoints``.
The digest holds the whole scan input (the base system, the ordered values,
the warm or cold walk), so a rerun of the same command finds its folder and
resumes the finished points in one iteration each, and another list, order or
walk starts fresh in another. A SIGTERM during an SCF with a checkpoint writes
the state and raises ``CheckpointedOnSignal``.

Every test asserts that the folders exist before it reads an iteration count,
so a feature that did nothing fails here rather than passing on a fresh run.
New names are imported inside the tests, so that at master they fail by what
the run does where they can. Each test runs in its own working directory.

The spiral is the hydrogen chain of ``test_spiral_transport.py`` (one atom), at
16 Ry and two k-points for time; the anisotropy runs on the same chain without
the spiral and without spin-orbit coupling (``require_spin_orbit=False``, the
identity control), which is the cheapest noncollinear cell that takes it; the
SIGTERM cell is the hydrogen atom of ``test_checkpoint_fingerprint.py``. At 12
Ry a converged point of the chain takes two iterations to stop again on a rerun
where at 16 and 25 Ry it takes one, so the cutoff is not lowered further.
"""

import os
import signal
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

import numpy as np
import pytest

from defuqumat.calculator import Calculator
from defuqumat.scf.driver import SCF_CHECKPOINT, SCF_MIXER, run_scf

pytestmark = pytest.mark.unit

AUTO = "DEFUQUMAT_AUTO_CHECKPOINT"
ROOT = "DEFUQUMAT_CHECKPOINT_ROOT"
FOLDER = "defuqumat-checkpoints"
REPO = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parents[1] / "data"
ATOM = (DATA / "qe" / "h-atom-lsda.in").read_text()
#: The chain at 16 Ry and two k-points, for time: what is tested is which state
#: each point starts from, not the spiral.
CHAIN = ((DATA / "qe" / "h-chain-spiral.in").read_text()
         .replace("ecutwfc = 25.0", "ecutwfc = 16.0").replace(" 1 1 4 0 0 0", " 1 1 2 0 0 0"))
assert "ecutwfc = 16.0" in CHAIN and " 1 1 2 0 0 0" in CHAIN
#: The chain without its spiral: a plain noncollinear cell under ``nosym``.
FLAT = CHAIN.replace(
    "    spiral_q(1) = 0.0, spiral_q(2) = 0.0, spiral_q(3) = 0.25\n", "")
Q = np.array([[0.0, 0.0, 0.25], [0.0, 0.0, 0.2], [0.0, 0.0, 0.15]])
CONV = 1.0e-8
#: A converged point resumed takes one more iteration from its output density,
#: so it agrees with the uninterrupted walk to the threshold and not to
#: round-off: 1.3e-8 and 2.3e-8 Ry on the first two points at 25 Ry and
#: ``CONV``, where the killed point, which continues its own path, agreed to
#: 1.1e-16 (2026-12-01).
AGREE = 1.0e-7


@pytest.fixture(autouse=True)
def _in_a_fresh_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(ROOT, raising=False)
    monkeypatch.delenv("DEFUQUMAT_CHECKPOINT_MISMATCH", raising=False)


def _calc(text, pseudo_dir):
    return Calculator.from_text(text, pseudo_dir=pseudo_dir, announce=False)


def _scan(calc, wavevectors, **options):
    from defuqumat.workflows.spiral import run_spiral_scan

    options.setdefault("conv_thr", CONV)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_spiral_scan(calc.system, calc.pseudos, wavevectors,
                               calculation=calc.calculation, keep_results=True,
                               **options)


def _scan_folders(root):
    root = Path(root)
    return sorted(p for p in root.glob("scan-*") if p.is_dir())


def _first_iterations(scan):
    """The absolute iteration each point's SCF started at in this submission."""
    return [int(r.history[0]["iteration"]) for r in scan.results]


class _Killed(Exception):
    pass


def test_a_killed_warm_scan_reruns_only_from_the_killed_point(pseudo_dir, tmp_path,
                                                              monkeypatch):
    """Three points, the third killed after two iterations, and the same command again.

    The kill is injected: the third ``run_scf`` of the scan runs two iterations
    (an unconverged exit, which writes) and then raises. The rerun resumes the
    first two points from their converged states, one iteration each, and the
    third from its write at iteration 2. The energies are the uninterrupted
    walk's. The walk is warm, so the rerun also shows that a point's own state
    wins over the seed carried from the point before.
    """
    import defuqumat.workflows.spiral as spiral
    from defuqumat.scf.checkpoint import checkpoint_meta

    calc = _calc(CHAIN, pseudo_dir)
    whole = _scan(calc, Q, warm_start=True)
    assert all(whole.converged)

    real = spiral.run_scf
    calls = []

    def killed_at_the_third(*args, **options):
        calls.append(None)
        if len(calls) < 3:
            return real(*args, **options)
        real(*args, **{**options, "max_iterations": 2})
        raise _Killed

    monkeypatch.setattr(spiral, "run_scf", killed_at_the_third)
    with pytest.raises(_Killed):
        _scan(calc, Q, warm_start=True, checkpoint_dir="ck")
    monkeypatch.setattr(spiral, "run_scf", real)

    (scan,) = _scan_folders("ck")
    names = ["q_0_0_0.25", "q_0_0_0.2", "q_0_0_0.15"]
    assert sorted(p.name for p in scan.iterdir()) == sorted(names)
    metas = [checkpoint_meta(scan / name / SCF_CHECKPOINT) for name in names]
    assert [m["converged"] for m in metas] == [True, True, False]
    assert metas[2]["iterations"] == 2

    again = _scan(calc, Q, warm_start=True, checkpoint_dir="ck")
    assert _scan_folders("ck") == [scan]
    assert [len(r.history) for r in again.results[:2]] == [1, 1]
    assert _first_iterations(again) == [metas[0]["iterations"] + 1,
                                        metas[1]["iterations"] + 1, 3]
    assert all(again.converged)
    assert np.max(np.abs(again.energies - whole.energies)) < AGREE


def test_another_order_or_walk_takes_another_scan_folder(pseudo_dir, tmp_path):
    """The walk is in the name: another order or ``warm_start`` starts fresh.

    The control is the same command again, which resumes in one iteration a
    point; the guard that the folders exist comes first.
    """
    calc = _calc(CHAIN, pseudo_dir)
    pair = Q[:2]
    first = _scan(calc, pair, warm_start=True, checkpoint_dir="ck")
    assert len(_scan_folders("ck")) == 1

    backwards = _scan(calc, pair[::-1], warm_start=True, checkpoint_dir="ck")
    cold = _scan(calc, pair, warm_start=False, checkpoint_dir="ck")
    assert len(_scan_folders("ck")) == 3
    assert _first_iterations(backwards) == [1, 1]
    assert _first_iterations(cold) == [1, 1]

    again = _scan(calc, pair, warm_start=True, checkpoint_dir="ck")
    assert len(_scan_folders("ck")) == 3
    assert [len(r.history) for r in again.results] == [1, 1]
    assert np.max(np.abs(again.energies - first.energies)) < AGREE


def test_the_automatic_root_gives_the_scan_its_folders(pseudo_dir, tmp_path,
                                                       monkeypatch):
    """With the switch on and no directory: ``./defuqumat-checkpoints/scan-spiral-*/q_*``.

    The rerun resumes each point in one iteration, and another order starts
    fresh in another scan folder. No folder of a plain SCF is written by the
    scan, so a plain SCF of the chain at its own ``q`` does not resume a point.
    """
    monkeypatch.setenv(AUTO, "on")
    calc = _calc(CHAIN, pseudo_dir)
    pair = Q[:2]
    _scan(calc, pair)
    root = tmp_path / FOLDER
    (scan,) = _scan_folders(root)
    assert scan.name.startswith("scan-spiral-")
    assert sorted(p.name for p in scan.iterdir()) == ["q_0_0_0.2", "q_0_0_0.25"]
    assert all((p / SCF_CHECKPOINT).exists() for p in scan.iterdir())
    assert [p for p in root.iterdir() if not p.name.startswith("scan-")] == []

    again = _scan(calc, pair)
    assert [len(r.history) for r in again.results] == [1, 1]
    backwards = _scan(calc, pair[::-1])
    assert len(_scan_folders(root)) == 2
    assert _first_iterations(backwards) == [1, 1]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = run_scf(calc.system, calc.pseudos, conv_thr=CONV, verbose=False)
    assert plain.history[0]["iteration"] == 1


def test_each_direction_of_a_relaxed_anisotropy_has_its_folder(pseudo_dir, tmp_path):
    """Two directions, one folder each, and a rerun takes one iteration a direction.

    Before step 3c one ``checkpoint_dir`` for two directions was refused. The
    second run goes through the facade, which forwards the call's directory.
    """
    from defuqumat.workflows.anisotropy import run_relaxed_anisotropy

    calc = _calc(FLAT, pseudo_dir)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        first = run_relaxed_anisotropy(calc.system, calc.pseudos, directions="xz",
                                       require_spin_orbit=False, conv_thr=CONV,
                                       mixing_beta=0.3,
                                       checkpoint_dir="ck")
    (scan,) = _scan_folders("ck")
    assert scan.name.startswith("scan-anisotropy-")
    assert sorted(p.name for p in scan.iterdir()) == ["dir_0_0_1", "dir_1_0_0"]
    assert all((p / SCF_CHECKPOINT).exists() for p in scan.iterdir())

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        again = calc.get_relaxed_anisotropy(directions="xz", require_spin_orbit=False,
                                            conv_thr=CONV, checkpoint_dir="ck")
    assert _scan_folders("ck") == [scan]
    assert [r.iterations for r in again.results] == [
        r.iterations + 1 for r in first.results]
    for one, other in zip(first.results, again.results):
        assert abs(one.total_energy - other.total_energy) < AGREE


CHILD = textwrap.dedent("""
    import os, signal, sys, warnings
    warnings.simplefilter("ignore")
    import defuqumat
    print(defuqumat.__file__, flush=True)
    import defuqumat.scf.driver as driver
    from defuqumat.calculator import Calculator
    calc = Calculator.from_file(sys.argv[1], pseudo_dir=sys.argv[2], announce=False)
    real = driver.next_ethr
    calls = []

    def signalled(*args, **kwargs):
        # The top of the first iteration: the signal lands while it runs.
        calls.append(None)
        if len(calls) == 1:
            os.kill(os.getpid(), signal.SIGTERM)
        return real(*args, **kwargs)

    if sys.argv[4] == "signal":
        driver.next_ethr = signalled
    # conv_thr out of reach and no cadence write: only the handler writes.
    driver.run_scf(calc.system, calc.pseudos, conv_thr=1.0e-30,
                   max_iterations=10000, checkpoint_dir=sys.argv[3],
                   checkpoint_every=1000, verbose=False)
""")


def test_a_sigterm_writes_the_state_and_the_same_command_resumes(pseudo_dir, tmp_path):
    """A subprocess SCF sent SIGTERM during its first iteration.

    It exits with ``CheckpointedOnSignal`` named in its traceback, not killed by
    the signal, and leaves the state and mixer pair of iteration 1 (the cadence
    is 1000, so only the handler's write can be there). The same command then
    resumes at iteration 2.
    """
    from defuqumat.scf.checkpoint import checkpoint_meta

    out = tmp_path / "ck"
    env = dict(os.environ, PYTHONPATH=str(REPO), JAX_PLATFORMS="cpu",
               MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    child = subprocess.run(
        [sys.executable, "-c", CHILD, str(DATA / "qe" / "h-atom-lsda.in"),
         str(pseudo_dir), str(out), "signal"],
        env=env, cwd=REPO, capture_output=True, text=True, timeout=300)
    assert child.stdout.startswith(str(REPO / "defuqumat")), child.stdout
    assert child.returncode == 1, (child.returncode, child.stderr[-2000:])
    assert "CheckpointedOnSignal" in child.stderr, child.stderr[-2000:]
    assert str(out) in child.stderr

    assert (out / SCF_CHECKPOINT).exists() and (out / SCF_MIXER).exists()
    meta = checkpoint_meta(out / SCF_CHECKPOINT)
    assert meta["iterations"] == 1 and meta["converged"] is False
    assert meta["pair"] == checkpoint_meta(out / SCF_MIXER)["pair"]

    calc = _calc(ATOM, pseudo_dir)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        resumed = run_scf(calc.system, calc.pseudos, conv_thr=1.0e-30,
                          max_iterations=1, checkpoint_dir=out,
                          checkpoint_every=1000, verbose=False)
    assert resumed.history[0]["iteration"] == 2


def _handler_seen(monkeypatch, seen, fail=False):
    import defuqumat.scf.driver as driver

    real = driver.next_ethr

    def recording(*args, **kwargs):
        seen.append(signal.getsignal(signal.SIGTERM))
        if fail:
            raise _Killed
        return real(*args, **kwargs)

    monkeypatch.setattr(driver, "next_ethr", recording)


def test_the_handler_is_installed_only_with_a_checkpoint_and_gives_the_signal_back(
        pseudo_dir, tmp_path, monkeypatch):
    """Without a checkpoint the caller's handler stays; with one it is put back after.

    The caller's handler here is a recorder, so nothing is killed. Read inside
    the loop: no directory sees it, a directory sees another one (the guard
    that the probe can tell them apart), and after a return it is back. After
    an exception in the loop the SCF's handler may still be in place, but it
    sees that its SCF is gone: a SIGTERM then reaches the caller's handler, and
    the caller's handler is back.
    """
    calc = _calc(ATOM, pseudo_dir)
    received = []

    def caller(signum, frame):
        received.append(signum)

    original = signal.signal(signal.SIGTERM, caller)
    try:
        seen = []
        _handler_seen(monkeypatch, seen)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            run_scf(calc.system, calc.pseudos, max_iterations=1, verbose=False)
            assert seen[-1] is caller
            run_scf(calc.system, calc.pseudos, max_iterations=1, verbose=False,
                    checkpoint_dir=tmp_path / "ck")
        assert seen[-1] is not caller
        assert signal.getsignal(signal.SIGTERM) is caller

        _handler_seen(monkeypatch, seen, fail=True)
        with pytest.raises(_Killed):
            run_scf(calc.system, calc.pseudos, max_iterations=1, verbose=False,
                    checkpoint_dir=tmp_path / "other")
        assert seen[-1] is not caller
        os.kill(os.getpid(), signal.SIGTERM)
        assert received == [signal.SIGTERM]
        assert signal.getsignal(signal.SIGTERM) is caller
    finally:
        signal.signal(signal.SIGTERM, original)
