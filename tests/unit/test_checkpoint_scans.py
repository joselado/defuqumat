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
CONV = 1.0e-10
#: A converged point resumed takes one more iteration from its output density,
#: so it agrees with the uninterrupted walk to the threshold and not to
#: round-off. At ``conv_thr = 1e-8`` the resumed spiral points moved 9.5e-10 and
#: 1.6e-9 Ry on the 16 Ry chain and 1.3e-8 and 2.3e-8 Ry on the 25 Ry one, at
#: the floor of their own threshold; so ``CONV`` is 1e-10 and the bound 1e-8
#: (second read of ``531f2e11``). Measured at ``CONV`` in the record.
AGREE = 1.0e-8
#: How many iterations a converged point takes again when it is resumed: one,
#: at 1e-8 and at ``CONV``. It read two at 1e-10 until the review of
#: ``21b66ea7``, because the chain converges there to ``|m| = 0`` and the resume
#: seeded the input's moment on top of it (``continued_state``'s ``resume``).
#: A fresh start takes nine or more, and a resume is also told by the absolute
#: iteration it starts at, the first run's count plus one.
RESUMED = 1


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
        calls.append(options)
        if len(calls) < 3:
            return real(*args, **options)
        real(*args, **{**options, "max_iterations": 2})
        raise _Killed

    monkeypatch.setattr(spiral, "run_scf", killed_at_the_third)
    with pytest.raises(_Killed):
        _scan(calc, Q, warm_start=True, checkpoint_dir="ck")
    monkeypatch.setattr(spiral, "run_scf", real)
    # A named root: the folders are the caller's, read with the caller's policy.
    assert not any(o.get("checkpoint_automatic") for o in calls)
    assert [bool(o.get("resume_over_seed")) for o in calls] == [True] * 3

    (scan,) = _scan_folders("ck")
    names = ["q_0_0_0.25", "q_0_0_0.2", "q_0_0_0.15"]
    assert sorted(p.name for p in scan.iterdir()) == sorted(names)
    metas = [checkpoint_meta(scan / name / SCF_CHECKPOINT) for name in names]
    assert [m["converged"] for m in metas] == [True, True, False]
    assert metas[2]["iterations"] == 2

    again = _scan(calc, Q, warm_start=True, checkpoint_dir="ck")
    assert _scan_folders("ck") == [scan]
    assert all(len(r.history) <= RESUMED for r in again.results[:2])
    assert _first_iterations(again) == [metas[0]["iterations"] + 1,
                                        metas[1]["iterations"] + 1, 3]
    assert all(again.converged)
    assert np.max(np.abs(again.energies - whole.energies)) < AGREE


def test_another_order_or_walk_takes_another_scan_folder(pseudo_dir, tmp_path):
    """The walk is in the name: another order or ``warm_start`` starts fresh.

    The control is the same command again, which resumes each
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
    assert _first_iterations(again) == [i + 1 for i in first.iterations]
    assert all(len(r.history) <= RESUMED for r in again.results)
    assert np.max(np.abs(again.energies - first.energies)) < AGREE


def test_the_automatic_root_gives_the_scan_its_folders(pseudo_dir, tmp_path,
                                                       monkeypatch):
    """With ``auto_checkpoint=True`` and no directory: ``./defuqumat-checkpoints/scan-spiral-*/q_*``.

    The first scan is the functional call with the keyword, the reruns go
    through ``Calculator.get_spiral_scan`` with it. Every point is handed
    ``checkpoint_automatic``, so its folder is read as the automatic one. The
    rerun resumes each point, and another order starts fresh
    in another scan folder. No folder of a plain SCF is written by the scan, so
    a plain SCF of the chain at its own ``q`` does not resume a point.
    """
    import defuqumat.workflows.spiral as spiral

    monkeypatch.delenv(AUTO, raising=False)
    calc = _calc(CHAIN, pseudo_dir)
    pair = Q[:2]
    real, calls = spiral.run_scf, []

    def recording(*args, **options):
        calls.append(options)
        return real(*args, **options)

    monkeypatch.setattr(spiral, "run_scf", recording)
    start = _scan(calc, pair, auto_checkpoint=True)
    monkeypatch.setattr(spiral, "run_scf", real)
    assert [o.get("checkpoint_automatic") for o in calls] == [True, True]
    root = tmp_path / FOLDER
    (scan,) = _scan_folders(root)
    assert scan.name.startswith("scan-spiral-")
    assert sorted(p.name for p in scan.iterdir()) == ["q_0_0_0.2", "q_0_0_0.25"]
    assert all((p / SCF_CHECKPOINT).exists() for p in scan.iterdir())
    assert [p for p in root.iterdir() if not p.name.startswith("scan-")] == []

    def facade(wavevectors):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return calc.get_spiral_scan(wavevectors, auto_checkpoint=True,
                                        conv_thr=CONV, keep_results=True)

    again = facade(pair)
    assert len(_scan_folders(root)) == 1
    assert _first_iterations(again) == [i + 1 for i in start.iterations]
    assert all(len(r.history) <= RESUMED for r in again.results)
    backwards = facade(pair[::-1])
    assert len(_scan_folders(root)) == 2
    assert _first_iterations(backwards) == [1, 1]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = run_scf(calc.system, calc.pseudos, conv_thr=CONV, verbose=False,
                        auto_checkpoint=True)
    assert plain.history[0]["iteration"] == 1


def test_a_relaxed_anisotropy_killed_in_its_second_direction_reruns_only_that_one(
        pseudo_dir, tmp_path, monkeypatch):
    """``OPEN.md`` Part XXXII item 7 (b) in small: ``x`` and ``z``, killed in ``z``.

    The kill is injected: the second SCF runs two iterations and raises. Each
    direction has its folder; the rerun, through
    ``Calculator.get_relaxed_anisotropy(checkpoint_dir=...)``, resumes ``x``
    from its converged state in one iteration and ``z`` from its write at
    iteration 2, which then takes the uninterrupted run's own path. Before step
    3c one ``checkpoint_dir`` for two directions was refused.
    """
    import defuqumat.scf.driver as driver
    from defuqumat.scf.checkpoint import checkpoint_meta
    from defuqumat.workflows.anisotropy import run_relaxed_anisotropy

    calc = _calc(FLAT, pseudo_dir)
    options = dict(directions="xz", require_spin_orbit=False, conv_thr=CONV)

    def relaxed(**more):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return run_relaxed_anisotropy(calc.system, calc.pseudos, mixing_beta=0.3,
                                          **options, **more)

    whole = relaxed()
    real, calls = driver.run_scf, []

    def killed_at_the_second(*args, **more):
        calls.append(None)
        if len(calls) < 2:
            return real(*args, **more)
        real(*args, **{**more, "max_iterations": 2})
        raise _Killed

    monkeypatch.setattr(driver, "run_scf", killed_at_the_second)
    with pytest.raises(_Killed):
        relaxed(checkpoint_dir="ck")
    monkeypatch.setattr(driver, "run_scf", real)

    (scan,) = _scan_folders("ck")
    assert scan.name.startswith("scan-anisotropy-")
    assert sorted(p.name for p in scan.iterdir()) == ["dir_0_0_1", "dir_1_0_0"]
    x = checkpoint_meta(scan / "dir_1_0_0" / SCF_CHECKPOINT)
    z = checkpoint_meta(scan / "dir_0_0_1" / SCF_CHECKPOINT)
    assert x["converged"] is True and z["converged"] is False and z["iterations"] == 2

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        again = calc.get_relaxed_anisotropy(checkpoint_dir="ck", **options)
    assert _scan_folders("ck") == [scan]
    assert x["iterations"] < again.results[0].iterations <= x["iterations"] + RESUMED
    assert again.results[1].iterations == whole.results[1].iterations
    for one, other in zip(whole.results, again.results):
        assert abs(one.total_energy - other.total_energy) < AGREE


HUBBARD = "HUBBARD {ortho-atomic}\nU H-1s 3.0\n"


def test_a_resumed_warm_point_measures_ns_from_the_seed_of_the_walk(pseudo_dir,
                                                                     tmp_path):
    """``SpiralScan.ns_distances`` after a rerun is the first run's, not about zero.

    The hydrogen chain of ``test_spiral_transport.py`` with its atom off the
    origin and a U on H 1s, two points, warm. The second point of the first run
    moved some distance from the ``ns`` carried from the first point. On the
    rerun it resumes its own converged state, and without the walk's seed the
    distance would be measured from the resumed matrix, about zero (the slip
    P223 measured for a named ``starting_ns``).
    """
    calc = _calc((DATA / "qe" / "h-chain-spiral-offset.in").read_text() + HUBBARD,
                 pseudo_dir)
    pair = np.array([[0.0, 0.0, 0.25], [0.0, 0.0, 0.31]])
    first = _scan(calc, pair, warm_start=True, checkpoint_dir="ck")
    assert len(_scan_folders("ck")) == 1
    moved = first.ns_distances[1][0]
    assert moved > 1.0e-6, "the guard: the walk moved ns measurably"

    again = _scan(calc, pair, warm_start=True, checkpoint_dir="ck")
    assert _first_iterations(again)[1] == first.iterations[1] + 1, "a resume"
    assert again.ns_distances[1][0] == pytest.approx(moved, rel=0.05), (moved, again.ns_distances)


def test_the_magnetoelectric_chain_seeds_each_field_and_gives_it_a_folder(
        monkeypatch, tmp_path):
    """Six fields, one folder each, and ``chain=True`` still seeds each from the one before.

    ``run_scf`` and the polarization are stand-ins: what is checked is what each
    of the runs is handed. A chained run is given the result before it as
    ``starting_from`` and ``resume_over_seed``, so its own state, when it has
    one, wins, and a note naming the field before it, that it converged and
    the ``origin`` its result carried (``SCFResult.checkpoint_note``), which is
    what decides on a rerun whether its own state may be resumed;
    ``chain=False`` hands no seed and is another scan folder.
    """
    from types import SimpleNamespace

    import defuqumat.response.magnetoelectric as magnetoelectric
    import defuqumat.scf.driver as driver

    calls = []

    def recording(system, pseudos, **options):
        calls.append(options)
        return SimpleNamespace(converged=True, index=len(calls),
                               checkpoint_note={"origin": f"origin-{len(calls)}"})

    monkeypatch.setattr(driver, "run_scf", recording)
    monkeypatch.setattr(magnetoelectric, "_phases",
                        lambda *args: (np.zeros(3), 1.0, 1.0, np.eye(3)))
    calc = Calculator.from_file(DATA / "qe" / "alas-magnetoelectric.in",
                                pseudo_dir=DATA / "pseudo", announce=False)
    magnetoelectric.magnetoelectric_tensor(
        calc.system, calc.pseudos, chain=True, scf_options={"checkpoint_dir": "me"})
    folders = [Path(o["checkpoint_dir"]) for o in calls]
    assert len(folders) == 6 and len(set(folders)) == 6
    assert len({f.parent for f in folders}) == 1
    assert folders[0].parent.name.startswith("scan-magnetoelectric-")
    assert all(f.name.startswith("B_") for f in folders)
    assert "starting_from" not in calls[0]
    assert [o["starting_from"].index for o in calls[1:]] == [1, 2, 3, 4, 5]
    assert all(o["resume_over_seed"] for o in calls)
    notes = [o["checkpoint_note"] for o in calls]
    assert notes[0] == {"seed": None, "seed_converged": None, "seed_origin": None}
    assert [n["seed"] for n in notes[1:]] == [f.name for f in folders[:-1]]
    assert [n["seed_origin"] for n in notes[1:]] == [f"origin-{k}" for k in range(1, 6)]
    assert all(n["seed_converged"] is True for n in notes[1:])

    calls.clear()
    magnetoelectric.magnetoelectric_tensor(
        calc.system, calc.pseudos, chain=False, scf_options={"checkpoint_dir": "me"})
    assert all("starting_from" not in o for o in calls)
    assert Path(calls[0]["checkpoint_dir"]).parent != folders[0].parent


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

    It writes the state and mixer pair of iteration 1 (the cadence is 1000, so
    only the stop's write can be there), prints a line naming the folder, and
    then dies of the SIGTERM it was sent (return code -15, exit 143 in a
    shell), as a script with the default handler should. The same command then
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
    assert child.returncode == -signal.SIGTERM, (child.returncode, child.stderr[-2000:])
    assert "a SIGTERM stopped the SCF after iteration 1" in child.stderr, child.stderr[-2000:]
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


def _signal_in_the_first_iteration(monkeypatch):
    import defuqumat.scf.driver as driver

    real, calls = driver.next_ethr, []

    def signalled(*args, **kwargs):
        calls.append(signal.getsignal(signal.SIGTERM))
        if len(calls) == 1:
            os.kill(os.getpid(), signal.SIGTERM)
        return real(*args, **kwargs)

    monkeypatch.setattr(driver, "next_ethr", signalled)
    return calls


def _with_handler(handler, function):
    original = signal.signal(signal.SIGTERM, handler)
    try:
        return function()
    finally:
        signal.signal(signal.SIGTERM, original)


def test_a_handler_that_returns_sees_the_signal_then_checkpointed_on_signal(
        pseudo_dir, tmp_path, monkeypatch, capfd):
    """The signal goes on to the caller's handler; if that returns, the named exception.

    In process, with a recorder as the caller's handler: the stop writes the
    pair of iteration 1, prints the folder on stderr, the recorder receives
    SIGTERM once, and then ``CheckpointedOnSignal`` names the folder.
    """
    from defuqumat.scf.checkpoint import CheckpointedOnSignal, checkpoint_meta

    calc = _calc(ATOM, pseudo_dir)
    received = []
    _signal_in_the_first_iteration(monkeypatch)
    out = tmp_path / "ck"

    def run():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(CheckpointedOnSignal) as caught:
                run_scf(calc.system, calc.pseudos, conv_thr=1.0e-30, max_iterations=50,
                        checkpoint_dir=out, checkpoint_every=1000, verbose=False)
        return caught.value

    stop = _with_handler(lambda signum, frame: received.append(signum), run)
    assert received == [signal.SIGTERM]
    assert stop.directory == out and stop.iterations == 1
    assert checkpoint_meta(out / SCF_CHECKPOINT)["iterations"] == 1
    assert str(out) in capfd.readouterr().err


def test_a_failed_write_claims_no_state_and_hands_the_signal_on(
        pseudo_dir, tmp_path, monkeypatch, capfd):
    """A directory that cannot be made: no ``CheckpointedOnSignal``, the signal goes on.

    The parent of the directory is a regular file, so every write fails with an
    ``OSError``. The stop finds no written pair, so it says nothing about a
    state; the caller's handler (a recorder here) receives SIGTERM and returns,
    and the run returns the iteration it stopped at, unconverged, with no line
    on stderr about a state.
    """
    calc = _calc(ATOM, pseudo_dir)
    (tmp_path / "afile").write_text("x")
    received = []
    _signal_in_the_first_iteration(monkeypatch)

    def run():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return run_scf(calc.system, calc.pseudos, conv_thr=1.0e-30, max_iterations=50,
                           checkpoint_dir=tmp_path / "afile" / "ck",
                           checkpoint_every=1000, verbose=False)

    result = _with_handler(lambda signum, frame: received.append(signum), run)
    assert received == [signal.SIGTERM]
    assert result.iterations == 1 and not result.converged
    assert not (tmp_path / "afile").is_dir()
    assert "a SIGTERM stopped" not in capfd.readouterr().err


def test_a_process_that_ignores_sigterm_is_not_stopped(pseudo_dir, tmp_path,
                                                       monkeypatch):
    """Under ``SIG_IGN`` nothing is installed: the SIGTERM stays ignored and the run goes on."""
    calc = _calc(ATOM, pseudo_dir)
    seen = _signal_in_the_first_iteration(monkeypatch)

    def run():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return run_scf(calc.system, calc.pseudos, conv_thr=1.0e-30, max_iterations=3,
                           checkpoint_dir=tmp_path / "ck", checkpoint_every=1000,
                           verbose=False)

    result = _with_handler(signal.SIG_IGN, run)
    assert result.iterations == 3
    assert all(handler == signal.SIG_IGN for handler in seen)


def test_a_nested_run_keeps_the_handler_of_the_running_one(monkeypatch):
    """``install`` takes the handler of a ``run_scf`` still running as the one to give back.

    Two stand-ins named ``run_scf``, one inside the other, each holding its
    ``signal_stop``; the caller's handler is a recorder. The inner one must
    keep the outer one's handler, and give it back, where unwrapping it would
    hand the caller's handler back inside the outer run.
    """
    from defuqumat.scf.driver import _SignalStop

    def caller(signum, frame):
        pass

    def run_scf(inner):
        signal_stop = _SignalStop()
        assert signal_stop.install()
        if inner is not None:
            inner(None)
            assert signal.getsignal(signal.SIGTERM) == signal_stop._note
        else:
            assert getattr(signal_stop.previous, "__func__", None) is _SignalStop._note
        signal_stop.restore()
        return signal_stop

    _with_handler(caller, lambda: run_scf(run_scf))
    assert True


def test_the_magnetization_option_is_in_the_scan_folder(pseudo_dir, tmp_path):
    """``run_scf(magnetization=...)``, forwarded by a walk, names another scan folder."""
    from defuqumat.scf.checkpoint import scan_directories, value_names

    calc = _calc(CHAIN, pseudo_dir)
    names = value_names("q", Q)

    def folder(**options):
        folders, _ = scan_directories("spiral", calc.system, calc.pseudos, Q, names,
                                      True, {"checkpoint_dir": "ck", **options})
        return folders[0].parent

    assert folder() == folder(magnetization="auto")
    assert folder(magnetization="seed") != folder()


def test_a_point_seeded_from_an_unconverged_point_starts_again_from_a_converged_one(
        pseudo_dir, tmp_path):
    """The case of the second read of ``531f2e11``, on its cell.

    The hydrogen chain at 16 Ry, two ``q``, warm. The first and second
    submissions stop every point at two iterations, so point 2 is seeded from
    point 1 unconverged and its file says so. The third runs to convergence:
    point 1 resumes and converges, and point 2, whose seed is converged now,
    starts again from it at iteration 1 with a warning, where ``531f2e11``
    resumed it from its own file at iteration 5.
    """
    from defuqumat.scf.checkpoint import checkpoint_meta

    calc = _calc(CHAIN, pseudo_dir)
    pair = Q[:2]
    first = _scan(calc, pair, warm_start=True, checkpoint_dir="ck", max_iterations=2,
                  conv_thr=1.0e-8)
    (scan,) = _scan_folders("ck")
    assert not any(first.converged)
    before = checkpoint_meta(scan / "q_0_0_0.2" / SCF_CHECKPOINT).get("note")

    second = _scan(calc, pair, warm_start=True, checkpoint_dir="ck", max_iterations=2,
                   conv_thr=1.0e-8)
    assert _first_iterations(second) == [3, 3], "both unconverged: both resume"

    from defuqumat.workflows.spiral import run_spiral_scan

    with pytest.warns(UserWarning, match="before that point converged"):
        third = run_spiral_scan(calc.system, calc.pseudos, pair,
                                calculation=calc.calculation, keep_results=True,
                                warm_start=True, checkpoint_dir="ck", conv_thr=1.0e-8)
    assert all(third.converged)
    assert _first_iterations(third) == [5, 1]
    assert before["seed"] == "q_0_0_0.25" and before["seed_converged"] is False
    after = checkpoint_meta(scan / "q_0_0_0.2" / SCF_CHECKPOINT).get("note")
    assert after["seed"] == "q_0_0_0.25" and after["seed_converged"] is True
    assert after["origin"] != before["origin"], "a fresh start makes a new origin"


def test_the_points_after_a_restarted_point_start_again_too(pseudo_dir, tmp_path):
    """Three ``q``, the cold first point capped short of its count, then the same scan.

    The whole walk takes 9, 3 and 3 iterations, so with a cap of five the first
    submission leaves point 1 unconverged and points 2 and 3 converged. The
    rerun starts point 2 again from the converged point 1; point 3 was seeded
    by the old point 2, whose ``origin`` is gone, so it starts again as well
    (at ``531f2e11`` and before ``origin`` it resumed at iteration 4). A third
    submission resumes all three and keeps their notes, ``origin`` included.
    """
    from defuqumat.scf.checkpoint import checkpoint_meta

    calc = _calc(CHAIN, pseudo_dir)
    first = _scan(calc, Q, warm_start=True, checkpoint_dir="ck", max_iterations=5,
                  conv_thr=1.0e-8)
    (scan,) = _scan_folders("ck")
    assert first.converged == (False, True, True)

    def notes():
        return [checkpoint_meta(scan / name / SCF_CHECKPOINT)["note"]
                for name in ("q_0_0_0.25", "q_0_0_0.2", "q_0_0_0.15")]

    again = _scan(calc, Q, warm_start=True, checkpoint_dir="ck", conv_thr=1.0e-8)
    assert all(again.converged)
    assert _first_iterations(again) == [first.iterations[0] + 1, 1, 1]
    kept = notes()
    assert kept[2]["seed_origin"] == kept[1]["origin"]

    third = _scan(calc, Q, warm_start=True, checkpoint_dir="ck", conv_thr=1.0e-8)
    assert _first_iterations(third) == [i + 1 for i in again.iterations]
    assert notes() == kept


def test_the_successor_of_a_point_whose_writes_fail_is_compared_with_its_result(
        pseudo_dir, tmp_path):
    """The case of the second read of ``21b66ea7``: point 2 restarted, its folder read-only.

    Three ``q``, the first capped at five iterations, so the rerun starts point
    2 again. Its folder is made read-only, so every write of the restarted
    point 2 fails and its old file stays. Point 3 must be compared with the
    ``origin`` of the point 2 that was handed on (in memory), not with the old
    file: it starts at iteration 1, where ``21b66ea7`` resumed it at 4 from the
    state seeded by the old point 2.
    """
    calc = _calc(CHAIN, pseudo_dir)
    first = _scan(calc, Q, warm_start=True, checkpoint_dir="ck", max_iterations=5,
                  conv_thr=1.0e-8)
    assert first.converged == (False, True, True)
    (scan,) = _scan_folders("ck")
    point2 = scan / "q_0_0_0.2"
    mode = point2.stat().st_mode
    os.chmod(point2, 0o555)
    try:
        again = _scan(calc, Q, warm_start=True, checkpoint_dir="ck", conv_thr=1.0e-8)
    finally:
        os.chmod(point2, mode)
    assert all(again.converged)
    assert _first_iterations(again) == [first.iterations[0] + 1, 1, 1]


def test_a_foreign_file_at_a_seeded_point_goes_through_the_mismatch_policy(
        pseudo_dir, tmp_path, monkeypatch):
    """Point 2's files replaced by another scan's (another starting moment), and a rerun.

    The fingerprint is checked first, as for any directory (P222): the
    warning names ``starting_magnetization`` and the point starts from the
    walk's seed; under ``'raise'`` the rerun stops with ``CheckpointMismatch``.
    At ``21b66ea7`` the walk's own rule came first, so the warning said the
    point before had been started again (it had not) and ``'raise'`` did not
    raise.
    """
    import shutil

    from defuqumat.scf.checkpoint import CheckpointMismatch
    from defuqumat.workflows.spiral import run_spiral_scan

    calc = _calc(CHAIN, pseudo_dir)
    other = _calc(CHAIN.replace("starting_magnetization(1) = 0.6",
                                "starting_magnetization(1) = 0.3"), pseudo_dir)
    pair = Q[:2]
    _scan(calc, pair, warm_start=True, checkpoint_dir="ck", conv_thr=1.0e-8)
    _scan(other, pair, warm_start=True, checkpoint_dir="other", conv_thr=1.0e-8)
    (mine,) = _scan_folders("ck")
    (theirs,) = _scan_folders("other")
    assert mine.name != theirs.name
    for path in (theirs / "q_0_0_0.2").iterdir():
        shutil.copy(path, mine / "q_0_0_0.2" / path.name)

    def rerun():
        return run_spiral_scan(calc.system, calc.pseudos, pair,
                               calculation=calc.calculation, keep_results=True,
                               warm_start=True, checkpoint_dir="ck", conv_thr=1.0e-8)

    monkeypatch.setenv("DEFUQUMAT_CHECKPOINT_MISMATCH", "raise")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(CheckpointMismatch) as caught:
            rerun()
    assert caught.value.keys == ("starting_magnetization",)

    monkeypatch.setenv("DEFUQUMAT_CHECKPOINT_MISMATCH", "fresh")
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        again = rerun()
    messages = [str(w.message) for w in seen]
    assert any("starting_magnetization" in m for m in messages), messages
    assert not any("that point was started again" in m for m in messages), messages
    assert _first_iterations(again)[1] == 1


def test_a_capped_rerun_keeps_the_notes_and_the_next_rerun_resumes(pseudo_dir, tmp_path):
    """Three ``q`` converged, a rerun capped at one iteration, then the same scan again.

    A resume keeps the note of its file, so the capped rerun changes no note,
    and the third submission resumes every point from its file (each starts at
    the file's iteration plus one) with no restart warning. The lengths are not
    asserted: they depend on how far the capped iteration left each point.
    """
    from defuqumat.scf.checkpoint import checkpoint_meta
    from defuqumat.workflows.spiral import run_spiral_scan

    calc = _calc(CHAIN, pseudo_dir)
    _scan(calc, Q, warm_start=True, checkpoint_dir="ck")
    (scan,) = _scan_folders("ck")
    names = ("q_0_0_0.25", "q_0_0_0.2", "q_0_0_0.15")

    def metas():
        return [checkpoint_meta(scan / name / SCF_CHECKPOINT) for name in names]

    before = [m["note"] for m in metas()]
    _scan(calc, Q, warm_start=True, checkpoint_dir="ck", max_iterations=1)
    capped = metas()
    assert [m["note"] for m in capped] == before
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        third = run_spiral_scan(calc.system, calc.pseudos, Q,
                                calculation=calc.calculation, keep_results=True,
                                warm_start=True, checkpoint_dir="ck", conv_thr=CONV)
    assert _first_iterations(third) == [m["iterations"] + 1 for m in capped]
    assert not any("starting from the seed" in str(w.message) for w in seen)
    assert [m["note"] for m in metas()] == before


def test_a_noted_signal_is_handed_on_when_the_run_leaves_by_an_exception(
        pseudo_dir, tmp_path, monkeypatch):
    """A SIGTERM noted in an iteration whose write then raises ``RuntimeError``.

    The exception skips the stop after the loop. When the frame of ``run_scf``
    is gone (here at the end of the ``except`` and a garbage collection), the
    caller's handler is put back and receives the signal. At ``21b66ea7`` it
    received nothing until a second SIGTERM.
    """
    import gc

    import defuqumat.scf.driver as driver

    calc = _calc(ATOM, pseudo_dir)
    _signal_in_the_first_iteration(monkeypatch)

    def broken(*args, **kwargs):
        raise RuntimeError("a failure that is not an OSError")

    monkeypatch.setattr(driver, "_write_checkpoint", broken)
    received = []

    def caller(signum, frame):
        received.append(signum)

    def run():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                run_scf(calc.system, calc.pseudos, conv_thr=1.0e-30, max_iterations=50,
                        checkpoint_dir=tmp_path / "ck", checkpoint_every=1000,
                        verbose=False)
        except RuntimeError:
            pass
        gc.collect()
        return list(received), signal.getsignal(signal.SIGTERM)

    got, handler = _with_handler(caller, run)
    assert got == [signal.SIGTERM]
    assert handler is caller


def test_a_resume_of_a_state_without_a_moment_does_not_seed_one(pseudo_dir, tmp_path):
    """A converged state with no moment, resumed: no ``starting_magnetization`` on top.

    The hydrogen chain at 16 Ry and ``conv_thr = 1e-10`` converges to ``|m| =
    0``. Its resume used to go through the rule for another run's state, which
    seeds a moment-less source with the input's moment: the first resumed
    iteration read ``m = 0.48`` and ``accuracy = 3.9e-4``, and the run needed
    eleven more iterations (the cause of the review's observation on
    ``21b66ea7``). A resume continues the run, so the first iteration is near
    the converged state.
    """
    from defuqumat.scf.continuation import MAGNETIZATION_TOL

    calc = _calc(CHAIN, pseudo_dir)

    def run(**options):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return run_scf(calc.system, calc.pseudos, calculation=calc.calculation,
                           conv_thr=CONV, mixing_beta=0.3, checkpoint_dir=tmp_path / "ck",
                           verbose=False, **options)

    first = run()
    assert first.converged
    assert first.absolute_magnetization < MAGNETIZATION_TOL, "the guard: no moment"
    again = run(max_iterations=1)
    assert again.history[0]["iteration"] == first.iterations + 1
    assert again.history[0]["accuracy"] < 1.0e-8
    assert again.absolute_magnetization < MAGNETIZATION_TOL

