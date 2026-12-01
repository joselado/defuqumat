"""The automatic checkpoint directory (Phase 3 step 3b).

``plans/memory-management.md`` Phase 3, step 3b, and the user's choices of
2026-12-01: with ``DEFUQUMAT_AUTO_CHECKPOINT=on`` (or ``auto_checkpoint=True``)
a ``run_scf`` that names no ``checkpoint_dir`` writes to and resumes from
``./defuqumat-checkpoints/<digest>/``, the digest being the run fingerprint's.
``DEFUQUMAT_CHECKPOINT_ROOT`` moves the folder, a named directory wins, one
state per fingerprint, nothing deleted. The switch is off by default and
``tests/conftest.py`` forces it off for the suite, so every test here that
wants it on sets it with ``monkeypatch``.

Each test runs in its own working directory (``monkeypatch.chdir``). The switch
is set through the environment variable rather than the keyword wherever the
behaviour is the point, so that a test fails at master by what the run does and
not on a ``TypeError``. Every test that would pass if the feature did nothing
first asserts that the folder exists, or that the control resumed. The cell is
the hydrogen atom of ``test_checkpoint_fingerprint.py`` (one atom, one
k-point, 25 Ry).
"""

import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from defuqumat.calculator import Calculator
from defuqumat.scf.driver import SCF_CHECKPOINT, run_scf

pytestmark = pytest.mark.unit

#: ``checkpoint.AUTO_ENV`` and ``ROOT_ENV``, spelled out so this file imports on master.
AUTO = "DEFUQUMAT_AUTO_CHECKPOINT"
ROOT = "DEFUQUMAT_CHECKPOINT_ROOT"
FOLDER = "defuqumat-checkpoints"
PROBE = "DEFUQUMAT_AUTO_CHECKPOINT_PROBE"
REPO = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parents[1] / "data"
ATOM = (DATA / "qe" / "h-atom-lsda.in").read_text()


@pytest.fixture(autouse=True)
def _in_a_fresh_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(ROOT, raising=False)
    monkeypatch.delenv("DEFUQUMAT_CHECKPOINT_MISMATCH", raising=False)


def _calc(text, pseudo_dir):
    return Calculator.from_text(text, pseudo_dir=pseudo_dir, announce=False)


def _run(calc, **options):
    options.setdefault("conv_thr", 1.0e-8)
    return run_scf(calc.system, calc.pseudos, verbose=False, **options)


def _quiet(calc, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _run(calc, **options)


def _folders(root):
    root = Path(root)
    return sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []


def test_the_switch_is_off_by_default_and_leaves_no_folder(pseudo_dir, tmp_path,
                                                          monkeypatch):
    """No environment variable, no keyword: nothing is written anywhere."""
    from defuqumat.scf.checkpoint import DEFAULT_AUTO, resolve_auto

    monkeypatch.delenv(AUTO, raising=False)
    assert DEFAULT_AUTO == "off" and resolve_auto(None) is False
    result = _quiet(_calc(ATOM, pseudo_dir))
    assert result.converged
    assert not (tmp_path / FOLDER).exists()
    assert list(tmp_path.iterdir()) == []


def test_the_keyword_wins_over_the_environment(monkeypatch):
    from defuqumat.scf.checkpoint import resolve_auto

    monkeypatch.setenv(AUTO, "on")
    assert resolve_auto(None) is True
    assert resolve_auto(False) is False and resolve_auto("off") is False
    monkeypatch.setenv(AUTO, "off")
    assert resolve_auto(True) is True and resolve_auto("ON") is True
    with pytest.raises(ValueError, match="auto_checkpoint"):
        resolve_auto("maybe")


def test_a_converged_run_leaves_its_folder_and_the_rerun_takes_one_iteration(
        pseudo_dir, tmp_path, monkeypatch):
    """The same command twice: the second resumes the converged state."""
    from defuqumat.scf.checkpoint import checkpoint_meta, run_fingerprint, run_tag

    monkeypatch.setenv(AUTO, "on")
    calc = _calc(ATOM, pseudo_dir)
    first = _quiet(calc)
    assert first.converged
    folders = _folders(tmp_path / FOLDER)
    assert len(folders) == 1, "no automatic folder was written"
    state = folders[0] / SCF_CHECKPOINT
    assert state.is_file()
    # The folder is named by the fingerprint the file records.
    meta = checkpoint_meta(state)
    assert folders[0].name == run_tag(meta["run_fingerprint"])
    assert folders[0].name == run_tag(run_fingerprint(calc.calculation))
    assert meta["converged"] is True

    again = _quiet(calc)
    assert again.converged
    assert len(again.history) == 1
    assert again.iterations == first.iterations + 1
    assert again.total_energy == pytest.approx(first.total_energy, abs=1.0e-9)
    assert _folders(tmp_path / FOLDER) == folders


def test_one_starting_moment_changed_is_another_folder_and_no_resume(
        pseudo_dir, tmp_path, monkeypatch):
    """A changed starting moment names another folder and starts at iteration 1."""
    monkeypatch.setenv(AUTO, "on")
    _quiet(_calc(ATOM, pseudo_dir))
    first = _folders(tmp_path / FOLDER)
    assert len(first) == 1

    old, new = "starting_magnetization(1) = 0.6", "starting_magnetization(1) = 0.3"
    assert old in ATOM
    changed = _quiet(_calc(ATOM.replace(old, new), pseudo_dir))
    folders = _folders(tmp_path / FOLDER)
    assert len(folders) == 2
    assert changed.history[0]["iteration"] == 1
    assert changed.iterations == len(changed.history)


def test_the_root_variable_moves_the_folder(pseudo_dir, tmp_path, monkeypatch):
    elsewhere = tmp_path / "scratch" / "states"
    monkeypatch.setenv(AUTO, "on")
    monkeypatch.setenv(ROOT, str(elsewhere))
    _quiet(_calc(ATOM, pseudo_dir))
    assert len(_folders(elsewhere)) == 1
    assert (_folders(elsewhere)[0] / SCF_CHECKPOINT).is_file()
    assert not (tmp_path / FOLDER).exists()


def test_a_named_directory_wins_over_the_automatic_one(pseudo_dir, tmp_path,
                                                       monkeypatch):
    """The guard: the same environment without the named directory writes the folder."""
    monkeypatch.setenv(AUTO, "on")
    named = tmp_path / "mine"
    calc = _calc(ATOM, pseudo_dir)
    _quiet(calc, checkpoint_dir=named)
    assert (named / SCF_CHECKPOINT).is_file()
    assert not (tmp_path / FOLDER).exists()
    _quiet(calc)
    assert len(_folders(tmp_path / FOLDER)) == 1


@pytest.mark.parametrize("entry", ["run_scf", "get_scf"])
def test_the_keyword_reaches_the_driver_through_both_entry_points(
        entry, pseudo_dir, tmp_path, monkeypatch):
    """Environment on with the keyword False: no folder. Off with True: a folder."""
    def scf(**options):
        calc = _calc(ATOM, pseudo_dir)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if entry == "run_scf":
                return _run(calc, **options)
            return calc.get_scf(conv_thr=1.0e-8, **options)

    monkeypatch.setenv(AUTO, "on")
    scf(auto_checkpoint=False)
    assert not (tmp_path / FOLDER).exists()
    monkeypatch.setenv(AUTO, "off")
    scf(auto_checkpoint=True)
    assert len(_folders(tmp_path / FOLDER)) == 1


def test_a_file_of_another_run_starts_fresh_even_under_raise(pseudo_dir, tmp_path,
                                                            monkeypatch):
    """In an automatic folder the mismatch policy is always ``'fresh'``.

    A state of the moved atom is copied by hand into the folder of the atom at
    the origin. ``DEFUQUMAT_CHECKPOINT_MISMATCH=raise`` would stop a named
    directory; here the run warns and starts at iteration 1.
    """
    import shutil

    monkeypatch.setenv(AUTO, "on")
    base = _calc(ATOM, pseudo_dir)
    moved = _calc(ATOM.replace(" H 0.0 0.0 0.0", " H 0.05 0.0 0.0"), pseudo_dir)
    _quiet(base, max_iterations=2)
    (own,) = _folders(tmp_path / FOLDER)
    _quiet(moved, max_iterations=2)
    (other,) = [f for f in _folders(tmp_path / FOLDER) if f != own]
    shutil.copy(other / SCF_CHECKPOINT, own / SCF_CHECKPOINT)

    monkeypatch.setenv("DEFUQUMAT_CHECKPOINT_MISMATCH", "raise")
    with pytest.warns(UserWarning, match="another run: .*structure"):
        fresh = _run(base, max_iterations=1)
    assert fresh.history[0]["iteration"] == 1


def test_runs_of_one_workflow_name_different_folders(pseudo_dir, monkeypatch):
    """Two fields, two spiral wavevectors: two digests each; the same system twice: one.

    The folders of ``get_magnetoelectric_tensor`` and ``get_spiral_scan`` are
    resolved from each inner run's own fingerprint. Only the ``Calculation`` is
    built here, no SCF.
    """
    from defuqumat.scf.checkpoint import automatic_directory
    from defuqumat.scf.driver import Calculation

    monkeypatch.setenv(AUTO, "on")
    calc = _calc(ATOM, pseudo_dir)

    def folder(system, pseudos):
        return automatic_directory(Calculation(system, pseudos))

    fields = [calc.system.with_b_field(np.array([0.0, 0.0, b])) for b in (0.01, -0.01)]
    assert folder(fields[0], calc.pseudos) != folder(fields[1], calc.pseudos)
    assert folder(fields[0], calc.pseudos) == folder(
        calc.system.with_b_field(np.array([0.0, 0.0, 0.01])), calc.pseudos)

    chain = _calc((DATA / "qe" / "h-chain-spiral.in").read_text(), pseudo_dir)
    import dataclasses

    q = np.asarray(chain.system.spiral_q, dtype=float)
    spirals = [dataclasses.replace(chain.system, spiral_q=tuple(float(v) * s for v in q))
               for s in (1.0, 0.5)]
    assert folder(spirals[0], chain.pseudos) != folder(spirals[1], chain.pseudos)
    assert folder(spirals[0], chain.pseudos) == folder(chain.system, chain.pseudos)


def _rewrite(path, meta_drop=(), density_scale=None):
    """Rewrite a state file: without some metadata keys, or with a scaled density."""
    import json

    with np.load(path, allow_pickle=False) as handle:
        payload = {name: np.asarray(handle[name]) for name in handle.files}
    meta = json.loads(bytes(payload["__meta__"]).decode("utf-8"))
    for key in meta_drop:
        meta.pop(key, None)
    payload["__meta__"] = np.frombuffer(json.dumps(meta).encode("utf-8"),
                                        dtype=np.uint8)
    if density_scale is not None:
        payload["density"] = payload["density"] * density_scale
    scratch = path.with_name("rewritten.npz")
    np.savez(scratch, **payload)
    scratch.replace(path)


def test_an_old_file_in_the_automatic_folder_does_not_resume(pseudo_dir, tmp_path,
                                                            monkeypatch):
    """A file without the run fingerprint is never this run's in a folder the code named.

    The control: the same folder with the file as written resumes. Then the
    same file stripped of its fingerprint warns and starts at iteration 1.
    """
    monkeypatch.setenv(AUTO, "on")
    calc = _calc(ATOM, pseudo_dir)
    first = _quiet(calc, max_iterations=2)
    assert not first.converged
    (folder,) = _folders(tmp_path / FOLDER)
    control = _quiet(calc, max_iterations=1)
    assert control.history[0]["iteration"] == 3, "the control did not resume"

    _rewrite(folder / SCF_CHECKPOINT, meta_drop=("run_fingerprint", "pair"))
    with pytest.warns(UserWarning, match="before the run fingerprint existed"):
        fresh = _run(calc, max_iterations=1)
    assert fresh.history[0]["iteration"] == 1


def test_a_state_that_fails_the_electron_count_starts_fresh_when_automatic(
        pseudo_dir, tmp_path, monkeypatch):
    """``OPEN.md`` Part XXXII item 10: fresh with a warning in an automatic folder.

    The state is built by hand: the converged density scaled by 1.001, a miss
    of 1e-3 electrons against a tolerance of 1e-6. The control is the same
    file in a named directory, which keeps today's refusal.
    """
    import shutil

    from defuqumat.scf.continuation import ElectronCountMismatch

    monkeypatch.setenv(AUTO, "on")
    calc = _calc(ATOM, pseudo_dir)
    first = _quiet(calc)
    assert first.converged
    (folder,) = _folders(tmp_path / FOLDER)
    _rewrite(folder / SCF_CHECKPOINT, density_scale=1.001)
    named = tmp_path / "named"
    shutil.copytree(folder, named)

    with pytest.raises(ElectronCountMismatch, match="integrates to"):
        _quiet(calc, checkpoint_dir=named)

    with pytest.warns(UserWarning, match="automatic directory .* not resumed"):
        fresh = _run(calc)
    assert fresh.converged
    assert fresh.history[0]["iteration"] == 1
    assert fresh.iterations == len(fresh.history)
    assert fresh.total_energy == pytest.approx(first.total_energy, abs=1.0e-7)
    # The first write replaced the doctored file: the next run resumes.
    again = _quiet(calc)
    assert len(again.history) == 1


def test_the_facade_and_the_driver_agree_and_a_derived_run_takes_no_folder(
        pseudo_dir, tmp_path, monkeypatch):
    """``Calculator.get_scf`` resumes its own folder; a ``with_moments`` child,
    handed the parent's state as ``starting_from``, takes no automatic folder,
    since that state is not in any fingerprint."""
    from defuqumat.calculator import _has_checkpoint

    monkeypatch.setenv(AUTO, "on")
    calc = _calc(ATOM, pseudo_dir)
    assert not _has_checkpoint(None, calc.calculation, {})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parent = calc.get_scf(conv_thr=1.0e-8)
    folders = _folders(tmp_path / FOLDER)
    assert len(folders) == 1
    # The facade asks the same question as the driver, about the same folder.
    assert _has_checkpoint(None, calc.calculation, {})
    assert not _has_checkpoint(None, calc.calculation, {}, inherited=True)
    assert not _has_checkpoint(None, calc.calculation, {"auto_checkpoint": False})

    again = _calc(ATOM, pseudo_dir).get_scf(conv_thr=1.0e-8)
    assert len(again.history) == 1

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        child = calc.with_moments([[0.0, 0.0, -0.3]]).get_scf(conv_thr=1.0e-8)
    assert child.history[0]["iteration"] == 1
    assert _folders(tmp_path / FOLDER) == folders
    assert child.magnetization < 0.0 < parent.magnetization


def test_a_relaxation_writes_no_automatic_folder(pseudo_dir, tmp_path, monkeypatch):
    """``run_relax`` keeps its own restart; its inner SCFs take no folder.

    The guard: the same environment does write a folder for a plain SCF.
    """
    from defuqumat.workflows.relax import run_relax

    monkeypatch.setenv(AUTO, "on")
    calc = _calc(ATOM, pseudo_dir)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_relax(calc.system, calc.pseudos, conv_thr=1.0e-8, nstep=1)
    assert not (tmp_path / FOLDER).exists()
    _quiet(calc)
    assert len(_folders(tmp_path / FOLDER)) == 1


class _StandIn:
    """A pool of rank ``rank`` whose broadcast returns ``sent`` (rank 0's payload)."""

    def __init__(self, rank, sent=None):
        self.rank, self.size, self.sent = rank, 2, sent

    def broadcast(self, payload):
        if self.rank == 0:
            self.sent = np.array(payload, copy=True)
            return payload
        return self.sent


def test_every_pool_takes_rank_zeros_folder():
    """Rank 0's path reaches a pool that resolved nothing or another path."""
    from defuqumat.scf.driver import _broadcast_directory

    root = _StandIn(0)
    mine = Path("/scratch/job/defuqumat-checkpoints/0123456789abcdef")
    assert _broadcast_directory(root, mine) == mine
    assert _broadcast_directory(_StandIn(1, root.sent), None) == mine
    assert _broadcast_directory(_StandIn(1, root.sent),
                                Path("/elsewhere/x")) == mine

    none = _StandIn(0)
    assert _broadcast_directory(none, None) is None
    assert _broadcast_directory(_StandIn(1, none.sent), Path("/elsewhere/x")) is None

    long = _StandIn(0)
    with pytest.raises(ValueError, match="DEFUQUMAT_CHECKPOINT_ROOT"):
        _broadcast_directory(long, Path("/" + "a" * 5000))
    with pytest.raises(ValueError, match="DEFUQUMAT_CHECKPOINT_ROOT"):
        _broadcast_directory(_StandIn(1, long.sent), None)


@pytest.mark.skipif(os.environ.get(PROBE) != "1",
                    reason="the probe of the conftest test, run in its subprocess")
def test_probe_the_switch_seen_by_a_test():
    from defuqumat.scf.checkpoint import resolve_auto

    assert os.environ[AUTO] == "off"
    assert resolve_auto(None) is False


def test_the_conftest_forces_the_switch_off(tmp_path):
    """A user's ``DEFUQUMAT_AUTO_CHECKPOINT=on`` does not reach the suite.

    pytest is started in a subprocess with the variable on, as a user's shell
    would have it, and the probe test above reads the switch. "1 passed" is
    asserted, so a skipped probe cannot pass for it.
    """
    env = dict(os.environ, **{AUTO: "on", PROBE: "1", "PYTHONPATH": str(REPO)})
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
         f"{Path(__file__).relative_to(REPO)}::test_probe_the_switch_seen_by_a_test"],
        cwd=REPO, env=env, capture_output=True, text=True, timeout=300)
    assert "1 passed" in completed.stdout, completed.stdout + completed.stderr
