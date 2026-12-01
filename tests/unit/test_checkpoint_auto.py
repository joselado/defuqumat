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
    """A pool of rank ``rank`` whose collectives return rank 0's (``sent``).

    ``calls`` counts the collectives, so the off path can be held to one.
    """

    def __init__(self, rank, sent=None):
        self.rank, self.size = rank, 2
        self.sent = [] if sent is None else list(sent)
        self.calls = []

    def broadcast(self, payload):
        self.calls.append("broadcast")
        if self.rank == 0:
            self.sent.append(np.array(payload, copy=True))
            return payload
        return self.sent[len(self.calls) - 1]

    def broadcast_flag(self, value):
        return bool(np.asarray(self.broadcast(np.asarray(bool(value), dtype=np.int32))))


def test_every_pool_takes_rank_zeros_folder():
    """Rank 0's path reaches a pool that resolved nothing or another path.

    With no folder (the switch off) the exchange is one ``broadcast_flag`` and
    nothing else.
    """
    from defuqumat.scf.driver import _broadcast_directory

    root = _StandIn(0)
    mine = Path("/scratch/job/defuqumat-checkpoints/0123456789abcdef")
    assert _broadcast_directory(root, mine) == mine
    assert len(root.calls) == 2
    assert _broadcast_directory(_StandIn(1, root.sent), None) == mine
    assert _broadcast_directory(_StandIn(1, root.sent),
                                Path("/elsewhere/x")) == mine

    none = _StandIn(0)
    assert _broadcast_directory(none, None) is None
    assert none.calls == ["broadcast"] and none.sent[0].dtype == np.int32
    other = _StandIn(1, none.sent)
    assert _broadcast_directory(other, Path("/elsewhere/x")) is None
    assert other.calls == ["broadcast"]

    long = _StandIn(0)
    with pytest.raises(ValueError, match="DEFUQUMAT_CHECKPOINT_ROOT"):
        _broadcast_directory(long, Path("/" + "a" * 5000))
    with pytest.raises(ValueError, match="DEFUQUMAT_CHECKPOINT_ROOT"):
        _broadcast_directory(_StandIn(1, long.sent), None)


def test_a_misspelt_switch_is_refused_before_any_pool_work(pseudo_dir, monkeypatch):
    """Every pool reads the switch itself, so a bad value raises on every rank.

    A run on a stand-in rank 1 of two raises the ``ValueError`` of
    ``resolve_auto`` before any collective (the stand-in has none to give).
    """
    import defuqumat.scf.driver as driver

    class Rank1:
        rank, size = 1, 2

        def barrier(self, name):
            pass

        def layout(self, nk, costs=None):
            return [np.arange(nk), np.arange(0)]

        def broadcast(self, payload):
            raise AssertionError("a collective was entered")

        broadcast_flag = broadcast

    monkeypatch.setenv(AUTO, "1")
    calc = _calc(ATOM, pseudo_dir)
    with pytest.raises(ValueError, match="auto_checkpoint"):
        driver.run_scf(calc.system, calc.pseudos, pools=Rank1(), conv_thr=1.0e-8)


# -- second read of fc16a8fe ------------------------------------------------

AlAs = (DATA / "qe" / "alas-ldau.in").read_text().replace("4 4 4 0 0 0", "2 2 2 0 0 0")


@pytest.mark.parametrize("where", ["named", "automatic"])
def test_a_resume_measures_ns_distance_from_the_named_seed(where, pseudo_dir,
                                                          tmp_path, monkeypatch):
    """``ns_distance_from_start`` after a resume is from the ``starting_ns`` named.

    AlAs with a U at 2x2x2 from half the default ``ns``: four iterations, then
    the same line again resumes at iteration 5. Measured from the named seed
    the distance stays of the size the first run reached; measured from the
    resumed matrix (``fc16a8fe``) it is the change of two iterations.
    """
    calc = _calc(AlAs, pseudo_dir)
    assert "2 2 2 0 0 0" in AlAs
    seed = 0.5 * np.asarray(calc.calculation.starting_ns())
    if where == "automatic":
        monkeypatch.setenv(AUTO, "on")
        place = {}
    else:
        place = {"checkpoint_dir": tmp_path / "ck"}
    first = _quiet(calc, starting_ns=seed, max_iterations=4, checkpoint_every=1,
                   **place)
    moved = max(first.ns_distance_from_start.values())
    assert moved > 0.1
    again = _quiet(calc, starting_ns=seed, max_iterations=2, checkpoint_every=1,
                   **place)
    assert again.history[0]["iteration"] == 5, "the control did not resume"
    assert max(again.ns_distance_from_start.values()) > 0.5 * moved


def test_a_workflow_scan_leaves_no_folder_of_a_plain_scf(pseudo_dir, tmp_path,
                                                        monkeypatch):
    """A cold spiral scan of two points with the switch on: no digest folder of its own.

    Since step 3c the scan writes ``scan-spiral-<digest>/q_*`` under the root
    (``tests/unit/test_checkpoint_scans.py``) and nothing beside it, so a
    plain SCF at one of its wavevectors never resumes a point. The guard: one
    SCF of the same chain with the switch on writes one digest folder.
    """
    from defuqumat.workflows.spiral import run_spiral_scan

    monkeypatch.setenv(AUTO, "on")
    chain = _calc((DATA / "qe" / "h-chain-spiral.in").read_text(), pseudo_dir)
    q = np.asarray(chain.system.spiral_q, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_spiral_scan(chain.system, chain.pseudos, np.array([q, 0.5 * q]),
                        conv_thr=1.0e-6, max_iterations=2)
    plain = [p for p in _folders(tmp_path / FOLDER) if not p.name.startswith("scan-")]
    assert plain == []
    _quiet(chain, conv_thr=1.0e-6, max_iterations=2)
    plain = [p for p in _folders(tmp_path / FOLDER) if not p.name.startswith("scan-")]
    assert len(plain) == 1


class _Seen(Exception):
    pass


def _spy(monkeypatch, module, seen):
    import inspect

    def spy(*args, **options):
        seen.append(options.get("auto_checkpoint"))
        raise _Seen

    spy.__signature__ = inspect.signature(run_scf)
    monkeypatch.setattr(module, "run_scf", spy)


def test_the_optimizers_hand_their_scfs_the_switch_off(pseudo_dir, monkeypatch):
    """``run_relax``, ``run_vc_relax`` and ``relax_spiral_q`` pass ``auto_checkpoint=False``.

    A spy in place of ``run_scf`` records what the first inner SCF is given and
    stops the run there, even when the caller asked for the switch on.
    """
    import defuqumat.workflows.relax as relax
    import defuqumat.workflows.spiral as spiral
    import defuqumat.workflows.vc_relax as vc_relax

    seen = []
    for module in (relax, vc_relax, spiral):
        _spy(monkeypatch, module, seen)
    calc = _calc(ATOM, pseudo_dir)
    chain = _calc((DATA / "qe" / "h-chain-spiral.in").read_text(), pseudo_dir)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for call in (
                lambda: relax.run_relax(calc.system, calc.pseudos, nstep=1,
                                        auto_checkpoint=True),
                lambda: vc_relax.run_vc_relax(calc.system, calc.pseudos, nstep=1,
                                              auto_checkpoint=True),
                lambda: spiral.relax_spiral_q(chain.system, chain.pseudos, nstep=1,
                                              auto_checkpoint=True),
                lambda: spiral.run_spiral_scan(
                    chain.system, chain.pseudos,
                    np.asarray([chain.system.spiral_q], dtype=float),
                    auto_checkpoint=True)):
            with pytest.raises(_Seen):
                call()
    assert seen == [False, False, False, False]


@pytest.mark.parametrize("name", ["starting_from", "starting_density", "starting_becsum",
                                  "starting_wavefunctions", "starting_tau"])
def test_a_computed_start_takes_no_automatic_folder(name, pseudo_dir, monkeypatch):
    """Each of the five computed starts: no folder, where the cold start has one."""
    from defuqumat.scf.checkpoint import automatic_directory

    monkeypatch.setenv(AUTO, "on")
    calc = _calc(ATOM, pseudo_dir)
    assert automatic_directory(calc.calculation) is not None
    assert automatic_directory(calc.calculation, **{name: np.zeros(3)}) is None


def test_a_computed_density_or_set_of_states_writes_no_folder(pseudo_dir, tmp_path,
                                                             monkeypatch):
    """Two of them through the driver, from a first run made with the switch off."""
    calc = _calc(ATOM, pseudo_dir)
    first = _quiet(calc)
    assert not (tmp_path / FOLDER).exists()
    monkeypatch.setenv(AUTO, "on")
    _quiet(calc, starting_density=first.density, max_iterations=2)
    _quiet(calc, starting_wavefunctions=first.wavefunctions, max_iterations=2)
    assert not (tmp_path / FOLDER).exists()
    _quiet(calc, max_iterations=2)
    assert len(_folders(tmp_path / FOLDER)) == 1


def test_a_named_starting_ns_names_its_own_folder(pseudo_dir, monkeypatch):
    """No seed, 0.5 ns and 0.6 ns: three folders; 0.5 ns + 1e-11: the 0.5 ns folder."""
    from defuqumat.scf.checkpoint import automatic_directory

    monkeypatch.setenv(AUTO, "on")
    calc = _calc(AlAs, pseudo_dir)
    ns = np.asarray(calc.calculation.starting_ns())
    folder = lambda **start: automatic_directory(calc.calculation, **start)  # noqa: E731
    names = {folder(), folder(starting_ns=0.5 * ns), folder(starting_ns=0.6 * ns)}
    assert len(names) == 3 and None not in names
    assert folder(starting_ns=0.5 * ns + 1.0e-11) == folder(starting_ns=0.5 * ns)
    assert folder(starting_ns=0.5 * ns, mixing_fixed_ns=3) not in names


def _truncate(path):
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])


def _old_format(path):
    import json

    with np.load(path, allow_pickle=False) as handle:
        payload = {name: np.asarray(handle[name]) for name in handle.files}
    meta = json.loads(bytes(payload["__meta__"]).decode("utf-8"))
    meta["format"] = 0
    payload["__meta__"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
    scratch = path.with_name("rewritten.npz")
    np.savez(scratch, **payload)
    scratch.replace(path)


@pytest.mark.parametrize("damage", [_truncate, _old_format], ids=["truncated", "format"])
def test_an_unreadable_state_starts_fresh_when_automatic(damage, pseudo_dir, tmp_path,
                                                        monkeypatch):
    """A truncated file or another format: fresh with a warning naming the file.

    The control: the same file in a named directory raises
    ``UnreadableCheckpoint``, a ``ValueError`` whose message names the file.
    The facade agrees with the driver: no resume in the automatic folder.
    """
    import shutil

    from defuqumat.calculator import _has_checkpoint
    from defuqumat.scf.checkpoint import UnreadableCheckpoint

    monkeypatch.setenv(AUTO, "on")
    calc = _calc(ATOM, pseudo_dir)
    _quiet(calc, max_iterations=2)
    (folder,) = _folders(tmp_path / FOLDER)
    damage(folder / SCF_CHECKPOINT)
    named = tmp_path / "named"
    shutil.copytree(folder, named)

    with pytest.raises(UnreadableCheckpoint) as caught:
        _quiet(calc, checkpoint_dir=named, max_iterations=1)
    assert str(named / SCF_CHECKPOINT) in str(caught.value)
    assert not _has_checkpoint(None, calc.calculation, {})

    with pytest.warns(UserWarning, match="automatic directory .* not resumed") as record:
        fresh = _run(calc, max_iterations=1)
    assert any(str(folder) in str(w.message) for w in record)
    assert fresh.history[0]["iteration"] == 1
    # The first write replaced the file: it reads again.
    again = _quiet(calc, max_iterations=1)
    assert again.history[0]["iteration"] == 2


def test_two_writes_never_share_a_scratch_name(tmp_path):
    """The scratch file carries the process id and a random part."""
    from defuqumat.scf.checkpoint import _scratch, _write_npz

    target = tmp_path / SCF_CHECKPOINT
    one, two = _scratch(target), _scratch(target)
    assert one != two
    assert f".{os.getpid()}-" in one.name and one.name.endswith(".partial.npz")
    written = _write_npz(target, {"a": np.zeros(2)})
    assert written.is_file() and written.name.endswith(".partial.npz")
    written.replace(target)
    assert not list(tmp_path.glob("*.partial*"))


def test_rotate_moments_and_turn_sites_are_in_the_fingerprint(pseudo_dir, tmp_path):
    """A file of a run without them is another run's for a run with one of them.

    At their defaults the fingerprint is the one written before, so every older
    file still resumes.
    """
    from defuqumat.scf.checkpoint import (
        CheckpointMismatch, loop_keys, resume_allowed, run_fingerprint)

    calc = _calc(ATOM, pseudo_dir)
    plain = run_fingerprint(calc.calculation)
    assert run_fingerprint(calc.calculation, loop=loop_keys(False, False)) == plain
    assert "rotate_moments" in run_fingerprint(calc.calculation, loop=loop_keys(True))
    assert run_fingerprint(calc.calculation, loop=loop_keys(False, [0])) != plain
    assert (run_fingerprint(calc.calculation, loop=loop_keys(False, [0]))
            != run_fingerprint(calc.calculation, loop=loop_keys(False, True)))

    out = tmp_path / "ck"
    _quiet(calc, checkpoint_dir=out)
    path = out / SCF_CHECKPOINT
    assert resume_allowed(path, calc.calculation, policy="raise")
    for loop, key in ((loop_keys(True), "rotate_moments"),
                      (loop_keys(False, True), "turn_sites")):
        with pytest.raises(CheckpointMismatch) as caught:
            resume_allowed(path, calc.calculation, policy="raise", loop=loop)
        assert caught.value.keys == (key,)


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
