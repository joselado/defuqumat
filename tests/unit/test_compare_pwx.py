"""``tools/compare_pwx.py`` on saved runs: the k matching, the fold and the floor.

The files in ``tests/data/qe/compare_pwx/`` are the runs of ``notes/incompat/xxxiii3.md``
(D22, 2026-11-27): ``pw.x`` 7.5's XML and text output, gzipped, and this code's
states as the harness saved them. ``ni-1e13`` is fcc Ni with spin-orbit coupling at
``conv_thr = 1e-13``, whose two wedges share 19 of 30 points; ``ni-1e12`` is the
same cell at 1e-12 under both noncollinear GGA forms; ``co-1e13`` is hcp Co at
1e-13, where both codes stall on the Kubler floor. Paths to the machine they ran
on were replaced by relative ones; no number was touched.

The record's row for ``'kubler'`` at 1e-13 is 1.8e-6 eV max and 4.1e-7 median at
the 19 shared points, the lowest 22 bands, the 11 others folded to 1.7e-6.
Reading and comparing takes well under a second; nothing here runs an SCF.
"""

import importlib.util
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tests" / "data" / "qe" / "compare_pwx"
SAVES = sorted((ROOT / "tests" / "data" / "qe" / "save").glob("*/data-file-schema.xml"))

_spec = importlib.util.spec_from_file_location("compare_pwx", ROOT / "tools" / "compare_pwx.py")
C = importlib.util.module_from_spec(_spec)
sys.modules["compare_pwx"] = C  # dataclasses look their module up there
_spec.loader.exec_module(C)


def nickel(tag="1e13", arm="kubler"):
    ref = C.read_pwx(DATA / f"ni-{tag}.xml.gz", text_output=DATA / f"ni-{tag}.out.gz")
    ours = C.load_state(DATA / f"ni-{tag}-{arm}.npz", conv_thr=float(tag.replace("1e", "1e-")))
    return ref, ours


def permuted(state, order):
    state = deepcopy(state)
    state.k, state.weights = state.k[order], state.weights[order]
    state.eigenvalues = state.eigenvalues[:, order]
    return state


@pytest.mark.parametrize("path", SAVES, ids=[p.parent.name for p in SAVES])
def test_every_committed_pwx_xml_reads(path):
    """LSDA, noncollinear, spin-orbit, Gamma-only, unpolarised: shapes and operations hold."""
    state = C.read_pwx(path)
    nchannel, nk, nbnd = state.eigenvalues.shape
    lsda = "<lsda>true</lsda>" in path.read_text()
    assert nchannel == (2 if lsda else 1)
    assert state.k.shape == (nk, 3) and state.occupations.shape == state.eigenvalues.shape
    assert abs(state.weights.sum() - 1) < 1e-12
    assert state.status.converged and state.status.last_accuracy < state.status.conv_thr
    to_crystal = np.linalg.inv(state.reciprocal.T)
    for op in state.symmetries:
        r = op.rotation
        assert np.allclose(r @ r.T, np.eye(3), atol=1e-8), op.name
        s = to_crystal @ r @ state.reciprocal.T
        assert np.allclose(s, np.round(s), atol=1e-8), op.name
    assert any(op.crystal for op in state.symmetries)


def test_the_nickel_row_of_the_record():
    ref, ours = nickel()
    c = C.compare(ref, ours, bands=22)
    assert (len(c.pairs), len(c.ref_only), len(c.ours_only)) == (19, 11, 11)
    assert all(f.kind == "crystal" for f in c.folds)
    assert sorted(f.ours for f in c.folds) == sorted(c.ours_only)
    assert c.max == pytest.approx(1.81e-6, rel=0.01)
    assert c.median == pytest.approx(4.12e-7, rel=0.01)
    assert c.fold_max == pytest.approx(1.71e-6, rel=0.01)
    assert c.energy_difference == pytest.approx(-1.08e-8, rel=0.02)
    assert c.magnetization_difference == pytest.approx(2.0e-7, rel=0.05)
    assert [f.kind for f in c.floors] == ["converged", "converged"]
    assert "at the convergence noise" in c.verdict()
    assert "1.81e-06" in c.table()
    assert C.compare(ref, ours).bands == 22  # nbnd 26 less the four last to converge


def test_the_order_of_this_codes_points_does_not_matter():
    ref, ours = nickel()
    order = np.random.default_rng(0).permutation(len(ours.k))
    a, b = C.compare(ref, ours, bands=22), C.compare(ref, permuted(ours, order), bands=22)
    assert (a.max, a.median, a.fold_max) == (b.max, b.median, b.fold_max)
    assert len(b.pairs) == 19


def test_a_fold_that_does_not_verify_is_said():
    ref, ours = nickel()
    image = C.compare(ref, ours, bands=22).folds[0].ours
    ours.eigenvalues[:, image, 3] += 1e-3  # Ry: the image no longer has the pw.x point's bands
    c = C.compare(ref, ours, bands=22)
    assert c.max == pytest.approx(1.81e-6, rel=0.01)  # the shared points are untouched
    assert c.fold_max > 1e-2
    assert "a fold does not verify" in c.verdict()


def test_a_fold_outside_the_magnetic_group_does_not_verify():
    """The eigenvalue check is what tells a symmetry from an operation of the lattice.

    The 11 points fold onto this code's wedge by the four-fold axis along the
    moment. Without it (and the other rotations of the group) only the lattice's
    operations reach the wedge, which spin-orbit coupling with the moment along z
    does not keep: the best of their images reads 1.5e-2 to 0.18 eV, and the
    verdict says so.
    """
    ref, ours = nickel()
    assert all("[0,0,-1]" in f.operation or "[0,0,1]" in f.operation
               for f in C.compare(ref, ours, bands=22).folds)
    ref.symmetries = [op for op in ref.symmetries
                      if not op.crystal or op.name in ("identity", "inversion")]
    c = C.compare(ref, ours, bands=22)
    assert all(f.kind == "lattice" for f in c.folds)
    assert c.fold_max > 1e-2
    assert "a fold does not verify" in c.verdict()
    assert "lattice fold" in c.table()


def test_a_time_reversed_operation_folds_with_k_to_minus_k():
    """A synthetic wedge on the nickel cell with the group cut to {E, C2x T}.

    One point of this code's list is replaced by -C2x k, its image under the
    antiunitary operation. It folds by that operation with k -> -k; with the
    time-reversal flag cleared, no crystal operation reaches it.
    """
    ref = nickel()[0]
    c2x = next(op for op in ref.symmetries if op.name == "180 deg rotation - cart. axis [1,0,0]")
    assert c2x.time_reversal and c2x.crystal
    keep = [op for op in ref.symmetries if op.name == "identity" or op is c2x or not op.crystal]
    to_crystal = np.linalg.inv(ref.reciprocal)

    def same(a, b):
        d = (a - b) @ to_crystal
        return np.abs(d - np.round(d)).max() < 1e-6

    i = next(i for i, k in enumerate(ref.k)
             if not any(same(-c2x.rotation @ k, q) for q in ref.k)
             and not same(c2x.rotation @ k, -c2x.rotation @ k))
    ours = deepcopy(ref)
    ours.code, ours.symmetries = "defuqumat", []
    ours.k[i] = -c2x.rotation @ ref.k[i]
    ref.symmetries = keep
    (fold,) = C.compare(ref, ours, bands=22).folds
    assert (fold.kind, fold.sign, fold.ours) == ("crystal", -1, i) and fold.gap == 0.0
    c2x.time_reversal = False
    (fold,) = C.compare(ref, ours, bands=22).folds
    assert fold.kind != "crystal"


def test_a_saved_state_reads_back_with_its_history():
    co = C.read_pwx(DATA / "co-1e13.xml.gz", text_output=DATA / "co-1e13.out.gz")
    co.code = "defuqumat"
    path = C.save_state(co, Path(pytest.importorskip("tempfile").mkdtemp()) / "co.npz")
    back = C.load_state(path)
    assert back.status.accuracy == co.status.accuracy
    assert (back.status.conv_thr, back.status.converged, back.status.iterations) == \
        (co.status.conv_thr, False, 100)
    assert np.array_equal(back.eigenvalues, co.eigenvalues) and back.energy == co.energy
    assert np.array_equal(back.magnetization, co.magnetization)
    assert C.scf_floor(back.status).kind == "floor"


def test_a_floor_reads_as_a_floor_and_a_descent_as_converged():
    co = C.read_pwx(DATA / "co-1e13.xml.gz", text_output=DATA / "co-1e13.out.gz")
    assert co.status.iterations == 100 and not co.status.converged
    floor = C.scf_floor(co.status)
    assert floor.kind == "floor"
    assert floor.start == 16 and floor.low == pytest.approx(6.1e-11)
    assert floor.high == pytest.approx(3.9e-9)
    assert C.scf_floor(nickel()[0].status).kind == "converged"

    # The guard on each side of the line: a descent that ran out of iterations,
    # and a run that met conv_thr only on a floor's bounce.
    descent = C.ScfStatus(conv_thr=1e-13, converged=False, iterations=12,
                          accuracy=[10.0 ** -e for e in range(1, 13)])
    assert C.scf_floor(descent).kind == "not converged"
    slow = [1e-4 * 0.7 ** n for n in range(30)]  # less than a decade in any five
    assert C.scf_floor(C.ScfStatus(conv_thr=1e-13, converged=False, iterations=30,
                                   accuracy=slow)).kind == "not converged"
    assert C.scf_floor(C.ScfStatus(conv_thr=slow[-1] * 1.01, converged=True, iterations=30,
                                   accuracy=slow)).kind == "converged"
    bounce = C.ScfStatus(conv_thr=1e-10, converged=True, iterations=12,
                         accuracy=[1e-6, 1e-8, 3e-10, 5e-10, 2e-10, 4e-10, 3e-10, 2e-10,
                                   6e-10, 3e-10, 2e-10, 9e-11])
    assert C.scf_floor(bounce).kind == "converged on a floor"

    # The harness state has no history: it cannot be called a floor, and says so.
    ours = C.load_state(DATA / "co-1e13-kubler.npz", conv_thr=1e-13)
    verdict = C.scf_floor(ours.status)
    assert verdict.kind == "not converged" and "not recorded" in verdict.text
    c = C.compare(co, ours)
    assert len(c.pairs) == 6 and not c.folds
    assert "FLOOR" in c.verdict() and "(unconverged)" in c.table()


def test_a_text_output_of_another_run_is_refused():
    with pytest.raises(ValueError, match="is not the run of"):
        C.read_pwx(DATA / "ni-1e13.xml.gz", text_output=DATA / "co-1e13.out.gz")


def test_the_other_functional_reads_as_a_cause_and_kubler_as_noise():
    """The A/B of the record at 1e-12: 'grad_m' 3.9e-4 eV, 'kubler' 1.6e-5 eV."""
    gradm = C.compare(*nickel("1e12", "gradm"), bands=22)
    kubler = C.compare(*nickel("1e12", "kubler"), bands=22)
    assert gradm.max == pytest.approx(3.9e-4, rel=0.05)
    assert kubler.max == pytest.approx(1.6e-5, rel=0.05)
    assert "a cause to find" in gradm.verdict()
    assert "a cause to find" not in kubler.verdict()


def test_overrides_go_into_system_and_refuse_a_duplicate():
    text = (DATA / "ni-1e13.in").read_text()
    new = C.set_keywords(text, {"noncollinear_gga": "kubler"})
    from defuqumat.io.pwin import parse_pw_input

    assert parse_pw_input(new).namelists["system"]["noncollinear_gga"] == "kubler"
    with pytest.raises(ValueError, match="already set"):
        C.set_keywords(text, {"lspinorb": False})
    moved = C.set_keywords(text, {"prefix": "x", "outdir": "/tmp/y/"}, namelist="control",
                           replace=True)
    control = parse_pw_input(moved).namelists["control"]
    assert (control["prefix"], control["outdir"]) == ("x", "/tmp/y/")
    assert control["calculation"] == "scf"
