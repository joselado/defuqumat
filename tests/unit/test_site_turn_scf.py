"""The per-atom turn of Stage 6d inside the SCF (``run_scf(turn_sites=...)``).

``notes/spin-orbital/stage6/TURN-DESIGN.md``, "Tests", the part with an SCF of a
few iterations: the torque against a central difference of the one-shot
Harris-Foulkes energy (grid, spiral phase, PAW and Hubbard shares), the fixed
point, the sign in a run, the mask, the wiring of the mixer's history, and the
projection on a density the code produced.

The iron pair of ``fe2-canted-nosoc.in`` costs about one second an iteration
after compiling, the hydrogen spiral a third of that, the oxygen chains about
two. The converged iron states are module fixtures, built once.
"""

from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
import pytest

from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.scf import site_turn as site_turn_module
from defuqumat.scf.driver import Calculation, run_scf
from defuqumat.scf.mixing import AndersonMixer
from defuqumat.scf.site_turn import SiteTurn, turned_start
from defuqumat.system import build_system

#: Slow by the gate's rule (``test-runs``): each test is an identity above five
#: seconds, the module's states cost about 20 s to build, and the file about 210 s
#: on this workstation. Each of its twelve tests passed in its final form on
#: 2026-11-30, in three runs of parts of the file before it was marked slow (the
#: code at 8d5e8fa0 to 371124f4). Since then the projected gradient moved into one
#: function (8ee41cca, the same arithmetic), the default torque threshold became
#: sqrt(conv_thr) (the fixed-point test passes conv_thr = 1e-10 for it) and the
#: PAW sphere warning was added; the file has not run since, by the rule on slow
#: tests. The pieces, the wiring and every refusal stay in the gate in
#: ``test_site_turn.py`` and ``test_site_turn_wiring.py``.
pytestmark = [pytest.mark.unit, pytest.mark.slow]

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tests" / "data"


#: What the projection removes from a 0.3 rad turn of one iron atom, relative to
#: the largest |m|, and how far it moves a site moment (mu_B). Measured on
#: 2026-11-30: 6.2e-5 and 2.1e-6, with 2.6e-7 of the raw change outside the dense
#: list; the bounds are about three times above.
REMOVED_BOUND = 2.0e-4
MOVED_BOUND = 6.0e-6


@pytest.fixture(autouse=True)
def _clear():
    yield
    jax.clear_caches()


def _cell(text):
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(DATA / "pseudo" / s.pseudo_file)
                    for s in system.structure.species)
    return system, pseudos


def _state(result):
    return SimpleNamespace(density=result.density, becsum=tuple(result.becsum),
                           ns=getattr(result, "ns", None))


def _angle(moments):
    m = np.asarray(moments, dtype=float)
    c = m[0] @ m[1] / np.linalg.norm(m[0]) / np.linalg.norm(m[1])
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


@pytest.fixture(scope="module")
def iron():
    """The ferromagnet along y, and the same with atom 1 turned 20 degrees about z."""
    text = ((DATA / "qe" / "fe2-canted-nosoc.in").read_text()
            + "STARTING_MOMENTS\n  0 1.868 0\n  0 1.868 0\n")
    system, pseudos = _cell(text)
    calculation = Calculation(system, pseudos)
    fm = run_scf(system, pseudos, calculation=calculation, conv_thr=1e-11,
                 max_iterations=60)
    assert fm.converged
    omegas = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, np.radians(20.0)]])
    rho, becsum, _ = turned_start(calculation, _state(fm), omegas)
    return SimpleNamespace(system=system, pseudos=pseudos, calculation=calculation,
                           fm=fm, rho=rho, becsum=becsum)


def _run(cell, **options):
    options.setdefault("conv_thr", 1e-13)
    return run_scf(cell.system, cell.pseudos, calculation=cell.calculation,
                   starting_density=options.pop("rho", cell.rho),
                   starting_becsum=options.pop("becsum", cell.becsum), **options)


def test_the_displaced_start_is_twenty_degrees_off(iron):
    moments = iron.calculation.site_moments(iron.rho)[1]
    assert abs(_angle(moments) - 20.0) < 0.2


def test_the_projection_is_the_identity_on_a_density_of_the_code(iron):
    """``project`` of a density the code produced returns it, real, to round-off."""
    turn = SiteTurn(iron.calculation, (0, 1))
    rho = np.asarray(iron.fm.density)
    back = np.asarray(turn.project(rho))
    assert np.isrealobj(back)
    assert np.abs(back[1:] - rho[1:]).max() < 1e-12 * np.abs(rho[1:]).max()


def _outside(field, index):
    """The largest Fourier coefficient of ``field`` outside the list ``index``."""
    box = np.fft.fftn(np.asarray(field), axes=(-3, -2, -1)) / np.prod(field.shape[-3:])
    flat = box.reshape(box.shape[0], -1)
    mask = np.ones(flat.shape[1], dtype=bool)
    mask[np.asarray(index)] = False
    return float(np.abs(flat[:, mask]).max())


def test_the_projection_of_a_turn_keeps_the_change_on_the_dense_sphere(iron):
    """A turn of 0.3 rad of one atom: the projected change has nothing outside the
    dense list, the raw one has, and the site moments move by little."""
    from defuqumat.scf.site_turn import rotation_field, turn_density

    turn = SiteTurn(iron.calculation, (0, 1))
    rho = np.asarray(iron.fm.density)
    omegas = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.3]])
    raw = np.asarray(turn_density(rho, rotation_field(turn.weights.weights, omegas)))
    projected = np.asarray(turn.turn_grid(rho, omegas))
    index = np.asarray(iron.calculation.basis.dense.fft_index)
    outside_raw = _outside(raw[1:] - rho[1:], index)
    outside = _outside(projected[1:] - rho[1:], index)
    removed = np.abs(projected - raw)[1:].max() / np.abs(raw[1:]).max()
    moved = np.abs(turn.site_moments(projected) - turn.site_moments(raw)).max()
    print("outside raw", outside_raw, "projected", outside, "removed", removed,
          "site moments moved", moved)
    assert outside < 1e-14 * np.abs(rho[1:]).max()
    assert outside_raw > 1e3 * max(outside, 1e-18)
    assert removed < REMOVED_BOUND
    assert moved < MOVED_BOUND


def test_a_converged_state_takes_no_turn_and_gives_the_plain_numbers(iron):
    # A first diagonalisation at 1e-10: from atomic orbitals at the default 1e-2
    # the first output is the eigensolver's noise, whose torque is a real
    # residual of that input and is stepped on.
    # The noise of the torque at the fixed point, 3.8e-7 to 4.1e-7 Ry/rad, is set by
    # this first threshold. conv_thr = 1e-10, at which the ferromagnet was well
    # converged (1e-11), gives the default torque threshold sqrt(1e-10) = 1e-5.
    start = dict(rho=iron.fm.density, becsum=tuple(iron.fm.becsum), max_iterations=3,
                 diago_thr_init=1e-10, conv_thr=1e-10)
    plain = _run(iron, **start)
    turned = _run(iron, turn_sites=True, **start)
    print("torque at the fixed point", [h["site_torque_max"] for h in turned.history])
    assert all("site_turn" not in h for h in turned.history)
    assert max(h["site_torque_max"] for h in turned.history) < 1e-6  # measured 4.1e-7
    for a, b in zip(plain.history, turned.history):
        assert abs(a["total_energy"] - b["total_energy"]) < 1e-12
        assert a["accuracy"] == b["accuracy"]


def test_the_turn_closes_the_displaced_pair_onto_the_ferromagnet(iron):
    result = _run(iron, turn_sites=True, conv_thr=1e-10, max_iterations=80)
    assert result.converged
    assert any("site_turn" in h for h in result.history)
    assert abs(result.total_energy - iron.fm.total_energy) < 1e-8
    assert _angle(result.site_moments) < 0.05
    assert result.site_torques is not None


def test_with_every_atom_masked_the_run_is_the_plain_run(iron):
    plain = _run(iron, max_iterations=5)
    masked = _run(iron, turn_sites=True, site_moment_min=100.0, max_iterations=5)
    assert all("site_turn" not in h for h in masked.history)
    for a, b in zip(plain.history, masked.history):
        assert a["accuracy"] == b["accuracy"]


def _angles_after_turns(iron, turns=3):
    result = _run(iron, turn_sites=True, site_turn_start=10.0, max_iterations=turns + 1)
    assert sum("site_turn" in h for h in result.history) >= turns
    return [_angle(h["site_moments"]) for h in result.history]


def test_the_sign_of_the_step_closes_the_angle_and_the_other_sign_opens_it(
        iron, monkeypatch):
    right = _angles_after_turns(iron)
    monkeypatch.setattr(site_turn_module, "TURN_SIGN", -1.0)
    wrong = _angles_after_turns(iron)
    assert right[-1] < right[0] - 2.0
    assert wrong[-1] > right[-1] + 2.0


def test_the_torque_is_minus_the_derivative_of_the_one_shot_energy(iron):
    """``T_a`` against the central difference of ``E_HF`` under ``turned_start``.

    LSDA, so the torque is the exact gradient. Fails on the sign, on another
    atom's weight, and on ``m_out`` used for a field that is not parallel.
    """
    shot = dict(max_iterations=1, diago_thr_init=1e-11)
    torque = np.asarray(_run(iron, turn_sites=True, **shot).history[0]["site_torques"])
    h = 1e-3
    state = SimpleNamespace(density=iron.rho, becsum=iron.becsum, ns=None)
    misses = []
    for atom, axis in ((0, 2), (1, 2), (0, 0)):
        energies = []
        for sign in (1.0, -1.0):
            omegas = np.zeros((2, 3))
            omegas[atom, axis] = sign * h
            rho, becsum, _ = turned_start(iron.calculation, state, omegas)
            energies.append(_run(iron, rho=rho, becsum=becsum, **shot)
                            .history[0]["total_energy"])
        derivative = (energies[0] - energies[1]) / (2 * h)
        misses.append(abs(derivative + torque[atom, axis]))
        print("atom", atom, "axis", axis, "dE/dw", derivative, "-T", -torque[atom, axis])
        assert abs(torque[atom, axis]) > 1e-4 or axis == 0
    # Measured 2026-11-30: 1.2e-8 and 1.0e-8 on torques of 6.2e-3 (2e-6 of it),
    # 1.6e-9 on the axis along x; the bound is ten times the largest.
    assert max(misses) < 2e-5 * np.abs(torque).max()


def test_the_history_s_fit_vectors_are_those_of_its_packed_residuals(iron, monkeypatch):
    """The unpacking of a turn's ``refit`` agrees with ``_mix``'s packing.

    After every turn the newest fit vector, computed by ``_mix`` from the
    structured residual, equals the ``refit`` of the packed residual it stored.
    """
    seen = {"refit": None, "checks": 0, "length": []}
    rotate = AndersonMixer.rotate_history
    mix = AndersonMixer.mix

    def spy_rotate(self, *args, **kwargs):
        before = len(self._residuals)
        rotate(self, *args, **kwargs)
        seen["refit"] = kwargs.get("refit")
        seen["length"].append((before, len(self._residuals)))

    def spy_mix(self, *args, **kwargs):
        out = mix(self, *args, **kwargs)
        if seen["refit"] is not None and self._fits:
            np.testing.assert_allclose(seen["refit"](self._residuals[-1]),
                                       self._fits[-1], rtol=1e-12, atol=1e-14)
            seen["checks"] += 1
        return out

    monkeypatch.setattr(AndersonMixer, "rotate_history", spy_rotate)
    monkeypatch.setattr(AndersonMixer, "mix", spy_mix)
    _run(iron, turn_sites=True, site_turn_start=10.0, max_iterations=6)
    assert seen["checks"] >= 3
    assert all(before == after for before, after in seen["length"])


# -- spirals: the phase, the Hubbard share and the PAW share --------------------

def _spiral(name, replace=(), extra="", iterations=4):
    """A spiral input that is not self-consistent, and its second atom 25 degrees on.

    A few iterations from the atoms: the derivative test needs an input with a
    residual, not a converged one, and the hydrogen chain loses its moment when
    it converges (4e-5 mu_B at 1e-9).
    """
    text = (DATA / "qe" / name).read_text()
    for old, new in replace:
        assert old in text
        text = text.replace(old, new)
    system, pseudos = _cell(text + extra)
    calculation = Calculation(system, pseudos)
    with pytest.warns(RuntimeWarning, match="without converging"):
        reference = run_scf(system, pseudos, calculation=calculation, conv_thr=1e-12,
                            max_iterations=iterations)
    omegas = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, np.radians(25.0)]])
    rho, becsum, ns = turned_start(calculation, _state(reference), omegas)
    return SimpleNamespace(system=system, pseudos=pseudos, calculation=calculation,
                           rho=rho, becsum=becsum, ns=ns, reference=reference)


def _phase_difference(cell, switch=None, monkeypatch=None):
    """``(dE/dphi_1 by central difference, T_1z)`` at the displaced spiral."""
    shot = dict(max_iterations=1, diago_thr_init=1e-11)
    if cell.ns is not None:
        shot["starting_ns"] = cell.ns
    if switch is not None:
        monkeypatch.setattr(site_turn_module, switch, False)
    torque = np.asarray(_run(cell, turn_sites=True, **shot).history[0]["site_torques"])
    state = SimpleNamespace(density=cell.rho, becsum=cell.becsum, ns=cell.ns)
    h = 1e-3
    energies = []
    for sign in (1.0, -1.0):
        omegas = np.zeros((2, 3))
        omegas[1, 2] = sign * h
        rho, becsum, ns = turned_start(cell.calculation, state, omegas)
        options = dict(shot)
        if ns is not None:
            options["starting_ns"] = ns
        energies.append(_run(cell, rho=rho, becsum=becsum, **options)
                        .history[0]["total_energy"])
    return (energies[0] - energies[1]) / (2 * h), torque[1, 2]


def test_the_spiral_phase_torque_is_minus_the_derivative_of_the_energy():
    """On the ultrasoft oxygen chain at q = b3/4: the phase of the second atom."""
    cell = _spiral("o2-chain-spiral-us.in")
    moments = np.linalg.norm(np.asarray(cell.reference.site_moments), axis=1)
    assert moments.min() > 0.1
    derivative, torque = _phase_difference(cell)
    print("spiral phase: dE/dphi", derivative, "-T_z", -torque)
    assert abs(torque) > 1e-4
    # Measured 2026-11-30: 4.2e-7 of the torque.
    assert abs(derivative + torque) < 1e-5 * abs(torque)


def test_the_hubbard_share_is_needed_on_a_spiral_with_a_u(monkeypatch):
    cell = _spiral("h2-chain-spiral.in", extra="HUBBARD {atomic}\nU H-1s 4.0\n")
    derivative, torque = _phase_difference(cell)
    _, without = _phase_difference(cell, "HUBBARD_SHARE", monkeypatch)
    print("hubbard: dE/dphi", derivative, "-T_z", -torque, "without the share", -without)
    assert abs(torque) > 1e-5
    # Measured 2026-11-30: 3.2e-7 of the torque, and 36 per cent without the share.
    assert abs(derivative + torque) < 1e-5 * abs(torque)
    # The share switched off misses by a recorded amount (see the record).
    assert abs(derivative + without) > 10 * abs(derivative + torque)


def test_the_paw_share_is_needed_on_a_paw_spiral(monkeypatch):
    """LDA on the PAW spheres, which turns as a vector: the share is the exact one."""
    cell = _spiral("o2-chain-spiral-us.in",
                   replace=(("O.pz-rrkjus.UPF", "O.pz-kjpaw.UPF"),))
    derivative, torque = _phase_difference(cell)
    _, without = _phase_difference(cell, "PAW_SHARE", monkeypatch)
    print("paw: dE/dphi", derivative, "-T_z", -torque, "without the share", -without)
    assert abs(torque) > 1e-4
    # Measured 2026-11-30: 1.4e-5 of the torque, and 72 per cent without the share.
    assert abs(derivative + torque) < 1e-4 * abs(torque)
    assert abs(derivative + without) > 10 * abs(derivative + torque)
