"""Relaxing the angle between two sublattices with the constraining torque.

The search is checked on a closed form, ``E(phi) = -J cos(phi - phi*)``, whose
torque ``J sin(phi - phi*)`` it must take to zero at ``phi*`` from either side;
the workflow's refusals are checked on a built system with no SCF. The SCF case,
the canted iron pair relaxing to the ferromagnet, is the slow test.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo.upf import read_upf
from defuqumat.system.builder import build_system
from defuqumat.workflows.sublattice import relax_sublattice_angle, secant_angle_search

ROOT = Path(__file__).resolve().parents[2]
PSEUDO = ROOT / "tests" / "data" / "pseudo"
IRON = (ROOT / "tests" / "data" / "qe" / "fe2-canted-nosoc.in").read_text()


def _iron(constraint="atomic fsm direction", rows="  1.868 0 0\n  0 1.868 0\n"):
    text = IRON.replace("    nosym = .true.\n", "    nosym = .true.\n"
                        f"    constrained_magnetization = '{constraint}'\n    lambda = 0.02\n")
    system = build_system(parse_pw_input(text + "STARTING_MOMENTS\n" + rows))
    return system, tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)


@pytest.mark.parametrize("start", [0.0, 2.5, -2.0])
def test_the_secant_finds_the_stationary_angle_of_a_cosine(start):
    target, coupling = np.radians(-90.0), 0.06

    def evaluate(phi):
        return (-coupling * np.cos(phi - target), coupling * np.sin(phi - target), None)

    phi, energy, torque, converged, history, _ = secant_angle_search(
        evaluate, start, np.radians(20.0), 1e-8, 20)
    assert converged and abs(torque) < 1e-8
    assert np.cos(phi - target) == pytest.approx(1.0, abs=1e-12)
    assert energy == pytest.approx(-coupling, abs=1e-12)
    assert len(history) <= 12


def test_the_secant_says_when_it_ran_out_of_steps():
    def evaluate(phi):
        return (-np.cos(phi), np.sin(phi), None)

    *_, converged, history, _ = secant_angle_search(evaluate, 2.0, 0.01, 1e-12, 3)
    assert not converged and len(history) == 3


def test_the_workflow_refuses_what_gives_no_torque():
    system, pseudos = _iron(constraint="atomic fsm")
    with pytest.raises(ValueError, match="atomic fsm direction"):
        relax_sublattice_angle(system, pseudos, [1])
    system, pseudos = _iron(rows="  1.868 0 0\n  0 0 0\n")
    with pytest.raises(ValueError, match="zero STARTING_MOMENTS row"):
        relax_sublattice_angle(system, pseudos, [1])


@pytest.mark.parametrize("hubbard,advice", [
    ("HUBBARD {atomic}\nU Fe-3d 3.0\n", "lambda = 0.2"),
    ("", "mixing_beta = 0.05"),
])
def test_an_unconverged_held_scf_names_the_gain_when_there_is_a_u(monkeypatch, hubbard, advice):
    """``OPEN.md`` Part XXXVIII item 1: with a U the gain, not the mixer, decided it.

    The SCF is replaced by one that does not converge, so only the message is
    tested; the numbers it quotes are the record's.
    """
    from types import SimpleNamespace

    import defuqumat.scf.driver as driver

    system, pseudos = _iron(rows="  1.868 0 0\n  0 1.868 0\n" + hubbard)
    assert (system.hubbard is not None) == bool(hubbard)
    monkeypatch.setattr(driver, "run_scf",
                        lambda *a, **k: SimpleNamespace(converged=False))
    with pytest.raises(RuntimeError, match="did not converge") as caught:
        relax_sublattice_angle(system, pseudos, [1])
    assert advice in str(caught.value)
    if not hubbard:
        assert "lambda = 0.2" not in str(caught.value)


@pytest.mark.slow
def test_the_canted_iron_pair_relaxes_to_the_ferromagnet():
    """Measured 2026-11-26 (209 s): six constrained SCFs, the torque 0.0632,
    0.0587, 0.0206, 0.0053, 5.4e-4 and 9e-6 Ry per radian, ending at -89.99
    degrees. The lengths ended at 2.58 and 1.34 mu_B, another solution 7.5 mRy
    above the free ferromagnet, which the docstring of the workflow states."""
    system, pseudos = _iron()
    result = relax_sublattice_angle(system, pseudos, [1], step=np.radians(20.0),
                                    torque_tol=1e-4, max_steps=10)
    assert result.converged
    assert np.degrees(result.angle) == pytest.approx(-90.0, abs=0.05)
