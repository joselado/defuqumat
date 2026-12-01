"""The iron pair released from 90 degrees with ``turn_sites`` (Stage 6d, slow).

``notes/spin-orbital/stage6/TURN-RECORD.md``, cell A: the state held at 90 degrees by
``'atomic fsm direction'`` under Elk's mixer, released into the free system, reaches
the ferromagnet with the per-atom turn (26 iterations on D22, arm A2) as the plain
Anderson run does (19, arm A0). About two minutes on one core: the held state is 71
iterations, the ferromagnet 16, the released run 36.
"""

from pathlib import Path

import numpy as np
import pytest

from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.scf.driver import run_scf
from defuqumat.system import build_system

pytestmark = [pytest.mark.regression, pytest.mark.slow]

DATA = Path(__file__).resolve().parents[1] / "data"


def _system(text, rows):
    system = build_system(parse_pw_input(text + "STARTING_MOMENTS\n" + rows))
    return system, tuple(read_upf(DATA / "pseudo" / s.pseudo_file)
                         for s in system.structure.species)


def test_the_released_iron_pair_reaches_the_ferromagnet_with_turns():
    base = (DATA / "qe" / "fe2-canted-nosoc.in").read_text()
    held_text = base.replace("    nosym = .true.\n", "    nosym = .true.\n"
                             "    constrained_magnetization = 'atomic fsm direction'\n"
                             "    lambda = 0.02\n")
    rows = "  1.868 0 0\n  0 1.868 0\n"
    system, pseudos = _system(held_text, rows)
    held = run_scf(system, pseudos, conv_thr=1e-9, mixing_mode="adaptive",
                   mixing_beta=0.05, max_iterations=200)
    assert held.converged
    system, pseudos = _system(base, "  0 1.868 0\n  0 1.868 0\n")
    reference = run_scf(system, pseudos, conv_thr=1e-11, max_iterations=60)
    system, pseudos = _system(base, rows)
    released = run_scf(system, pseudos, starting_density=held.density,
                       starting_becsum=tuple(held.becsum), turn_sites=True,
                       conv_thr=1e-10, max_iterations=80)
    energies = np.array([h["total_energy"] for h in released.history])
    inside = np.abs(energies - reference.total_energy) < 1e-8
    assert released.converged and inside[-1]
    assert np.nonzero(~inside)[0][-1] + 2 <= 40
    assert any("site_turn" in h for h in released.history)
