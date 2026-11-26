"""``becsum_conv_thr``: the change of ``becsum`` as a second stop condition.

``accuracy``, the number ``conv_thr`` is compared with, cannot see the PAW
one-centre half of ``becsum`` (``OPEN.md`` Y2), and neither can ``pw.x``'s,
whose ``paw_ddot`` term is commented out (``scf_mod.f90:843``). The norm of
``becsum_out - becsum_in`` is on every log line and on ``scf.history``; with
this option the loop also waits for it. Asked for by the Fe2S2 spiral project,
where a PAW run converged at ``conv_thr = 1e-8`` still moved its energy by
0.3 mRy in the last step.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo.upf import read_upf
from defuqumat.scf.driver import run_scf
from defuqumat.system.builder import build_system

PSEUDO = Path(__file__).resolve().parents[1] / "data" / "pseudo"

_SILICON = """&control
  calculation = 'scf'
/
&system
  ibrav = 2, celldm(1) = 10.2, nat = 2, ntyp = 1,
  ecutwfc = 15.0, ecutrho = 120.0
/
&electrons
/
ATOMIC_SPECIES
 Si 28.086 {pseudo}
ATOMIC_POSITIONS crystal
 Si 0.00 0.00 0.00
 Si 0.25 0.25 0.25
K_POINTS automatic
 2 2 2 0 0 0
"""


def _system(pseudo):
    system = build_system(parse_pw_input(_SILICON.format(pseudo=pseudo)))
    return system, tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)


def test_the_loop_waits_for_becsum_when_asked():
    system, pseudos = _system("Si.pbe-n-kjpaw_psl.0.1.UPF")
    plain = run_scf(system, pseudos, conv_thr=1e-6)
    held = run_scf(system, pseudos, conv_thr=1e-6, becsum_conv_thr=1e-7)
    last = plain.history[-1]["becsum_accuracy"]
    # The alternative: without the option the loop stops with becsum still
    # moving above the threshold, so the test below could not pass by chance.
    assert last > 1e-7
    assert held.converged and held.iterations > plain.iterations
    assert held.history[-1]["becsum_accuracy"] < 1e-7


def test_becsum_conv_thr_is_refused_where_it_could_not_act():
    system, pseudos = _system("Si.pz-vbc.UPF")
    with pytest.raises(ValueError, match="ultrasoft or PAW"):
        run_scf(system, pseudos, conv_thr=1e-6, becsum_conv_thr=1e-7)
    system, pseudos = _system("Si.pbe-n-kjpaw_psl.0.1.UPF")
    with pytest.raises(NotImplementedError, match="mixing loop"):
        run_scf(system, pseudos, conv_thr=1e-6, becsum_conv_thr=1e-7,
                scf_solver="newton-krylov")
