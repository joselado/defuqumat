"""The torque in cell C's own regime, against the one-shot energy (second read).

Cell C of the record is the two-oxygen chain on ``O.pbe-kjpaw.UPF`` with
``HUBBARD {ortho-atomic}`` and ``U O-2p 4.0`` at q = b3/4, PBE under the default
``'grad_m'``. No test checks the torque there: the PAW share was checked on LDA,
the Hubbard share with ``{atomic}`` on LDA hydrogen, the ``'grad_m'`` miss on the
ultrasoft PBE chain. Here: a few iterations from atoms, the second atom turned by
25 degrees about the spiral axis (``turned_start``), and the phase torque against
the central difference of the one-shot Harris-Foulkes energy, with each share
switched off in turn to see what it is worth.

    PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage6/review_turn/ctorque.py
"""
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np

warnings.simplefilter("ignore")

import defuqumat  # noqa: E402
from defuqumat.io.pwin import parse_pw_input  # noqa: E402
from defuqumat.pseudo import read_upf  # noqa: E402
from defuqumat.scf import site_turn as module  # noqa: E402
from defuqumat.scf.driver import Calculation, run_scf  # noqa: E402
from defuqumat.scf.site_turn import turned_start  # noqa: E402
from defuqumat.system import build_system  # noqa: E402

print("defuqumat from", defuqumat.__file__, flush=True)
DATA = Path(defuqumat.__file__).resolve().parents[1] / "tests" / "data"
text = ((DATA / "qe" / "o2-chain-spiral-us.in").read_text()
        .replace("O.pz-rrkjus.UPF", "O.pbe-kjpaw.UPF")
        + "HUBBARD {ortho-atomic}\nU O-2p 4.0\n")
system = build_system(parse_pw_input(text))
pseudos = tuple(read_upf(DATA / "pseudo" / s.pseudo_file) for s in system.structure.species)
calculation = Calculation(system, pseudos)
print("functional", calculation.functional.name, "gga branch", calculation.noncollinear_gga,
      "paw", calculation.is_paw, "hubbard", calculation.is_hubbard, flush=True)
t = time.time()
reference = run_scf(system, pseudos, calculation=calculation, conv_thr=1e-12, max_iterations=6)
print(f"six iterations from atoms: {time.time() - t:.0f} s, site moments "
      f"{np.round(np.linalg.norm(np.asarray(reference.site_moments), axis=1), 3)}", flush=True)
state = SimpleNamespace(density=reference.density, becsum=tuple(reference.becsum),
                        ns=reference.ns)
omegas = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, np.radians(25.0)]])
rho, becsum, ns = turned_start(calculation, state, omegas)
shot = dict(max_iterations=1, diago_thr_init=1e-11, conv_thr=1e-13)


def one(rho, becsum, ns, **options):
    return run_scf(system, pseudos, calculation=calculation, starting_density=rho,
                   starting_becsum=becsum, starting_ns=ns, **shot, **options)


torque = np.asarray(one(rho, becsum, ns, turn_sites=True).history[0]["site_torques"])
module.PAW_SHARE = False
no_paw = np.asarray(one(rho, becsum, ns, turn_sites=True).history[0]["site_torques"])
module.PAW_SHARE, module.HUBBARD_SHARE = True, False
no_u = np.asarray(one(rho, becsum, ns, turn_sites=True).history[0]["site_torques"])
module.HUBBARD_SHARE = True
h = 1e-3
energies = []
for sign in (1.0, -1.0):
    turn = np.zeros((2, 3))
    turn[1, 2] = sign * h
    r, b, n = turned_start(calculation, SimpleNamespace(density=rho, becsum=becsum, ns=ns), turn)
    energies.append(one(r, b, n).history[0]["total_energy"])
derivative = (energies[0] - energies[1]) / (2 * h)
for label, t in (("all shares", torque), ("without PAW", no_paw), ("without U", no_u)):
    miss = abs(derivative + t[1, 2])
    print(f"{label:12s} -T_1z = {-t[1, 2]:+.6e}   dE/dphi_1 = {derivative:+.6e}   "
          f"miss {miss:.2e} = {miss / abs(derivative):.2%}", flush=True)
