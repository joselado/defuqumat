"""The bound of the slow 8a check with a correlation of one expression (Perdew-Wang).

The cell, seeds, threshold (conv_thr 1e-11) and displacement (h = 0.02) of
tests/regression/test_finite_phonons.py, with functional="sla+pw", run as a
script. Perdew-Zunger has a step at r_s = 1 that makes E(h) a staircase
(REVIEW.md), so the slow test moves to Perdew-Wang and its bound is set here.
"""
import os

import numpy as np

import defuqumat
from defuqumat import Calculator
from defuqumat.hubbard import seed_occupations
from defuqumat.hubbard.orbitals import complete_orbitals
from defuqumat.units import RY_TO_EV, BOHR_TO_ANGSTROM

print("defuqumat from", defuqumat.__file__, flush=True)
PSEUDO = defuqumat.__file__.rsplit("/defuqumat/", 1)[0] + "/tests/data/pseudo"
A1G = np.array([0.0, -1.0, -1.0, 0.0, 1.0]) / np.sqrt(3.0)
EGP = np.array([0.0, 1.0, 1.0, 0.0, 2.0]) / np.sqrt(6.0)
N = np.array([1.0, 1.0, -2.0]) / np.sqrt(6.0)


def feo():
    a = 8.19 * BOHR_TO_ANGSTROM
    return Calculator.from_keywords(
        lattice=a * np.array([[0.5, 0.5, 1.0], [0.5, 1.0, 0.5], [1.0, 0.5, 0.5]]),
        atoms=[("O", (0.25,) * 3), ("O", (0.75,) * 3), ("Fe1", (0, 0, 0)), ("Fe2", (0.5,) * 3)],
        pseudos={"O": "O.pz-rrkjus.UPF", "Fe1": "Fe.pz-nd-rrkjus.UPF", "Fe2": "Fe.pz-nd-rrkjus.UPF"},
        pseudo_dir=PSEUDO, ecut=30.0 * RY_TO_EV, ecutrho=240.0 * RY_TO_EV, kmesh=(2, 2, 2),
        nbands=20, smearing=0.01 * RY_TO_EV, spin="collinear", functional="sla+pw",
        hubbard={"U": {"Fe1-3d": 4.3, "Fe2-3d": 4.3}},
        qe={"system": {"starting_magnetization(2)": 0.5, "starting_magnetization(3)": -0.5,
                       "hubbard_occ(2,1)": 6.0, "hubbard_occ(3,1)": 6.0, "nosym": True},
            "electrons": {"mixing_mode": "plain", "mixing_beta": 0.3, "conv_thr": float(os.environ.get("CHECK_CONV", "1e-11"))}})


for state, first in (("m", EGP), ("b", A1G)):
    calc = feo()
    ns = seed_occupations(calc.calculation, {
        2: (np.ones(5), [1, 0, 0, 0, 0], complete_orbitals(first)),
        3: (np.ones(5), [1, 0, 0, 0, 0], complete_orbitals(A1G))})
    scf = calc.get_scf(starting_ns=ns, max_iterations=300)
    forces = np.asarray(calc.get_forces().forces)
    predicted = -float((forces[0] - forces[1]) @ N)
    positions = np.asarray(calc.system.structure.positions)
    for h in (0.01, 0.02):
        energies, dist = [], []
        for sign in (+1, -1):
            moved = positions.copy()
            moved[0] += sign * h * N
            moved[1] -= sign * h * N
            child = calc.with_positions(moved)
            result = child.get_scf(max_iterations=300)
            energies.append(result.total_energy)
            dist.append(max(result.ns_distance_from_start.values()))
        central = (energies[0] - energies[1]) / (2 * h)
        print(f"state {state}: E {scf.total_energy:.10f}, force {predicted:+.6e}, h {h}: "
              f"central {central:+.6e}, difference {central - predicted:+.2e} Ry/bohr, "
              f"ns moved {max(dist):.3f}", flush=True)
