"""What the residual cross product misses under ``'grad_m'``: recorded, not bounded.

The ultrasoft oxygen chain at q = b3/4 on the PBE dataset ``O.pbe-rrkjus.UPF``
(``'grad_m'``, the default of a noncollinear gradient functional), four
iterations from the atoms, then the second atom 25 degrees on: the torque on its
phase against the central difference of the one-shot Harris-Foulkes energy. The
same on the LDA dataset is the control (``test_site_turn_scf.py``: 4.2e-7 of the
torque).
"""
from types import SimpleNamespace
import warnings

import numpy as np

from common import O2, run_scf, system_of
from defuqumat.scf.driver import Calculation
from defuqumat.scf.site_turn import turned_start

for label, dataset in (("LDA", "O.pz-rrkjus.UPF"), ("PBE grad_m", "O.pbe-rrkjus.UPF")):
    system, pseudos = system_of(O2.replace("O.pz-rrkjus.UPF", dataset))
    calculation = Calculation(system, pseudos)
    print(label, "noncollinear_gga", calculation.noncollinear_gga, flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        start = run_scf(system, pseudos, calculation=calculation, conv_thr=1e-12,
                        max_iterations=4)
        state = SimpleNamespace(density=start.density, becsum=tuple(start.becsum), ns=None)
        omegas = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, np.radians(25.0)]])
        rho, becsum, _ = turned_start(calculation, state, omegas)
        shot = dict(calculation=calculation, max_iterations=1, diago_thr_init=1e-11,
                    conv_thr=1e-13)
        torque = np.asarray(run_scf(system, pseudos, starting_density=rho,
                                    starting_becsum=becsum, turn_sites=True, **shot)
                            .history[0]["site_torques"])
        here = SimpleNamespace(density=rho, becsum=becsum, ns=None)
        energies = []
        for sign in (1.0, -1.0):
            w = np.zeros((2, 3))
            w[1, 2] = sign * 1e-3
            r2, b2, _ = turned_start(calculation, here, w)
            energies.append(run_scf(system, pseudos, starting_density=r2,
                                    starting_becsum=b2, **shot).history[0]["total_energy"])
    derivative = (energies[0] - energies[1]) / 2e-3
    print(f"{label}: dE/dphi = {derivative:.10e}, -T_z = {-torque[1, 2]:.10e}, "
          f"miss = {abs(derivative + torque[1, 2]):.3e} "
          f"({abs(derivative + torque[1, 2]) / abs(torque[1, 2]):.3e} of the torque)",
          flush=True)
