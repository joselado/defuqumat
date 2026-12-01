"""A buckled hBN layer in cells of four heights, with the 2D Coulomb cutoff and without it.

60 Ry: at 25 Ry the energy moves by 3 mRy between heights in both arms, and in
pw.x too, from the basis alone, which hides the 1/c term.
"""
import numpy as np
from defuqumat import Calculator
from common import PSEUDO, save

BOHR = 0.529177210903  # angstrom
heights = np.array([22.0, 28.0, 36.0, 48.0])  # bohr; the cutoff needs at least 20
energy = {True: [], False: []}
force = {True: [], False: []}
for c in heights:
    for cut in (True, False):
        qe = {"electrons": {"conv_thr": 1e-10}}
        if cut:
            qe["system"] = {"assume_isolated": "2D"}
        # B 0.3 bohr above the plane and N 0.3 bohr below it: a dipole along z.
        calc = Calculator.from_keywords(
            lattice="hexagonal", a=2.50, c=c * BOHR,
            atoms=[("B", (0.0, 0.0, 0.3 / c)), ("N", (2 / 3, 1 / 3, -0.3 / c))],
            pseudos={"B": "B-PBE.upf", "N": "N-PBE.upf"}, pseudo_dir=PSEUDO,
            ecut=816.0, kmesh=(4, 4, 1), qe=qe, announce=False)
        energy[cut].append(calc.get_scf().total_energy)
        force[cut].append(np.asarray(calc.get_forces().forces)[0, 2])
save(height=heights, energy_cut=np.array(energy[True]), energy_3d=np.array(energy[False]),
     force_cut=np.array(force[True]), force_3d=np.array(force[False]))
