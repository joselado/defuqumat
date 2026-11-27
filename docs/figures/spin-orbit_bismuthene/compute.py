"""The bands of bismuthene without and with spin-orbit coupling."""
import numpy as np
from defuqumat import Calculator
from defuqumat.system.kpoints import KPoints
from defuqumat.units import RY_TO_EV
from common import PSEUDO, save

corners = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1 / 3, 1 / 3, 0.0], [0.0, 0.0, 0.0]]
counts = [30, 18, 36, 1]                      # Gamma - M - K - Gamma, crystal units
bohr = 0.529177210903          # angstrom
a = 10.109950 * bohr


def bismuthene(spin_orbit):
    """A flat honeycomb layer of bismuth. The two runs differ in the dataset only."""
    name = "Bi.rel-pbe-dn-rrkjus_psl.1.0.0.UPF" if spin_orbit else "Bi.pbe-dn-rrkjus_psl.1.0.0.UPF"
    return Calculator.from_keywords(
        lattice="hexagonal", a=a, c=1.978248 * a,
        atoms=[("Bi", (1 / 3, 2 / 3, 0)), ("Bi", (2 / 3, 1 / 3, 0))],
        pseudos={"Bi": name}, pseudo_dir=PSEUDO,
        ecut=20.0 * RY_TO_EV, ecutrho=160.0 * RY_TO_EV, kmesh=(6, 6, 1),
        smearing=0.01 * RY_TO_EV, spin_orbit=spin_orbit,
        qe={"electrons": {"conv_thr": 1e-10}})


data = {}
for tag, nbnd, filled in (("nosoc", 20, 15), ("soc", 40, 30)):   # 30 electrons
    calc = bismuthene(tag == "soc")
    scf = calc.get_scf()
    path = KPoints.band_path(corners, counts, calc.system.cell, crystal=True)
    bands = calc.get_bands(kpoints=path, nbnd=nbnd)
    e = bands.eigenvalues_ev - scf.fermi_energy * RY_TO_EV
    data[tag] = e
    data[tag + "_gap"] = (e[:, filled] - e[:, filled - 1]).min()   # smallest direct gap
    print(tag, "smallest direct gap %.4f eV" % data[tag + "_gap"], flush=True)

save(x=bands.path_length, ticks=bands.path_length[np.cumsum([0] + counts[:-1])], **data)
