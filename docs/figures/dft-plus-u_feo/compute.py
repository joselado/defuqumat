"""FeO with U = 4.3 eV and with U close to zero: the DOS and the occupations."""
import numpy as np
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV
from common import PSEUDO, save

bohr = 0.529177210903          # angstrom
a = 8.19 * bohr


def feo(u):
    """Antiferromagnetic FeO, with U (in eV) on the 3d shell of the two iron atoms."""
    return Calculator.from_keywords(
        lattice=a * np.array([[0.5, 0.5, 1.0], [0.5, 1.0, 0.5], [1.0, 0.5, 0.5]]),
        atoms=[("O", (0.25, 0.25, 0.25)), ("O", (0.75, 0.75, 0.75)),
               ("Fe1", (0, 0, 0)), ("Fe2", (0.5, 0.5, 0.5))],
        pseudos={"O": "O.pz-rrkjus.UPF", "Fe1": "Fe.pz-nd-rrkjus.UPF",
                 "Fe2": "Fe.pz-nd-rrkjus.UPF"}, pseudo_dir=PSEUDO,
        ecut=30.0 * RY_TO_EV, ecutrho=240.0 * RY_TO_EV, kmesh=(2, 2, 2), nbands=20,
        smearing=0.01 * RY_TO_EV, spin="collinear",
        hubbard={"U": {"Fe1-3d": u, "Fe2-3d": u}},
        qe={"system": {"starting_magnetization(1)": 0.0, "starting_magnetization(2)": 0.5,
                       "starting_magnetization(3)": -0.5,
                       "hubbard_occ(2,1)": 6.0, "hubbard_occ(3,1)": 6.0},
            "electrons": {"mixing_mode": "plain", "mixing_beta": 0.3, "conv_thr": 1e-9}})


out = {}
for name, u in (("U", 4.3), ("noU", 1e-8)):
    calc = feo(u)
    scf = calc.get_scf(max_iterations=200)
    dos = calc.get_dos(grid=(6, 6, 6), nbnd=24)
    ns = np.asarray(scf.ns)                       # (spin, Fe site, 5, 5)
    out[name + "_e"] = (dos.energies - dos.fermi_energy) * RY_TO_EV
    out[name + "_dos"] = dos.total_dos / RY_TO_EV
    out[name + "_occ"] = np.linalg.eigvalsh(ns).ravel()     # natural occupations
    out[name + "_energy"] = scf.total_energy
    print(name, f"E = {scf.total_energy:.9f} Ry in {scf.iterations} iterations", flush=True)

save(**out)
