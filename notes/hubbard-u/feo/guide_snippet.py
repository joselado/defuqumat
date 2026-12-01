import os
import defuqumat
os.chdir(os.path.dirname(os.path.dirname(defuqumat.__file__)))
# --- the page's helper, verbatim ---
import numpy as np
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV

bohr = 0.529177210903          # angstrom
a = 8.19 * bohr

def feo(hubbard, **system):
    """Antiferromagnetic FeO, with the Hubbard parameters in eV."""
    return Calculator.from_keywords(
        lattice=a * np.array([[0.5, 0.5, 1.0], [0.5, 1.0, 0.5], [1.0, 0.5, 0.5]]),
        atoms=[("O", (0.25, 0.25, 0.25)), ("O", (0.75, 0.75, 0.75)),
               ("Fe1", (0, 0, 0)), ("Fe2", (0.5, 0.5, 0.5))],
        pseudos={"O": "O.pz-rrkjus.UPF", "Fe1": "Fe.pz-nd-rrkjus.UPF",
                 "Fe2": "Fe.pz-nd-rrkjus.UPF"}, pseudo_dir="tests/data/pseudo",
        ecut=30.0 * RY_TO_EV, ecutrho=240.0 * RY_TO_EV, kmesh=(2, 2, 2), nbands=20,
        smearing=0.01 * RY_TO_EV, spin="collinear", hubbard=hubbard,
        qe={"system": {"starting_magnetization(1)": 0.0, "starting_magnetization(2)": 0.5,
                       "starting_magnetization(3)": -0.5,
                       "hubbard_occ(2,1)": 6.0, "hubbard_occ(3,1)": 6.0, **system},
            "electrons": {"mixing_mode": "plain", "mixing_beta": 0.3, "conv_thr": 1e-9}})

# --- the snippet of the new section ---
calc = feo({"U": {"Fe1-3d": 1e-8, "Fe2-3d": 1e-8}})
response = calc.get_hubbard_u(supercell=(1, 1, 1), alphas=(-0.1, -0.05, 0.05, 0.1))
print(response.summary())
print("U without the background:", {atom + 1: round(u, 4) for atom, u in response.u("no").items()})
