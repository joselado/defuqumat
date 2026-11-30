"""The seed snippets of docs/guide/dft-plus-u.md, run as the page runs them (no SCF)."""
import numpy as np
import defuqumat
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV

print("defuqumat from", defuqumat.__file__, flush=True)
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

feo_u = feo({"U": {"Fe1-3d": 4.3, "Fe2-3d": 4.3}})

from defuqumat.hubbard import occupation_eigenvalues, seed_occupations

seed = seed_occupations(feo_u.calculation, {2: ([1, 1, 1, 1, 1], [0, 1, 0, 0, 0]),
                                            3: ([1, 1, 1, 1, 1], [0, 1, 0, 0, 0])})
for atom, values in occupation_eigenvalues(seed, feo_u.calculation.hubbard).items():
    print(f"atom {atom + 1}: {np.round(values, 3).tolist()}")

feo_seeded = feo_u.with_seed_group(seed)
print(f"{feo_u.calculation.symmetries.nsym} operations, "
      f"{feo_seeded.calculation.symmetries.nsym} of them keep the seed")
