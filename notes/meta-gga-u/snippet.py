import numpy as np
from defuqumat import Calculator

def alas(functional, hubbard):
    return Calculator.from_keywords(
        lattice="fcc", a=5.596, atoms=[("Al", (0, 0, 0)), ("As", (0.25, 0.25, 0.25))],
        pseudos={"Al": "Al.pz-vbc.UPF", "As": "As.pz-bhs.UPF"},
        ecut=136.0, kmesh=(4, 4, 4), nbands=8, functional=functional,
        hubbard=hubbard, pseudo_dir="tests/data/pseudo")

for functional in ("pz", "tb09"):
    for hubbard in (None, {"U": {"As-4p": 3.0}}):
        scf = alas(functional, hubbard).get_scf()
        e = np.asarray(scf.eigenvalues) * 13.605693          # eV
        gap = e[:, 4].min() - e[:, 3].max()
        label = functional + (" + U" if hubbard else "")
        print(f"{label:10s} gap {gap:.3f} eV")
