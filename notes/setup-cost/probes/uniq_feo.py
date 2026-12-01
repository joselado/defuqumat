"""Distinct |G| and |k+G| on a bulk cell: the guide's antiferromagnetic FeO, with and without symmetry."""
import numpy as np
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV
from defuqumat.basis.builder import build_basis
from defuqumat.basis.gvectors import modulus

bohr = 0.529177210903
a = 8.19 * bohr
for nosym in (False, True):
    for mesh in ((2, 2, 2), (4, 4, 4)):
        calc = Calculator.from_keywords(
            lattice=a * np.array([[0.5, 0.5, 1.0], [0.5, 1.0, 0.5], [1.0, 0.5, 0.5]]),
            atoms=[("O", (0.25, 0.25, 0.25)), ("O", (0.75, 0.75, 0.75)),
                   ("Fe1", (0, 0, 0)), ("Fe2", (0.5, 0.5, 0.5))],
            pseudos={"O": "O.pz-rrkjus.UPF", "Fe1": "Fe.pz-nd-rrkjus.UPF", "Fe2": "Fe.pz-nd-rrkjus.UPF"},
            pseudo_dir="tests/data/pseudo", ecut=30.0 * RY_TO_EV, ecutrho=240.0 * RY_TO_EV,
            kmesh=mesh, nbands=20, smearing=0.01 * RY_TO_EV, spin="collinear",
            hubbard={"U": {"Fe1-3d": 4.3, "Fe2-3d": 4.3}},
            qe={"system": {"starting_magnetization(2)": 0.5, "starting_magnetization(3)": -0.5,
                           "nosym": nosym}})
        system = calc.system; basis = build_basis(system); cell = system.cell
        q = np.asarray(modulus(basis.dense.cartesian(cell)))
        pw = basis.planewaves; gs = np.asarray(basis.smooth.cartesian(cell))
        k = np.asarray(system.kpoints.cartesian(cell)); idx = np.asarray(pw.indices)
        n = np.sqrt(((k[:, None, :] + gs[idx]) ** 2).sum(-1))
        print(f"FeO {'nosym' if nosym else 'sym  '} {mesh}: ngm {q.size} distinct {np.unique(q).size} "
              f"({q.size / np.unique(q).size:.1f}x); nk {k.shape[0]} k+G {n.size} distinct "
              f"{np.unique(n).size} ({n.size / np.unique(n).size:.1f}x)")
