import numpy as np
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV
from defuqumat.basis.builder import build_basis
from defuqumat.basis.gvectors import modulus
A, DZ, C = 3.14, 1.0, 22.0
hexa = np.array([[A, 0, 0], [-A / 2, A * np.sqrt(3) / 2, 0], [0, 0, C]])
shear = np.array([[1.0, 0.01, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
cases = {
  "hexagonal 6x6x1": (hexa, (6, 6, 1), (0, 0, 0)),
  "sheared 1% 6x6x1": (hexa @ shear.T, (6, 6, 1), (0, 0, 0)),
  "hexagonal 6x6x1 shifted": (hexa, (6, 6, 1), (1, 1, 0)),
  "sheared 1% shifted": (hexa @ shear.T, (6, 6, 1), (1, 1, 0)),
}
for name, (lat, mesh, shift) in cases.items():
    calc = Calculator.from_keywords(
        lattice=lat,
        atoms=[("Pt", (0.0, 0.0, 0.5)), ("O", (1/3, 2/3, 0.5 + DZ/C)), ("O", (2/3, 1/3, 0.5 - DZ/C))],
        pseudos={"Pt": "Pt.pbe-n-kjpaw_psl.0.1.UPF", "O": "O.pbe-kjpaw.UPF"}, pseudo_dir="tests/data/pseudo",
        ecut=30 * RY_TO_EV, ecutrho=240 * RY_TO_EV, kmesh=mesh, kshift=shift, smearing=0.136, spin="collinear",
        qe={"system": {"nosym": True, "starting_magnetization(1)": 0.1}})
    system = calc.system; basis = build_basis(system); cell = system.cell
    q = np.asarray(modulus(basis.dense.cartesian(cell)))
    pw = basis.planewaves; gs = np.asarray(basis.smooth.cartesian(cell))
    k = np.asarray(system.kpoints.cartesian(cell)); idx = np.asarray(pw.indices)
    n = np.sqrt(((k[:, None, :] + gs[idx]) ** 2).sum(-1))
    print(f"{name:26s} ngm {q.size} unique {np.unique(q).size} ({q.size/np.unique(q).size:.1f}x); "
          f"nk {k.shape[0]} k+G {n.size} unique {np.unique(n).size} ({n.size/np.unique(n).size:.1f}x)")
