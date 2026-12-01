import sys, numpy as np
sys.argv = ["x", "--sym", sys.argv[1]]
import defuqumat; print(defuqumat.__file__)
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV
from defuqumat.basis.builder import build_basis
from defuqumat.basis.gvectors import modulus
A, DZ = 3.14, 1.0; C = 22.0
for sym in ("nosym", "sym"):
    calc = Calculator.from_keywords(
        lattice="hexagonal", a=A, c=C,
        atoms=[("Pt", (0.0, 0.0, 0.5)), ("O", (1/3, 2/3, 0.5 + DZ/C)), ("O", (2/3, 1/3, 0.5 - DZ/C))],
        pseudos={"Pt": "Pt.pbe-n-kjpaw_psl.0.1.UPF", "O": "O.pbe-kjpaw.UPF"}, pseudo_dir="tests/data/pseudo",
        ecut=30 * RY_TO_EV, ecutrho=240 * RY_TO_EV, kmesh=(6, 6, 1), smearing=0.136, spin="collinear",
        hubbard={"U": {"Pt-5d": 4.0}}, hubbard_projectors="ortho-atomic",
        qe={"system": {"nosym": sym == "nosym", "starting_magnetization(1)": 0.1}})
    system = calc.system
    basis = build_basis(system)
    cell = system.cell
    g = np.asarray(basis.dense.cartesian(cell))
    q = np.asarray(modulus(basis.dense.cartesian(cell)))
    print(sym, "dense ngm", q.size, "unique |G|", np.unique(q).size)
    pw = basis.planewaves
    gs = np.asarray(basis.smooth.cartesian(cell))
    k = np.asarray(system.kpoints.cartesian(cell))
    idx = np.asarray(pw.indices); mask = np.asarray(pw.mask)
    kg = k[:, None, :] + gs[idx]
    n = np.sqrt((kg ** 2).sum(-1))
    print(sym, "nk", k.shape[0], "npwx", pw.npwx, "k+G total", n.size, "unique |k+G| over all k",
          np.unique(n).size, "per k mean", np.mean([np.unique(n[i]).size for i in range(k.shape[0])]))
