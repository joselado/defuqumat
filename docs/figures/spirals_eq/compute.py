"""E(q) of the hydrogen chain, from the energies and from the slope dE/dq."""
import numpy as np
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV
from common import PSEUDO, save

bohr = 0.529177210903          # angstrom

# A chain of hydrogen atoms along z, 5 bohr apart, one atom per cell. The moment
# starts across the chain. spiral_q is in units of the reciprocal lattice vectors.
chain = Calculator.from_keywords(
    lattice="tetragonal", a=12.0 * bohr, c=5.0 * bohr,
    atoms=[("H", (0, 0, 0), (0.6, 0, 0))], pseudos={"H": "H.pz-vbc.UPF"},
    pseudo_dir=PSEUDO,
    ecut=25.0 * RY_TO_EV, kmesh=(1, 1, 4), nbands=6, smearing=0.10 * RY_TO_EV,
    spin="noncollinear",
    qe={"system": {"spiral_q(3)": 0.25, "nosym": True},
        "electrons": {"conv_thr": 1e-11, "mixing_beta": 0.3}})
q = np.linspace(0.0, 0.5, 21)
scan = chain.get_spiral_scan([[0.0, 0.0, x] for x in q], gradients=True,
                             max_iterations=200)

save(q=q, direct=scan.relative, integrated=scan.integrated,
     moment=np.linalg.norm(scan.moments, axis=1), converged=np.asarray(scan.converged))
