"""A 90-degree helix on a hydrogen chain: the moment on each site."""
import numpy as np
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV
from common import PSEUDO, save

bohr = 0.529177210903          # angstrom

# Four hydrogen atoms in a chain along z, 5 bohr apart. Each starting moment is
# turned by 90 degrees from the one before, in the plane across the chain.
calc = Calculator.from_keywords(
    lattice="tetragonal", a=12.0 * bohr, c=20.0 * bohr,
    atoms=[("H", (0, 0, 0.00), (0.6, 0, 0)), ("H", (0, 0, 0.25), (0, 0.6, 0)),
           ("H", (0, 0, 0.50), (-0.6, 0, 0)), ("H", (0, 0, 0.75), (0, -0.6, 0))],
    pseudos={"H": "H.pz-vbc.UPF"}, pseudo_dir=PSEUDO,
    ecut=25.0 * RY_TO_EV, kmesh=(1, 1, 4), nbands=24, smearing=0.10 * RY_TO_EV,
    spin="noncollinear",
    qe={"electrons": {"conv_thr": 1e-8, "mixing_beta": 0.3}})
scf = calc.get_scf()
z = np.asarray(calc.system.structure.positions)[:, 2]        # bohr

save(z=z, moments=np.array(scf.site_moments),
     cell_moment=np.array(scf.magnetization_vector), length=float(calc.system.cell.at[2, 2]))
