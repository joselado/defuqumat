"""The bands and the DOS of fcc nickel, for each spin channel."""
import numpy as np
from defuqumat import Calculator
from defuqumat.system.kpoints import KPoints
from defuqumat.units import RY_TO_EV
from common import PSEUDO, save

bohr = 0.529177210903          # angstrom

# fcc nickel in LSDA, with an ultrasoft dataset. The moment of the atom, the
# third entry, is in Bohr magnetons. It only seeds the first density.
calc = Calculator.from_keywords(
    lattice="fcc", a=6.48 * bohr, atoms=[("Ni", (0, 0, 0), 0.7)],
    pseudos={"Ni": "Ni.pz-nd-rrkjus.UPF"}, pseudo_dir=PSEUDO,
    ecut=24.0 * RY_TO_EV, ecutrho=288.0 * RY_TO_EV, kmesh=(4, 4, 4), kshift=(1, 1, 1),
    smearing=0.02 * RY_TO_EV, smearing_type="mv", spin="collinear",
    qe={"electrons": {"conv_thr": 1e-10}})
scf = calc.get_scf()
ef = scf.fermi_energy

# W - L - Gamma - X - W - K, in units of 2 pi / a
corners = [[0.5, 0.25, 0.75], [0.5, 0.5, 0.5], [0.0, 0.0, 0.0],
           [0.0, 0.0, 1.0], [0.5, 0.25, 0.75], [0.375, 0.375, 0.75]]
counts = [24, 32, 32, 16, 12, 1]
path = KPoints.band_path(corners, counts, calc.system.cell, crystal=False)
bands = calc.get_bands(kpoints=path, nbnd=9)

dos = calc.get_dos(grid=(16, 16, 16), nbnd=9)
save(x=bands.path_length, bands=(np.asarray(bands.eigenvalues_by_spin) - ef) * RY_TO_EV,
     ticks=bands.path_length[np.cumsum([0] + counts[:-1])],
     energies=(dos.energies - dos.fermi_energy) * RY_TO_EV, dos=dos.dos / RY_TO_EV,
     moment=scf.magnetization)
