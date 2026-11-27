"""The energy of tetragonal cobalt against the direction of its moment."""
import numpy as np
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV
from common import PSEUDO, save

bohr = 0.529177210903          # angstrom


def cobalt(spin_orbit=False):
    """Cobalt in a tetragonal cell with c/a = 1.3, one atom per cell."""
    system = {"starting_magnetization(1)": 0.6}
    if spin_orbit:                      # a turned moment needs the whole k-mesh
        system["nosym"] = True
    name = "Co.rel-pbe-nd-rrkjus.UPF" if spin_orbit else "Co.pbe-nd-rrkjus.UPF"
    return Calculator.from_keywords(
        lattice="tetragonal", a=4.60 * bohr, c=1.30 * 4.60 * bohr,
        atoms=[("Co", (0, 0, 0))], pseudos={"Co": name}, pseudo_dir=PSEUDO,
        ecut=20.0 * RY_TO_EV, ecutrho=160.0 * RY_TO_EV, kmesh=(3, 3, 2),
        smearing=0.02 * RY_TO_EV, smearing_type="mv",
        spin=None if spin_orbit else "collinear", spin_orbit=spin_orbit,
        qe={"system": system, "electrons": {"conv_thr": 1e-9}})


scalar = cobalt()                       # no spin-orbit coupling
spinor = cobalt(spin_orbit=True)        # with it

angles = np.arange(0, 91, 10)                       # from the c axis towards a
directions = [(np.sin(np.radians(a)), 0.0, np.cos(np.radians(a))) for a in angles]
ry_to_mev = 13605.693
curves = {}
for name, scale in (("soc", 1.0), ("off", 0.0)):    # off: coupling scaled to zero
    mae = scalar.get_anisotropy(spinor, directions=directions, soc_scale=scale)
    curves[name] = (mae.free_energies - mae.free_energies[0]) * ry_to_mev
    curves[name + "_band"] = mae.energies_mev
torque = scalar.get_torque(spinor)                  # the slope at 45 degrees

save(angles=angles, K_torque=torque.anisotropy_constant_mev, **curves)
