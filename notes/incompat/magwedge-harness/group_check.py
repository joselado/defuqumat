"""No SCF: the magnetic group of Ni with SOC, moment along z and along [110],
and whether the controls (anti-unitary as unitary, anti-unitary dropped) can
differ from the correct completion on a random tensor."""
import sys
from pathlib import Path

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__)
from defuqumat.io.pwin import parse_pw_input
from defuqumat.system.builder import build_system
from defuqumat.system.wedge import WedgeGroup, wedge_group

ROOT = Path(defuqumat.__file__).resolve().parents[1]
CASES = ROOT / "tests" / "data" / "qe"


def ni(angle1=0.0, angle2=0.0):
    text = (CASES / "ni-soc-nosym.in").read_text()
    text = text.replace(" nosym = .true.,", "")
    text = text.replace("angle1(1) = 0.0", f"angle1(1) = {angle1}, angle2(1) = {angle2}")
    return build_system(parse_pw_input(text))


def controls(group):
    sw = lambda t: np.swapaxes(t, -1, -2)
    rng = np.random.default_rng(1)
    x = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    right = group.average(x, (-2, -1), sw)
    as_unitary = WedgeGroup(group.rotations, np.zeros_like(group.antiunitary),
                            group.crystal, group.translations).average(x, (-2, -1))
    keep = ~np.asarray(group.antiunitary)
    dropped = WedgeGroup(group.rotations[keep], group.antiunitary[keep],
                         group.crystal[keep], group.translations[keep]).average(x, (-2, -1))
    hall = lambda t: 0.5 * (t - sw(t))
    for name, y in (("as unitary", as_unitary), ("dropped", dropped)):
        print(f"   {name}: |d| / |right| = {np.max(np.abs(y - right)) / np.max(np.abs(right)):.3e}, "
              f"Hall |d| / |Hall right| = {np.max(np.abs(hall(y) - hall(right))) / np.max(np.abs(hall(right))):.3e}")
    print("   right, rounded:\n", np.round(right, 4))


for label, a1, a2 in (("z", 0.0, 0.0), ("[110]", 90.0, 45.0), ("[111]", 54.735610317245346, 45.0)):
    system = ni(a1, a2)
    sym = system.symmetry_group()
    t = np.asarray(sym.t_rev_array())
    print(f"moment {label}: nsym {len(t)}, t_rev {int(t.sum())}, nk {system.kpoints.nk}, "
          f"grid_symmetry time_reversal {system.grid_symmetry()[1]}")
    group = wedge_group(system, quantity="probe", scalar=True)
    print(f"   group order {group.order}, antiunitary {int(group.antiunitary.sum())}")
    controls(group)
