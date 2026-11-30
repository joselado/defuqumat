import numpy as np
from defuqumat import Calculator

text = open("tests/data/qe/fe2-canted-nosoc.in").read().replace(
    "    nosym = .true.\n",
    "    nosym = .true.\n    constrained_magnetization = 'atomic fsm direction'\n"
    "    lambda = 0.02\n") + "STARTING_MOMENTS\n  1.868 0 0\n  0 1.868 0\n"
pair = Calculator.from_text(text, pseudo_dir="tests/data/pseudo", announce=False)
relaxed = pair.get_relaxed_sublattice_angle([1], axis=(0, 0, 1), step=np.radians(20))
for phi, energy, torque in relaxed.history:
    print(f"phi = {np.degrees(phi):8.3f} deg   E = {energy:.8f} Ry   dE/dphi = {torque:+.6f}")
print("moments", np.round(np.linalg.norm(relaxed.result.site_moments, axis=1), 3))
