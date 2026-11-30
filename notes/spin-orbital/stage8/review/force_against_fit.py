"""Review of Stage 8a: the pattern force against the derivative of a fit of E(h), point by point.

The central differences of ``analyse_scan.py`` all subtract the force at the
centre, so they are one sample of the force. Here a polynomial is fitted to the
energies of the Perdew-Wang scan (it fits to 1e-10 Ry), differentiated, and
compared with the force at every point. One sign at every point is a term the
force misses; a scatter about zero is the noise of the force. No SCF.
Usage: force_against_fit.py file.json
"""
import json
import sys

import numpy as np

points = json.load(open(sys.argv[1]))
h = np.array([p["h"] for p in points])
energy = np.array([p["energy"] for p in points])
slope = np.array([p["slope"] for p in points])
scale = np.abs(h).max()
x = h / scale
for degree in (3, 4, 5):
    c = np.polynomial.polynomial.polyfit(x, energy - energy[len(h) // 2], degree)
    fit = np.polynomial.polynomial.polyval(x, c)
    derivative = np.polynomial.polynomial.polyval(x, np.polynomial.polynomial.polyder(c)) / scale
    difference = derivative - slope
    print(f"degree {degree}: energy residual {np.abs(energy - energy[len(h) // 2] - fit).max():.1e} Ry; "
          f"dE/dh of the fit minus the force (Ry/bohr): "
          + " ".join(f"{d:+.2e}" for d in difference)
          + f"; mean {difference.mean():+.2e}, rms about the mean "
          f"{np.std(difference):.2e}")
steps = np.diff(energy) - 0.5 * (slope[1:] + slope[:-1]) * np.diff(h)
print(f"sum of the step residues {steps.sum():+.2e} Ry over {h[-1] - h[0]:.2f} bohr: a uniform "
      f"offset of the force of {steps.sum() / (h[-1] - h[0]):+.1e} Ry/bohr")
# The same with the centre's force left out: Simpson-free, the two half intervals joined.
centre = len(h) // 2
joined = (energy[centre + 1] - energy[centre - 1]) - 0.5 * (slope[centre + 1] + slope[centre - 1]) * (h[centre + 1] - h[centre - 1])
print(f"the step from {h[centre - 1]:+.3f} to {h[centre + 1]:+.3f} without the centre's force: "
      f"{joined:+.2e} Ry; with it: {steps[centre - 1] + steps[centre]:+.2e} Ry")
print(f"the centre's force against the mean of its two neighbours: "
      f"{slope[centre] - 0.5 * (slope[centre - 1] + slope[centre + 1]):+.2e} Ry/bohr "
      f"(second difference of the force over the three points next to it: "
      f"{0.5 * (slope[centre - 2] + slope[centre + 2]) - 0.5 * (slope[centre - 1] + slope[centre + 1]):+.2e} "
      f"at twice the step)")
