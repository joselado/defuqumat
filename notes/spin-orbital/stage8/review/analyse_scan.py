"""Review of Stage 8a, item 4: read a scan of E(h) against the integral of its forces.

For each file: the step residues ``dE - trapezoid`` between neighbouring points
(what ``OPEN.md`` item 8 lists), the residual of a degree-4 polynomial through
each energy term and through the pattern force, and, where the scan recorded
it, ``E(h) - E(0)`` minus the integral of the force beside the energy of the
grid points that crossed ``rs = 1`` since the centre. No SCF. Usage: analyse_scan.py file.json [...]
"""
import json
import sys

import numpy as np


def residual(x, v, degree=4):
    c = np.polynomial.polynomial.polyfit(x, v - v[len(v) // 2], degree)
    return v - v[len(v) // 2] - np.polynomial.polynomial.polyval(x, c)


for name in sys.argv[1:]:
    points = json.load(open(name))
    h = np.array([p["h"] for p in points])
    energy = np.array([p["energy"] for p in points])
    slope = np.array([p["slope"] for p in points])
    x = h / np.abs(h).max()
    print(f"== {name}: {len(points)} points", flush=True)
    steps = np.diff(energy) - 0.5 * (slope[1:] + slope[:-1]) * np.diff(h)
    print("step residues dE - trapezoid (Ry): " + " ".join(f"{s:+.2e}" for s in steps))
    print(f"   largest {np.abs(steps).max():.2e}")
    for h0 in sorted(set(np.abs(h)) - {0.0}):
        plus = energy[np.isclose(h, h0)][0]
        minus = energy[np.isclose(h, -h0)][0]
        force = slope[np.isclose(h, 0.0)][0]
        print(f"   h = {h0:.3f}: central difference - force = "
              f"{(plus - minus) / (2 * h0) - force:+.2e} Ry/bohr")
    if "branch_membership" in points[0]:
        # E(h) - E(0) minus the integral of the pattern force from the centre,
        # beside the energy of the points that crossed rs = 1 since the centre.
        centre = int(np.argmin(np.abs(h)))
        cumulative = np.concatenate([[0.0], np.cumsum(steps)])
        cumulative = cumulative - cumulative[centre]
        crossed = np.array([p["branch_membership"] for p in points])
        print("E(h) - E(0) - integral of the force, beside the points that crossed rs = 1:")
        for i, p in enumerate(points):
            print(f"   h {p['h']:+.3f}: {cumulative[i]:+.3e}   crossed {crossed[i]:+.3e}   "
                  f"left over {cumulative[i] - crossed[i]:+.2e}   (+{p['n_entered']} "
                  f"-{p['n_left']} points)")
        left_over = np.diff(cumulative - crossed)
        print(f"   step residues after the crossed points are taken out: "
              + " ".join(f"{s:+.2e}" for s in left_over)
              + f"; largest {np.abs(left_over).max():.2e}")
    if len(points) >= 7:
        print("residual of a degree-4 fit, max over the points:")
        for key in list(points[0]["terms"]) + ["total", "slope", "branch"]:
            if key == "total":
                v = energy
            elif key == "slope":
                v = slope
            elif key == "branch":
                if "branch_energy" not in points[0]:
                    continue
                v = np.array([p["branch_energy"] for p in points])
            else:
                v = np.array([p["terms"][key] for p in points])
            r = residual(x, v)
            print(f"   {key:13s} {np.abs(r).max():.1e}   " + " ".join(f"{t:+.1e}" for t in r))
        if "branch_energy" in points[0]:
            branch = np.array([p["branch_energy"] for p in points])
            rt, rb = residual(x, energy), residual(x, branch)
            print(f"   correlation of the two residuals (total, branch): "
                  f"{np.corrcoef(rt, rb)[0, 1]:+.3f}; residual of total - branch: "
                  f"{np.abs(residual(x, energy - branch)).max():.1e}")
            print("   points with rs < 1: " + " ".join(str(p["n_inside"]) for p in points)
                  + f" of {points[0]['n_grid']}, dV {points[0]['dv']:.3e} bohr^3, "
                  f"mean jump {points[0]['mean_jump']:.3e} Ry per electron")
