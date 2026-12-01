"""The chi0 reference above 60 Ry: the table of the forced zeros and X_12 against the response
cutoff on both spheres (2x2x2), and the two-shell fit from the 4x4x4 points (60 Ry, gamma
sphere, and 90 Ry, |q+G| sphere). Reads the chi0_*.json beside itself; no computation.

    python3 read_chi0_above60.py > chi0_above60.log
"""
import glob
import itertools
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    with open(os.path.join(HERE, name)) as f:
        return json.load(f)


def x12(row):
    (re, im) = row["x_meV"][0][1]
    return complex(re, im)


def x11(row):
    return row["x_meV"][0][0][0]


def rows(d):
    return {r["index"]: r for r in d["q"]}


print("2x2x2, meV: Im X12 at (0,0,1/2) [1] and (1/2,1/2,1/2) [7], X12(0) [0], X12(0,1/2,1/2) [3],"
      " X11(0); nm, peak RSS MB")
for centre, suffix in (("gamma", ""), ("q", "_cq")):
    for ecut in (30, 45, 60, 75, 90, 105, 120):
        name = f"chi0_k2_n40_e{ecut}_r1{suffix}.json"
        if not os.path.exists(os.path.join(HERE, name)):
            continue
        d = load(name)
        r = rows(d)
        cell = lambda i, f: f"{f(r[i]):10.4f}" if i in r else " " * 10
        nm = next((row.get("nm") for row in d["q"] if row.get("nm")), None)
        reach = max((max(row.get("gather_reach", [0])) for row in d["q"]), default=None)
        print(f"{centre:5s} {ecut:4d} Ry  {cell(1, lambda x: x12(x).imag)} {cell(7, lambda x: x12(x).imag)}"
              f" {cell(0, lambda x: x12(x).real)} {cell(3, lambda x: x12(x).real)} {cell(0, x11)}"
              f"   nm {nm}  reach {reach}  rss {d.get('maxrss_MB')}")

# The two-shell fit of decision_checks/shells.py: X12(0) = 6 x1 + 6 x2 and
# |X12(0,0,1/4)| = 4.2426 x1 + 1.4142 x2 on the other sublattice, J = -x.
lat = np.array([[1, 1, 2], [1, 2, 1], [2, 1, 1]], float)
inv = np.linalg.inv(lat)
pts = [np.array(p) for p in itertools.product(range(-4, 5), repeat=3) if sum(p) % 2 == 0 and any(p)]


def shell(r2, other):
    return [p for p in pts if p @ p == r2 and ((sum(p) // 2) % 2 == 1) == other]


def geom(q, vs):
    return sum(np.cos(2 * np.pi * (v @ inv) @ q) for v in vs)


s1o, s2o, s1s = shell(2, True), shell(4, True), shell(2, False)
a = np.array([[geom(np.zeros(3), s1o), geom(np.zeros(3), s2o)],
              [geom(np.array([0, 0, .25]), s1o), geom(np.array([0, 0, .25]), s2o)]])
print("\n4x4x4, meV")
for label, name in (("60 Ry, gamma sphere", "chi0_k4_n40_e60_r1.json"),
                    ("90 Ry, |q+G| sphere", "chi0_k4_n40_e90_r1_cq.json")):
    if not os.path.exists(os.path.join(HERE, name)):
        print(label, "missing")
        continue
    r = rows(load(name))
    for extra in ("chi0_k4_n40_e90_r1_cq_b.json",):
        if "e90" in name and os.path.exists(os.path.join(HERE, extra)):
            r.update(rows(load(extra)))
    x0, xq = x12(r[0]), x12(r[1])
    x1, x2 = np.linalg.solve(a, [x0.real, abs(xq)])
    line = (f"{label}: X12(0) {x0.real:.3f}, X12(0,0,1/4) {xq.real:+.3f}{xq.imag:+.3f}i "
            f"(|.| {abs(xq):.3f}); two-shell fit J1 (other sublattice) {-x1:+.2f}, J2 {-x2:+.2f}")
    print(line)
    for i in (27, 42):
        if i in r:
            print(f"   q {r[i]['q']}: X12 {x12(r[i]).real:+.4f}{x12(r[i]).imag:+.4f}i, "
                  f"X11(q) - X11(0) {x11(r[i]) - x11(r[0]):+.2f}")
    print(f"   q {r[1]['q']}: X11(q) - X11(0) {x11(r[1]) - x11(r[0]):+.2f}")
