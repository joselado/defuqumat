"""Shell values implied by the chi0 numbers of the Stage 5 record (4x4x4), against the Wannier first pass."""
import itertools
import numpy as np
lat = np.array([[1, 1, 2], [1, 2, 1], [2, 1, 1]], float)        # units of A/2
inv = np.linalg.inv(lat)
pts = [np.array(p) for p in itertools.product(range(-4, 5), repeat=3) if sum(p) % 2 == 0 and any(p)]
def shell(r2, other):
    return [p for p in pts if p @ p == r2 and ((sum(p) // 2) % 2 == 1) == other]
def geom(q, vs):
    return sum(np.cos(2 * np.pi * (v @ inv) @ q) for v in vs)
qs = {"0": np.zeros(3), "001/4": np.array([0, 0, .25]), "1/4,1/2,3/4": np.array([.25, .5, .75]), "1/2x3": np.array([.5, .5, .5])}
s1o, s1s, s2o = shell(2, True), shell(2, False), shell(4, True)
s3o, s3s, s4s = shell(6, True), shell(6, False), shell(8, False)
print("counts", len(s1o), len(s1s), len(s2o), len(s3o), len(s3s), len(s4s), "second shell same sublattice:", len(shell(4, False)))
for name, q in qs.items():
    print(name, "X12 geometry: 1st", round(geom(q, s1o), 4), "2nd", round(geom(q, s2o), 4), "3rd", round(geom(q, s3o), 4),
          "| X11: 1st", round(geom(q, s1s) - len(s1s), 4), "3rd", round(geom(q, s3s) - len(s3s), 4), "4th", round(geom(q, s4s) - len(s4s), 4))
# X12 (the modulus after the site phase), meV; X = -J on the other sublattice
for label, x0, x1 in (("chi0", 77.096, 6.917 * np.sqrt(2)), ("Wannier first pass", 114.028, 19.116 * np.sqrt(2)),
                      ("chi0 +18% both", 77.096 * 1.18, 6.917 * np.sqrt(2) * 1.18), ("chi0 -18% both", 77.096 * .82, 6.917 * np.sqrt(2) * .82),
                      ("chi0 +18%/-18%", 77.096 * 1.18, 6.917 * np.sqrt(2) * .82), ("chi0 -18%/+18%", 77.096 * .82, 6.917 * np.sqrt(2) * 1.18)):
    a = np.array([[geom(qs["0"], s1o), geom(qs["0"], s2o)], [geom(qs["001/4"], s1o), geom(qs["001/4"], s2o)]])
    x1a, x2 = np.linalg.solve(a, [x0, x1])
    print(f"{label:22s} two-shell fit: J_1 (other sublattice) = {-x1a:+.2f} meV, J_2 = {-x2:+.2f} meV")
# X11(q) - X11(0) = sum_R J_11(R) (cos - 1), first shell alone
for label, vals in (("chi0", (-8.31, -28.14, 2.01)), ("Wannier", (8.58, 4.93, 7.29))):
    for (name, q), v in zip(list(qs.items())[1:], vals):
        g = geom(q, s1s) - len(s1s)
        print(f"{label:8s} {name:12s} X11(q)-X11(0) = {v:+7.2f}; first shell alone would need J_1 (same sublattice) = {v / g if abs(g) > 1e-9 else float('nan'):+.2f} (geometry {g:+.3f})")
# least squares on chi0's three differences with the first, third and fourth shell of the same sublattice
a = np.array([[geom(q, s) - len(s) for s in (s1s, s3s, s4s)] for q in list(qs.values())[1:]])
print("chi0 X11 three-shell solve (J1s, J3s, J4s):", np.linalg.solve(a, [-8.31, -28.14, 2.01]).round(2), "cond", round(np.linalg.cond(a), 1))
print("Wannier X11 three-shell solve:", np.linalg.solve(a, [8.58, 4.93, 7.29]).round(2))
