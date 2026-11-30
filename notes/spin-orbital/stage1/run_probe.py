"""Stage 1.0 probe: the k-set under nosym, the full group, the site operations of
each Fe, and the trigonal orbitals read from their D matrices. No SCF."""
import numpy as np

from feo_common import (feo, harmonic_polynomials, site_operations, d_matrices,
                        full_group_symmetrizer, seed_ns, group_residual, HERE)

np.set_printoptions(precision=4, suppress=True, linewidth=120)
calc = feo()
c = calc.calculation
print("use_symmetry", c.use_symmetry, " nsym of full group", c.symmetries.nsym)
k = c.kpoints if hasattr(c, "kpoints") else None
for name in ("kpoints", "kset", "k_points"):
    if hasattr(c, name):
        ks = getattr(c, name)
        print(name, type(ks).__name__)
        for attr in ("nks", "xk", "wk", "weights", "crystal", "points"):
            if hasattr(ks, attr):
                v = np.asarray(getattr(ks, attr))
                print("  ", attr, v.shape)
                if v.ndim <= 2 and v.size < 100:
                    print(v)
        break
setup = c.hubbard
print("hubbard atoms", setup.atoms, "slots", setup.nslot, "ldmx", setup.ldmx)
print("starting_ns traces", np.trace(np.asarray(c.starting_ns()), axis1=-2, axis2=-1))

coef, fit, names = harmonic_polynomials()
print("code harmonics in cubic polynomials (rows: z2, xz, yz, x2-y2, xy as QE labels), fit err", fit)
for m in range(5):
    print("  Y", m, dict(zip(names, np.round(coef[m], 6))))
# inverse: polynomial p in harmonics
inv = np.linalg.inv(coef)        # P_p = sum_m inv[p, m] Y_m
poly = {n: inv[i] for i, n in enumerate(names)}

d, r = d_matrices(calc)
for atom in setup.atoms:
    ops = site_operations(calc, atom)
    print(f"atom {atom}: {len(ops)} site operations: {ops}")
ops = site_operations(calc, setup.atoms[0])
axis = np.ones(3) / np.sqrt(3)
labels = []
for s in ops:
    R = r[s]
    det = np.linalg.det(R)
    proper = R * np.sign(det)
    angle = np.degrees(np.arccos(np.clip((np.trace(proper) - 1) / 2, -1, 1)))
    w, v = np.linalg.eig(proper)
    ax = np.real(v[:, np.argmin(np.abs(w - 1))])
    labels.append((s, det, angle, ax))
    print(f"  op {s}: det {det:+.0f} angle {angle:6.1f} axis {np.round(ax, 3)} "
          f"chi_d {np.trace(d[s]):+.3f}")

# a1g: the invariant vector of D^T for every site operation (D orthogonal).
proj = sum(d[s].T for s in ops) / len(ops)  # projector on the identity irrep
w, v = np.linalg.eigh(0.5 * (proj + proj.T))
print("identity-irrep projector eigenvalues", w)
a1g_from_d = v[:, np.argmax(w)]
a1g_formula = (poly["xy"] + poly["yz"] + poly["zx"])
a1g_formula /= np.linalg.norm(a1g_formula)
if a1g_from_d @ a1g_formula < 0:
    a1g_from_d = -a1g_from_d
print("a1g from the D matrices :", a1g_from_d)
print("(xy+yz+zx)/sqrt3        :", a1g_formula, " overlap", a1g_from_d @ a1g_formula)
c3 = [s for s, det, ang, ax in labels if det > 0 and abs(ang - 120) < 1]
for s in c3:
    print(f"  C3 op {s}: |D^T a1g - a1g| = {np.linalg.norm(d[s].T @ a1g_formula - a1g_formula):.2e}")

# Eg copies: t2g part orthogonal to a1g, and eg = (z2, x2-y2).
c2 = [s for s, det, ang, ax in labels if det > 0 and abs(ang - 180) < 1]
print("C2' ops:", [(s, np.round(ax, 3)) for s, *_ , ax in [(l[0], l[1], l[2], l[3]) for l in labels if l[0] in c2]])
# the twofold along [1,-1,0]
pick = None
for s, det, ang, ax in labels:
    if s in c2 and abs(abs(ax @ np.array([1, -1, 0]) / np.sqrt(2)) - 1) < 1e-6:
        pick = s
print("twofold along [1,-1,0]: op", pick)
e1 = (2 * poly["xy"] - poly["yz"] - poly["zx"]); e1 /= np.linalg.norm(e1)
e1b = (poly["zx"] - poly["yz"]); e1b /= np.linalg.norm(e1b)
e2 = poly["3z2-r2"] / np.linalg.norm(poly["3z2-r2"])
e2b = poly["x2-y2"] / np.linalg.norm(poly["x2-y2"])
for name, vec in (("eg' (2xy-yz-zx)/sqrt6", e1), ("eg' (zx-yz)/sqrt2", e1b),
                  ("eg 3z2-r2", e2), ("eg x2-y2", e2b)):
    print(f"  {name:24s} vec {vec}  C2'[1-10] eigen {vec @ d[pick].T @ vec:+.6f}  "
          f"|C2' v - (v.C2'v) v| {np.linalg.norm(d[pick].T @ vec - (vec @ d[pick].T @ vec) * vec):.1e}")
# the Eg isotypic projector, built from characters: chi_E = 2 (E), -1 (C3), 0 (C2'), +-
# Instead check that span{e1,e1b,e2,e2b} is invariant and orthogonal to a1g.
B = np.column_stack([e1, e1b, e2, e2b])
print("overlap of the Eg vectors with a1g", B.T @ a1g_formula)
for s in ops:
    leak = np.linalg.norm(d[s].T @ B - B @ (B.T @ d[s].T @ B))
    t2g_eg = np.linalg.norm((B[:, 2:].T @ d[s].T @ B[:, :2]))
    if leak > 1e-8 or t2g_eg > 1e-8:
        print("  op", s, "leak", leak, "t2g-eg mixing", t2g_eg)
print("the 4-d Eg space and the t2g/eg split are invariant under all site operations"
      " (no line above means no leak)")

sym = full_group_symmetrizer(calc)
print("full-group symmetrizer nsym", sym.nsym)
for name, vec in (("none", None), ("a1g", a1g_formula), ("eg'", e1), ("eg", e2)):
    ns = np.asarray(c.starting_ns()) if vec is None else seed_ns(calc, vec)
    print(f"  seed {name}: group residual {group_residual(sym, ns)}; minority block Fe1:\n"
          f"{ns[1, 0]}" if vec is not None else f"  seed none: residual {group_residual(sym, ns)}")
np.savez(f"{HERE}/orbitals.npz", a1g=a1g_formula, a1g_from_d=a1g_from_d,
         egp=e1, egp_b=e1b, eg=e2, eg_b=e2b, coef=coef)
