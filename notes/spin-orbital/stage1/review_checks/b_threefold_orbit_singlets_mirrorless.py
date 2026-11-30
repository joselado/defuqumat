"""B: the cell 'four' (threefold orbit), singlet signs, blocks law, l=3, the mirrorless site."""
import sys, os, warnings
from types import SimpleNamespace
import numpy as np
import jax.numpy as jnp
import defuqumat
print("defuqumat:", defuqumat.__file__)
from defuqumat.io.pwin import parse_pw_input
from defuqumat.system.builder import build_system
from defuqumat.system.symmetry import Symmetries, atom_mapping, cartesian_rotations
from defuqumat.hubbard.orbitals import (OrbitalBasis, orbital_order, _operation_keys,
                                        _isotypic_parts, axis_angle)
from defuqumat.hubbard.occupations import build_ns_symmetry
from defuqumat.paw.symmetry import harmonic_rotations
from defuqumat.pseudo.harmonics import real_spherical_harmonics

WT = sys.argv[1]
W = 5
CUBIC = np.diag([1.0, 0, 0, 1.0, 0])

def sphere(nz=24, nphi=48):
    z, wz = np.polynomial.legendre.leggauss(nz)
    phi = 2 * np.pi * np.arange(nphi) / nphi
    zz, pp = np.meshgrid(z, phi, indexing="ij")
    r = np.sqrt(1 - zz ** 2)
    pts = np.stack([r * np.cos(pp), r * np.sin(pp), zz], -1).reshape(-1, 3)
    w = (wz[:, None] * np.full(nphi, 2 * np.pi / nphi)[None]).reshape(-1)
    return pts, w
PTS, WTS = sphere()
def harm(points, l=2):
    return np.asarray(real_spherical_harmonics(jnp.asarray(points), l))[:, l*l:(l+1)**2]
Y = harm(PTS)
def p2(n):
    n = np.asarray(n, float); n = n / np.linalg.norm(n)
    c = PTS @ n
    return np.einsum("p,pa,pb->ab", WTS * 0.5 * (3 * c**2 - 1), Y, Y)

FOUR = """&control
 calculation = 'scf'
/
&system
 ibrav = 1, celldm(1) = 8.0, nat = 4, ntyp = 1, ecutwfc = 20,
 occupations = 'smearing', degauss = 0.02
/
&electrons
/
ATOMIC_SPECIES
 Fe 55.8 Fe.upf
ATOMIC_POSITIONS {crystal}
 Fe  0.21  0.21  0.21
 Fe  0.21 -0.21 -0.21
 Fe -0.21  0.21 -0.21
 Fe -0.21 -0.21  0.21
K_POINTS automatic
 2 2 2 0 0 0
"""
system = build_system(parse_pw_input(FOUR))
group = system.symmetry_group(parent=True)
print("four: nsym", group.nsym, "symmorphic", group.symmorphic)
axes = [np.array(a, float) for a in ((1,1,1),(1,-1,-1),(-1,1,-1),(-1,-1,1))]
ref = {i: CUBIC + 0.3 * p2(axes[i]) for i in range(4)}
basis = OrbitalBasis.build(system, {i: 2 for i in range(4)}, ref)
print("reference residual removed by the average:", basis.reference_residual)
for i in range(4):
    print(" atom", i, [(m.dimension, m.copies, m.copy, round(m.reference, 4)) for m in basis.multiplets[i]],
          "sigma axis", np.round(basis.frames[i].reflection_axis, 3), "g0 axis", np.round(basis.frames[i].turn_axis, 3))
D = np.asarray(harmonic_rotations(system.cell, group, 2)[2])
mapping = basis.mapping
# the +-1 of the singlet under each operation
sing = [k for k, m in enumerate(basis.multiplets[0]) if m.dimension == 1][0]
o1 = np.array([[float(basis.vectors[int(mapping[s, i])][sing][:, 0] @ D[s] @ basis.vectors[i][sing][:, 0])
                for i in range(4)] for s in range(group.nsym)])
print("singlet o1 over (s, i): +1 count", int((o1 > 0.5).sum()), " -1 count", int((o1 < -0.5).sum()),
      " max | |o1| - 1 |", float(np.abs(np.abs(o1) - 1).max()))
# site-group operations only
site = [(s, i) for s in range(group.nsym) for i in range(4) if mapping[s, i] == i]
print("  on site-group operations: min o1", min(o1[s, i] for s, i in site))
# law of tau and of blocks on a random collinear ns, images from NsSymmetry
setup = SimpleNamespace(types=[0]*4, atoms=[0,1,2,3], noncolin=False,
                        species=[SimpleNamespace(l=2)], nslot=4, ldmx=W, ldims=[W]*4)
sym = build_ns_symmetry(setup, system.cell, system.structure, group)
rng = np.random.default_rng(1)
x = rng.normal(size=(2, 4, W, W)); ns = x + np.swapaxes(x, -1, -2)
ns[0] += 4 * np.eye(W)
images = np.asarray(sym.images(ns))
worst_tau = worst_blk_with = worst_blk_without = 0.0
cyc3 = 0
for s in range(group.nsym):
    perm = mapping[s]
    if any(perm[perm[i]] != i for i in range(4)):
        cyc3 += 1
    src = orbital_order(ns, setup, basis)
    dst = orbital_order(images[s], setup, basis)
    for i in range(4):
        j = int(mapping[s, i])
        for ch in ("majority", "minority"):
            for k in basis.doublets(i):
                law = basis.transform_tau(src[i][ch].tau[k], s, i, k)
                worst_tau = max(worst_tau, float(np.abs(law - np.array(dst[j][ch].tau[k])).max()))
            # the block singlet - doublet
            for k in basis.doublets(i):
                key = (min(sing, k), max(sing, k))
                n0 = src[i][ch].blocks[key]; n1 = dst[j][ch].blocks[key]
                o = basis.operation(s, i, k)
                if sing < k:
                    pred = n0 @ o.T
                else:
                    pred = o @ n0
                worst_blk_without = max(worst_blk_without, float(np.abs(pred - n1).max()))
                worst_blk_with = max(worst_blk_with, float(np.abs(o1[s, i] * pred - n1).max()))
print("operations whose permutation is not an involution:", cyc3, "of", group.nsym)
print("law of tau, worst:", worst_tau)
print("block a1-E under g: with the singlet's +-1:", worst_blk_with, " without it:", worst_blk_without)

# l = 3 at the FeO site, and at a cubic site: the parts
feo = build_system(parse_pw_input(open(os.path.join(WT, "docs/figures/dft-plus-u_feo/feo.in")).read()))
g = feo.symmetry_group(parent=True)
R = np.asarray(cartesian_rotations(feo.cell, g))
for l in (1, 2, 3):
    Dl = np.asarray(harmonic_rotations(feo.cell, g, 3)[l])
    parts = _isotypic_parts(Dl, R)
    print("FeO site, l =", l, [(p["dimension"], p["copies"], p["kind"]) for p in parts])

# a mirrorless site: the C3 subgroup (with inversion) of the FeO group, basis with group=
keep = [s for s in range(g.nsym) if abs(abs(np.trace(R[s])) - 3) < 1e-6 or abs(np.trace(R[s] * np.linalg.det(R[s]))) < 1e-6]
sub = Symmetries(rotations=tuple(g.rotations[s] for s in keep), translations=tuple(g.translations[s] for s in keep))
print("mirrorless subgroup: nsym", sub.nsym)
T = p2((1, 1, 1))
rng = np.random.default_rng(3)
st = rng.normal(size=W); blk = np.outer(st, st) / (st @ st)
prev = None
for lam in (0.0, 1e-8, 1e-7, 1e-5, 1e-3, 1e-2):
    b = OrbitalBasis.build(feo, {2: 2, 3: 2}, {2: CUBIC + lam * T, 3: CUBIC + lam * T}, group=sub)
    kinds = [(m.dimension, m.copies, m.kind) for m in b.multiplets[2]]
    k0 = b.doublets(2)[0]
    a = b.vectors[2][k0][:, 0]
    tau = b.pseudospin(blk, 2, k0)
    th = np.degrees(np.arctan2(tau[0], tau[2]))
    print(f"  lambda {lam:g}: reflection {b.frames[2].reflection}, a = {np.round(a, 4)}, theta of a fixed state {th:8.3f} deg",
          "" if prev is None else f" |a - a_prev| {np.abs(a - prev).max():.3f}")
    prev = a
print("  kinds", kinds)
