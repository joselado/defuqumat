"""G: the guide's seed under the full group; a stable first vector on a mirrorless site."""
import sys, os
import numpy as np
import jax.numpy as jnp
import defuqumat
print("defuqumat:", defuqumat.__file__)
from defuqumat import Calculator
from defuqumat.io.pwin import parse_pw_input
from defuqumat.system.builder import build_system
from defuqumat.system.symmetry import Symmetries, cartesian_rotations
from defuqumat.hubbard.occupations import seed_occupations
from defuqumat.hubbard.orbitals import OrbitalBasis, seed_residual, seed_operations
from defuqumat.pseudo.harmonics import real_spherical_harmonics
WT = sys.argv[1]
PSEUDO = os.path.join(WT, "tests/data/pseudo")
FEO = open(os.path.join(WT, "docs/figures/dft-plus-u_feo/feo.in")).read()
calc = Calculator.from_text(FEO, PSEUDO, announce=False)
cal = calc.calculation
seed = np.asarray(seed_occupations(cal, {2: ([1, 1, 1, 1, 1], [0, 1, 0, 0, 0]),
                                         3: ([1, 1, 1, 1, 1], [0, 1, 0, 0, 0])}))
print("guide seed (minority in harmonic 1) under the 12 operations: residual", seed_residual(cal, seed),
      " kept operations:", len(seed_operations(cal, seed)))

W = 5
CUBIC = np.diag([1.0, 0, 0, 1.0, 0])
z, wz = np.polynomial.legendre.leggauss(24)
phi = 2 * np.pi * np.arange(48) / 48
zz, pp = np.meshgrid(z, phi, indexing="ij"); r = np.sqrt(1 - zz**2)
pts = np.stack([r*np.cos(pp), r*np.sin(pp), zz], -1).reshape(-1, 3)
w = (wz[:, None] * np.full(48, 2*np.pi/48)[None]).reshape(-1)
Y = np.asarray(real_spherical_harmonics(jnp.asarray(pts), 2))[:, 4:9]
c = pts @ (np.ones(3)/np.sqrt(3))
T = np.einsum("p,pa,pb->ab", w*0.5*(3*c**2-1), Y, Y)
feo = build_system(parse_pw_input(FEO))
g = feo.symmetry_group(parent=True)
R = np.asarray(cartesian_rotations(feo.cell, g))
keep = [s for s in range(g.nsym) if abs(abs(np.trace(R[s])) - 3) < 1e-6 or abs(np.trace(R[s]*np.linalg.det(R[s]))) < 1e-6]
sub = Symmetries(rotations=tuple(g.rotations[s] for s in keep), translations=tuple(g.translations[s] for s in keep))
def largest(p):
    norms = np.linalg.norm(p, axis=0)
    top = int(np.flatnonzero(norms >= norms.max() - 1e-8)[0])
    a = p[:, top] / norms[top]
    return a
prev = {}
for lam in (0.0, 1e-8, 1e-7, 1e-5, 1e-3, 1e-2, 1e-1):
    b = OrbitalBasis.build(feo, {2: 2, 3: 2}, {2: CUBIC + lam*T, 3: CUBIC + lam*T}, group=sub)
    out = []
    for n, k in enumerate(b.doublets(2)):
        v = b.vectors[2][k]; p = v @ v.T
        a_code, a_new = v[:, 0], largest(p)
        norms = np.round(np.linalg.norm(p, axis=0), 6)
        d_code = "" if (n, "c") not in prev else f"{np.abs(a_code - prev[(n, 'c')]).max():.3f}"
        d_new = "" if (n, "n") not in prev else f"{np.abs(a_new - prev[(n, 'n')]).max():.3f}"
        prev[(n, "c")], prev[(n, "n")] = a_code, a_new
        out.append(f"copy {n}: step of a, rule of the code {d_code}, largest column {d_new}")
    print(f" lambda {lam:g}: " + "; ".join(out))
