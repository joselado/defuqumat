"""Review of Stage 4, checks that need no SCF.

    PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage4/review_checks/check_a_no_scf.py

A  harmonic_rotations: the refactor against the parent commit e576aeaf, bit for bit
B  the signs of angular_expansion for cartesian p, d
C  a consistent flip of the code's m = 1 pair: does the rotated block move?
D  rotated(): p and f shells against a quadrature of explicit polynomials
E  rotated(): the order of the rows when the shells are not in ascending l, and `indices`
F  the guards: |M M^T - 1|, spinors, a frame that is not orthonormal
G  onsite(-1), onsite on a hand-built WannierFunctions, R outside the Wigner-Seitz set
H  _function_sites: tolerance, sites that are no atom
I  _hr.dat: read Wannier90's file, write it back, compare the text byte for byte
"""
import gzip
import importlib.util
import os
import subprocess
import sys
import tempfile

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
np.set_printoptions(precision=5, suppress=True, linewidth=170)

from defuqumat.io.pwin import parse_pw_input
from defuqumat.paw import symmetry as new_sym
from defuqumat.system.builder import build_system
from defuqumat.system.symmetry import cartesian_rotations
from defuqumat.wannier import files, onsite as onsite_mod
from defuqumat.wannier.onsite import OnsiteBlock, angular_expansion, radial_keys
from defuqumat.wannier.projections import ParsedProjection
from defuqumat.wannier.ws_vectors import wigner_seitz_vectors
from defuqumat.workflows.wannier import WannierFunctions, _function_sites

# =====================================================================================
print("\n=== A. harmonic_rotations against the parent commit ===")
old_src = subprocess.run(["git", "-C", ROOT, "show", "e576aeaf:defuqumat/paw/symmetry.py"],
                         capture_output=True, text=True, check=True).stdout
tmp = tempfile.mkdtemp()
with open(os.path.join(tmp, "old_paw_symmetry.py"), "w") as fh:
    fh.write(old_src)
spec = importlib.util.spec_from_file_location("old_paw_symmetry", os.path.join(tmp, "old_paw_symmetry.py"))
old_sym = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old_sym)
print("old module has harmonic_rotation_matrices:", hasattr(old_sym, "harmonic_rotation_matrices"))
CELLS = {"FeO": "docs/figures/dft-plus-u_feo/feo.in", "Si": "benchmarks/si-1k.in",
         "hexagonal (bn)": "notes/qe-writer/inputs/bn-ldau-soc.in",
         "Si8": "benchmarks/si8-1k.in"}
for name, path in CELLS.items():
    try:
        system = build_system(parse_pw_input(open(os.path.join(ROOT, path)).read()))
    except Exception as error:      # a cell that needs a file this script does not have
        print(f"   {name}: could not build ({type(error).__name__}: {str(error)[:80]})")
        continue
    for label, group in (("in force", system.symmetry_group(nosym=system.nosym)),
                         ("parent", system.symmetry_group(parent=True))):
        rot = cartesian_rotations(system.cell, group)
        a = old_sym.harmonic_rotations(system.cell, group, 3)
        b = new_sym.harmonic_rotations(system.cell, group, 3)
        same = all(np.array_equal(x, y) for x, y in zip(a, b))
        worst = max(np.abs(x - y).max() for x, y in zip(a, b))
        print(f"   {name:15s} {label:8s} nsym {group.nsym:3d} rotations {type(rot).__name__} {rot.dtype}"
              f"  bit-identical: {same}  max |old - new| = {worst:.1e}")

# =====================================================================================
print("\n=== B. signs of angular_expansion (cartesian frame) ===")


def proj(l, mr, z=(0, 0, 1), x=(1, 0, 0), site=(0, 0, 0), zona=1.0, radial=1, spin=None):
    return ParsedProjection(site_frac=np.asarray(site, float), l=l, m=mr, z_axis=np.asarray(z, float),
                            x_axis=np.asarray(x, float), radial=radial, zona=zona, spin=spin)


for l, names in ((1, ("pz", "px", "py")), (2, ("dz2", "dxz", "dyz", "dx2-y2", "dxy"))):
    c = angular_expansion([proj(l, mr) for mr in range(1, 2 * l + 2)])
    block = c[:, l * l:(l + 1) ** 2]
    outside = np.abs(np.delete(c, np.s_[l * l:(l + 1) ** 2], axis=1)).max()
    print(f"   l = {l} {names}: block on the code's m = 0..{2 * l}\n{block}\n   outside the l block: {outside:.1e}")
# explicit polynomials: the code's harmonics against xz, yz
from defuqumat.pseudo.harmonics import real_spherical_harmonics
import jax.numpy as jnp
rng = np.random.default_rng(0)
v = rng.normal(size=(50, 3)); v /= np.linalg.norm(v, axis=1)[:, None]
y = np.asarray(real_spherical_harmonics(jnp.asarray(v), 2))
fpi = 4 * np.pi
print("   code Y_2,1 + sqrt(15/4pi) x z:", np.abs(y[:, 5] + np.sqrt(15 / fpi) * v[:, 0] * v[:, 2]).max(),
      "  code Y_2,2 + sqrt(15/4pi) y z:", np.abs(y[:, 6] + np.sqrt(15 / fpi) * v[:, 1] * v[:, 2]).max())
print("   code Y_1,1 + sqrt(3/4pi) x:", np.abs(y[:, 2] + np.sqrt(3 / fpi) * v[:, 0]).max(),
      "  code Y_1,2 + sqrt(3/4pi) y:", np.abs(y[:, 3] + np.sqrt(3 / fpi) * v[:, 1]).max())

# =====================================================================================
print("\n=== C. a consistent flip of the code's m = 1 d pair ===")


def euler(a, b, c):
    def rz(t):
        return np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])

    def ry(t):
        return np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
    return rz(a) @ ry(b) @ rz(c)


def block_of(trial, matrix, radial=None, spinors=False):
    return OnsiteBlock(atom=0, symbol="X", spin=None, indices=tuple(range(10, 10 + len(trial))),
                       labels=onsite_mod.function_names(trial), matrix=matrix,
                       angular=angular_expansion(trial),
                       radial=radial if radial is not None else radial_keys(trial), spinors=spinors)


def herm(n, seed=3):
    r = np.random.default_rng(seed)
    h = r.normal(size=(n, n)) + 1j * r.normal(size=(n, n))
    return h + h.conj().T


F = euler(0.3, 1.1, -0.7)
trial_d = [proj(2, mr, (1, 1, 1), (1, -1, 0)) for mr in range(1, 6)]
h5 = herm(5)
reference = block_of(trial_d, h5).rotated(F)
real_harm = real_spherical_harmonics
SIGN = np.ones(16); SIGN[[5, 6]] = -1.0


def flipped(vectors, lmax):
    out = real_harm(vectors, lmax)
    return out * jnp.asarray(SIGN[: (lmax + 1) ** 2])


import defuqumat.pseudo.harmonics as harm_mod
harm_mod.real_spherical_harmonics = flipped      # onsite._code_harmonics imports it at call time
new_sym.real_spherical_harmonics = flipped       # the fit of D
flipped_block = block_of(trial_d, h5).rotated(F)
print("   |rotated matrix, flipped harmonics - reference| =", np.abs(flipped_block.matrix - reference.matrix).max())
print("   |angular, flipped - reference|                  =", np.abs(flipped_block.angular - reference.angular).max())
harm_mod.real_spherical_harmonics = real_harm
new_sym.real_spherical_harmonics = real_harm
print("   so a change of convention in both places leaves the rotated matrix alone; `angular` follows it.")
# the one-sided mutations: the sign wrong in the expansion of the functions only, or in D only
harm_mod.real_spherical_harmonics = flipped
one = block_of(trial_d, h5).rotated(F)
harm_mod.real_spherical_harmonics = real_harm
print("   sign flipped in angular_expansion and _standard only (D as it is): |rotated - reference| =",
      np.abs(one.matrix - reference.matrix).max())
new_sym.real_spherical_harmonics = flipped
two = block_of(trial_d, h5).rotated(F)
new_sym.real_spherical_harmonics = real_harm
print("   sign flipped in the fit of D only:                                 |rotated - reference| =",
      np.abs(two.matrix - reference.matrix).max())
# and what no rotation sees: the block's own `angular` used with the wrong side, c h c^T for c^T h c
blk_t = block_of(trial_d, h5)
c_t = blk_t.angular[:, 4:9]
print("   trigonal d: |c^T h c - c h c^T| =", np.abs(c_t.T @ h5 @ c_t - c_t @ h5 @ c_t.T).max(),
      "; cartesian d: the same is",
      np.abs((lambda c: c.T @ h5 @ c - c @ h5 @ c.T)(angular_expansion([proj(2, mr) for mr in range(1, 6)])[:, 4:9])).max())

# =====================================================================================
print("\n=== D. p and f shells against a quadrature of explicit polynomials ===")


def polys(v):
    x, y, z = v.T
    out = {(0, 1): np.full_like(x, 1 / np.sqrt(fpi)),
           (1, 1): np.sqrt(3 / fpi) * z, (1, 2): np.sqrt(3 / fpi) * x, (1, 3): np.sqrt(3 / fpi) * y,
           (2, 1): np.sqrt(5 / (4 * fpi)) * (3 * z * z - 1), (2, 2): np.sqrt(15 / fpi) * x * z,
           (2, 3): np.sqrt(15 / fpi) * y * z, (2, 4): np.sqrt(15 / (4 * fpi)) * (x * x - y * y),
           (2, 5): np.sqrt(15 / fpi) * x * y,
           # Wannier90 user guide, Table 3.1, l = 3
           (3, 1): 0.25 * np.sqrt(7 / np.pi) * (5 * z ** 3 - 3 * z),
           (3, 2): 0.25 * np.sqrt(10.5 / np.pi) * (5 * z * z - 1) * x,
           (3, 3): 0.25 * np.sqrt(10.5 / np.pi) * (5 * z * z - 1) * y,
           (3, 4): 0.25 * np.sqrt(105 / np.pi) * z * (x * x - y * y),
           (3, 5): 0.5 * np.sqrt(105 / np.pi) * x * y * z,
           (3, 6): 0.25 * np.sqrt(17.5 / np.pi) * (x ** 3 - 3 * x * y * y),
           (3, 7): 0.25 * np.sqrt(17.5 / np.pi) * (3 * x * x * y - y ** 3)}
    return out


def sphere():
    t, wt = np.polynomial.legendre.leggauss(20)
    phi = np.arange(40) * 2 * np.pi / 40
    ct, ph = np.meshgrid(t, phi, indexing="ij")
    st = np.sqrt(1 - ct ** 2)
    v = np.stack([st * np.cos(ph), st * np.sin(ph), ct], axis=-1).reshape(-1, 3)
    w = (wt[:, None] * np.full(40, 2 * np.pi / 40)[None, :]).reshape(-1)
    return v, w


def tframe(z, x):
    z = np.asarray(z, float) / np.linalg.norm(z); x = np.asarray(x, float) / np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


def expected(trial, order, frame, matrix):
    v, w = sphere()
    a = np.array([polys(v @ tframe(p.z_axis, p.x_axis).T)[(p.l, p.m)] for p in trial])
    turned = polys(v @ np.asarray(frame).T)
    b = np.array([turned[key] for key in order])
    m = (b * w) @ a.T
    return m @ matrix @ m.T, m


for l in (1, 2, 3):
    trial = [proj(l, mr, (1, 2, -1), (1, 0, 1)) for mr in range(1, 2 * l + 2)]
    h = herm(2 * l + 1, seed=l)
    got = block_of(trial, h).rotated(F)
    want, m = expected(trial, [(l, mr) for mr in range(1, 2 * l + 2)], F, h)
    wrong, _ = expected(trial, [(l, mr) for mr in range(1, 2 * l + 2)], F.T, h)
    print(f"   l = {l}: |rotated - quadrature| = {np.abs(got.matrix - want).max():.1e}   "
          f"against the transposed frame: {np.abs(got.matrix - wrong).max():.2f}   labels {got.labels}")
# which matrix carries a function: the lobe along u. In the frame whose z is u, dz2 is the lobe.
u = np.array([1.0, 1.0, 1.0]) / np.sqrt(3)
frame_u = tframe(u, (1, -1, 0))
cart = [proj(2, mr) for mr in range(1, 6)]
m = block_of(cart, herm(5)).rotation(frame_u)
v, w = sphere()
lobe = np.sqrt(5 / (4 * fpi)) * (3 * (v @ u) ** 2 - 1)
coef = np.array([(polys(v)[(2, mr)] * w) @ lobe for mr in range(1, 6)])
print("   rows of the frame are the local axes: |M[dz2 row] - <d_j | lobe along z_local>| =",
      np.abs(m[0] - coef).max())

# =====================================================================================
print("\n=== E. the order of the rows, and `indices` ===")
trial = [proj(2, mr) for mr in range(1, 6)] + [proj(0, 1)]          # d listed before s, one radial key
blk = block_of(trial, herm(6))
rot = blk.rotated(np.eye(3))
print("   input labels ", blk.labels, " indices", blk.indices)
print("   output labels", rot.labels, " indices", rot.indices)
print("   |rotated(identity) - input| =", np.abs(rot.matrix - blk.matrix).max(),
      "  (the s row moved first; `indices` did not move with it)")
perm = [5, 0, 1, 2, 3, 4]
print("   |rotated(identity) - input permuted to (s, d)| =",
      np.abs(rot.matrix - blk.matrix[np.ix_(perm, perm)]).max())
# two radial keys interleaved: 3s, 3d(5), 4s given as s(r=1), d(r=1) share a key and s(r=2) alone
trial = [proj(0, 1, radial=2)] + [proj(2, mr) for mr in range(1, 6)] + [proj(0, 1)]
blk = block_of(trial, herm(7))
rot = blk.rotated(np.eye(3))
print("   keys", blk.radial, "\n   output labels", rot.labels, " radial", rot.radial, " indices", rot.indices)
# hybrids: sp3 turned by the identity are (s, pz, px, py), not the hybrids
trial = [proj(-3, mr) for mr in range(1, 5)]
blk = block_of(trial, herm(4))
print("   sp3:", blk.labels, "->", blk.rotated(np.eye(3)).labels,
      " |rotated(identity) - input| =", np.abs(blk.rotated(np.eye(3)).matrix - blk.matrix).max())

# =====================================================================================
print("\n=== F. the guards ===")
cases = {
    "five d functions, dz2 along z and along x (not orthonormal)":
        ([proj(2, 1), proj(2, 1, (1, 0, 0), (0, 0, 1)), proj(2, 2), proj(2, 3), proj(2, 5)], {}),
    "the same function five times":
        ([proj(2, 2)] * 5, {}),
    "d in two frames mixed (z2, xz, yz of the cubic frame; x2-y2, xy of a trigonal frame)":
        ([proj(2, 1), proj(2, 2), proj(2, 3), proj(2, 4, (1, 1, 1), (1, -1, 0)),
          proj(2, 5, (1, 1, 1), (1, -1, 0))], {}),
    "spinors": ([proj(2, mr, spin=1) for mr in range(1, 6)], dict(spinors=True)),
}
for name, (trial, kw) in cases.items():
    try:
        block_of(trial, herm(len(trial)), **kw).rotated(F)
        print(f"   {name}: NOT refused")
    except Exception as error:
        print(f"   {name}: {type(error).__name__}: {str(error)[:110]}")
d = block_of(cart, herm(5))
for name, frame in (("not orthonormal", np.diag([1.0, 1.0, 1.1])), ("shape (2, 3)", np.eye(3)[:2]),
                    ("scaled by 1 + 1e-9", np.eye(3) * (1 + 1e-9))):
    try:
        d.rotated(frame)
        print(f"   frame {name}: NOT refused")
    except Exception as error:
        print(f"   frame {name}: {type(error).__name__}: {str(error)[:90]}")

# =====================================================================================
print("\n=== G. onsite on a hand-built set ===")


def fake_set(trial, crystal, symbols, mp=(3, 3, 3), lattice=None, spinors=False, seed=1):
    lattice = np.eye(3) * 5.0 if lattice is None else lattice
    irvec, ndegen, _ = wigner_seitz_vectors(np.asarray(mp), lattice)
    nw = len(trial)
    r = np.random.default_rng(seed)
    hr = r.normal(size=(len(irvec), nw, nw)) + 1j * r.normal(size=(len(irvec), nw, nw))
    # H(-R) = H(R)^dagger
    for i, vec in enumerate(irvec):
        j = int(np.flatnonzero((irvec == -vec).all(axis=1))[0])
        if j > i:
            hr[j] = hr[i].conj().T
        elif j == i:
            hr[i] = hr[i] + hr[i].conj().T
    z = np.zeros
    return WannierFunctions(
        num_wann=nw, num_bands=nw, centres=z((nw, 3)), spreads=z(nw), omega_i=0.0, omega_d=0.0,
        omega_od=0.0, kpoints=z((1, 3)), divisions=mp, eigenvalues=z((1, nw)), u_matrix=z((1, nw, nw)),
        rvectors=irvec, degeneracy=ndegen, hoppings=hr, lattice=lattice, disentangled=False,
        converged=True, iterations=0, spinors=spinors, trial=tuple(trial), atom_symbols=tuple(symbols),
        **_function_sites(trial, np.asarray(crystal, float), nw))


crystal = np.array([[0.0, 0, 0], [0.25, 0.25, 0.25]])
trial = ([proj(0, 1, site=(0, 0, 0))] + [proj(1, mr, site=(1, 0, 0)) for mr in (1, 2, 3)]
         + [proj(0, 1, site=(0.125, 0.125, 0.125))] + [proj(0, 1, site=(0.6, 0.1, 0.1))]
         + [proj(-3, mr, site=(-0.75, 0.25, 0.25)) for mr in (1, 2, 3, 4)])
w = fake_set(trial, crystal, ("Si", "Ge"))
print("   function_atoms", w.function_atoms, "\n   function_cells", w.function_cells.tolist())
b0 = w.onsite(0)
r_minus = int(np.flatnonzero((w.rvectors == [-1, 0, 0]).all(axis=1))[0])
r_plus = int(np.flatnonzero((w.rvectors == [1, 0, 0]).all(axis=1))[0])
r_zero = int(np.flatnonzero((w.rvectors == [0, 0, 0]).all(axis=1))[0])
print("   s (cell 0), p (cell a1): block[s, pz] is hoppings[R=-a1, s, pz]:",
      b0.matrix[0, 1] == w.hoppings[r_minus, 0, 1], "; block[pz, s] is hoppings[R=+a1, pz, s]:",
      b0.matrix[1, 0] == w.hoppings[r_plus, 1, 0], "; Hermitian:",
      np.abs(b0.matrix - b0.matrix.conj().T).max())
print("   p-p elements are R = 0:", np.array_equal(b0.matrix[1:, 1:], w.hoppings[r_zero][1:4, 1:4]))
try:
    b = w.onsite(-1)
    print("   onsite(-1): NOT refused. atom", b.atom, "symbol", repr(b.symbol), "indices", b.indices,
          "labels", b.labels)
except Exception as error:
    print("   onsite(-1):", type(error).__name__, str(error)[:100])
try:
    w.onsite(2)
except Exception as error:
    print("   onsite(2) (no such atom):", type(error).__name__, str(error)[:120])
# R outside the Wigner-Seitz set although H(R) is defined modulo the mesh
for mp, cell in (((3, 3, 3), (2, 0, 0)), ((2, 2, 2), (1, 0, 0)), ((1, 1, 1), (1, 0, 0)), ((4, 4, 1), (0, 0, 1))):
    trial = [proj(0, 1, site=(0, 0, 0))] + [proj(1, mr, site=cell) for mr in (1, 2, 3)]
    wf = fake_set(trial, crystal, ("Si", "Ge"), mp=mp)
    inside = bool((wf.rvectors == -np.array(cell)).all(axis=1).any())
    try:
        wf.onsite(0)
        deg = wf.degeneracy[np.flatnonzero((wf.rvectors == -np.array(cell)).all(axis=1))[0]]
        print(f"   mesh {mp}, s at 0 and p at {cell}: block returned, -R in the set: {inside}, ndegen {deg}")
    except Exception as error:
        print(f"   mesh {mp}, s at 0 and p at {cell}: -R in the set: {inside}; {type(error).__name__}: {str(error)[:95]}")
# spinor labels
trial = [proj(1, mr, spin=s) for mr in (1, 2, 3) for s in (1, -1)]
wf = fake_set(trial, crystal, ("Si", "Ge"), spinors=True)
print("   spinor set: labels", wf.onsite(0).labels, " (the spin is not in the label)")
# SCDM-like: no trial
wf = fake_set((), crystal, ("Si", "Ge"))
try:
    wf.onsite(0)
except Exception as error:
    print("   no trial:", type(error).__name__, str(error)[:90])

# =====================================================================================
print("\n=== H. _function_sites ===")
crystal2 = np.array([[0.0, 0, 0], [0.5, 0.5, 0.5], [1 / 3, 2 / 3, 0.0]])
for site in ((1 / 3, 2 / 3, 0), (0.333333, 0.666667, 0), (0.33333, 0.66667, 0), (0.3333, 0.6667, 0),
             (-2 / 3, 2 / 3, 1.0), (0.999999, 0, 0)):
    out = _function_sites([proj(0, 1, site=site)], crystal2, 1)
    print(f"   site {tuple(round(x, 6) for x in site)} -> atom {out['function_atoms'][0]}, cell {out['function_cells'][0].tolist()}")

# =====================================================================================
print("\n=== I. _hr.dat byte for byte ===")
ref = os.path.join(ROOT, "tests/data/wannier/si/si_hr.dat.gz")
irvec, ndegen, hr = files.read_hr(ref)
out_path = os.path.join(tmp, "back_hr.dat")
files.write_hr(out_path, irvec, ndegen, hr)
theirs = gzip.open(ref, "rt").read().split("\n")
ours = open(out_path).read().split("\n")
print("   lines:", len(theirs), len(ours), " header theirs:", repr(theirs[0]), " ours:", repr(ours[0]))
different = [i for i, (a, b) in enumerate(zip(theirs, ours)) if a != b]
print("   lines that differ as text:", len(different), " first few:", different[:5])
for i in different[1:4]:
    print("      theirs", repr(theirs[i]), "\n      ours  ", repr(ours[i]))
neg_zero = sum(1 for i in different[1:] if theirs[i].replace("-0.000000", " 0.000000") == ours[i].replace("-0.000000", " 0.000000"))
print("   of these, differing only by the sign of a printed zero:", neg_zero)
print("   hr shape", hr.shape, " nrpts", len(irvec), " sum 1/ndegen", (1 / ndegen).sum())
# the F12.6 field: what a value below -9999.999999 eV does to the columns
big = hr.copy(); big[0, 0, 0] = -12345.678901 + 0j
files.write_hr(out_path, irvec, ndegen, big)
try:
    files.read_hr(out_path)
    print("   a value of -12345.678901 eV reads back")
except Exception as error:
    print("   a value of -12345.678901 eV:", type(error).__name__, str(error)[:80])
