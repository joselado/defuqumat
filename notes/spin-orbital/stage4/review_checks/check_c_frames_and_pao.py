"""Review of Stage 4: which matrix a caller passes to rotated(), and the pseudo-atomic path.

    PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage4/review_checks/check_c_frames_and_pao.py

A  rotated(R) against D(R) h D(R)^T of harmonic_rotation_matrices, and against D(R)^T h D(R)
B  the block on the code's harmonics, angular^T h angular, does not move under rotated()
C  the f shell on the code's harmonics
D  onsite and rotated on pseudo-atomic orbitals (projections="auto"), built by hand
"""
import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__)
from defuqumat.paw.symmetry import harmonic_rotation_matrices
from defuqumat.wannier import onsite as onsite_mod
from defuqumat.wannier.onsite import OnsiteBlock, angular_expansion, radial_keys
from defuqumat.wannier.pao import PAOProjection
from defuqumat.wannier.projections import ParsedProjection
from defuqumat.wannier.ws_vectors import wigner_seitz_vectors
from defuqumat.workflows.wannier import WannierFunctions, _function_sites

np.set_printoptions(precision=4, suppress=True, linewidth=170)


def proj(l, mr, z=(0, 0, 1), x=(1, 0, 0)):
    return ParsedProjection(site_frac=np.zeros(3), l=l, m=mr, z_axis=np.asarray(z, float),
                            x_axis=np.asarray(x, float), radial=1, zona=1.0)


def block_of(trial, matrix):
    return OnsiteBlock(atom=0, symbol="X", spin=None, indices=tuple(range(len(trial))),
                       labels=onsite_mod.function_names(trial), matrix=matrix,
                       angular=angular_expansion(trial), radial=radial_keys(trial))


def herm(n, seed=3):
    r = np.random.default_rng(seed)
    h = r.normal(size=(n, n)) + 1j * r.normal(size=(n, n))
    return h + h.conj().T


def rz(t):
    return np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])


def ry(t):
    return np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])


R = rz(0.3) @ ry(1.1) @ rz(-0.7)          # acts on column vectors, as cartesian_rotations
print("\n=== A. rotated(R) in terms of the code's D(R) ===")
cart = [proj(2, mr) for mr in range(1, 6)]
h = herm(5)
blk = block_of(cart, h)
c = blk.angular[:, 4:9]                    # (5 functions, 5 code harmonics): diag(1, -1, -1, 1, 1)
d = harmonic_rotation_matrices(R[None], 2)[2][0]
hc = c.T @ h @ c                            # the block on the code's harmonics
got = blk.rotated(R).matrix
print("   |rotated(R) - c D h_code D^T c^T|   =", np.abs(got - c @ d @ hc @ d.T @ c.T).max())
print("   |rotated(R) - c D^T h_code D c^T|   =", np.abs(got - c @ d.T @ hc @ d @ c.T).max())
print("   |rotated(R) - D h D^T| (signs of the m = 1 pair forgotten) =", np.abs(got - d @ h @ d.T).max())
print("   so rotated(R_g) is the law of NsSymmetry, n' = D_g n D_g^T, written on Wannier90's functions,")
print("   and the block on the orbitals carried by g, P_g Y_j, is rotated(R_g^T).")

print("\n=== B. the block on the code's harmonics under rotated() ===")
for name, trial in (("cartesian d", cart), ("trigonal d", [proj(2, mr, (1, 1, 1), (1, -1, 0)) for mr in range(1, 6)])):
    b = block_of(trial, h)
    r = b.rotated(R)
    a0, a1 = b.angular[:, 4:9], r.angular[:, 4:9]
    print(f"   {name}: |angular^T h angular, before - after| =",
          np.abs(a0.T @ b.matrix @ a0 - a1.T @ r.matrix @ a1).max())

print("\n=== C. the f shell of Wannier90 on the code's m = 0..6 ===")
f = angular_expansion([proj(3, mr) for mr in range(1, 8)])[:, 9:16]
print(f)

print("\n=== D. pseudo-atomic orbitals ===")
crystal = np.array([[0.0, 0, 0], [0.5, 0.5, 0.5]])
paos = []
for atom in (0, 1):
    for orbital, (label, l) in enumerate((("4S", 0), ("3D", 2), ("4P", 1))):
        for mr in range(1, 2 * l + 2):
            paos.append(PAOProjection(atom=atom, species=0, orbital=orbital, label=label, shell=int(label[0]),
                                      l=l, m=mr, site_frac=crystal[atom]))
nw = len(paos)
irvec, ndegen, _ = wigner_seitz_vectors(np.array([2, 2, 2]), np.eye(3) * 5.0)
rng = np.random.default_rng(2)
hr = rng.normal(size=(len(irvec), nw, nw)) + 0j
r0 = int(np.flatnonzero((irvec == 0).all(axis=1))[0])
hr[r0] = hr[r0] + hr[r0].T
z = np.zeros
w = WannierFunctions(
    num_wann=nw, num_bands=nw, centres=z((nw, 3)), spreads=z(nw), omega_i=0.0, omega_d=0.0, omega_od=0.0,
    kpoints=z((1, 3)), divisions=(2, 2, 2), eigenvalues=z((1, nw)), u_matrix=z((1, nw, nw)), rvectors=irvec,
    degeneracy=ndegen, hoppings=hr, lattice=np.eye(3) * 5.0, disentangled=False, converged=True, iterations=0,
    trial=tuple(paos), atom_symbols=("Fe", "Fe"), **_function_sites(paos, crystal, nw))
b = w.onsite(1)
print("   function_atoms", w.function_atoms)
print("   labels ", b.labels, "\n   radial ", b.radial)
r = b.rotated(R)
print("   rotated labels", r.labels, "\n   rotated radial", r.radial)
print("   |rotated(identity) - block| =", np.abs(b.rotated(np.eye(3)).matrix - b.matrix).max())
dd = [i for i, name in enumerate(b.labels) if name.startswith("3D")]
sub = b.matrix[np.ix_(dd, dd)]
print("   the d part of the rotated s+d+p block against the d block rotated alone:",
      np.abs(r.matrix[np.ix_(dd, dd)] - block_of(cart, sub).rotated(R).matrix).max())
print("   a test that selects the d functions by name.startswith('d') finds", 
      [name for name in b.labels if name.startswith("d")], "on pseudo-atomic labels")
