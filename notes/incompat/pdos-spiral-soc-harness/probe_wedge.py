"""Review probe: the wedge rule of section 2.3 at the starting density.

Usage: probe_wedge.py <worktree> <zigzag|fcc> <angle1> [p]

One fixed-density diagonalisation on the wedge of the spin space group and one
on the whole grid (nosym). The wedge is completed with the scalar rule
(D^l x identity on amplitudes turned by exp(-i sigma pi q.tau_a)) and with the
three wrong rules, and each is compared with the whole grid.
"""
import sys
import time
from pathlib import Path

import numpy as np
import jax.numpy as jnp

import defuqumat

print("defuqumat from", defuqumat.__file__)
from defuqumat.io.pwin import parse_pw_input
from defuqumat.projwfc.channels import projection_channels
from defuqumat.projwfc.projections import (
    atomic_orbitals, build_projection_symmetry, calculation_channels)
from defuqumat.pseudo import read_upf
from defuqumat.scf.driver import Calculation
from defuqumat.system.builder import build_system
from defuqumat.workflows.nscf import fixed_density_states

root = Path(sys.argv[1])
case, angle1 = sys.argv[2], sys.argv[3]
with_p = len(sys.argv) > 4 and sys.argv[4] == "p"
PSEUDO = root / "tests" / "data" / "pseudo"

ZIGZAG = """\
 &control
    calculation = 'scf'
 /
 &system
    ibrav = 6, celldm(1) = 12.0, celldm(3) = 0.83333333333333,
    nat = 2, ntyp = 1, ecutwfc = 25.0,
    occupations = 'smearing', smearing = 'gaussian', degauss = 0.10
    noncolin = .true.
    starting_magnetization(1) = 0.6
    angle1(1) = 90.0
    spiral_q(1) = 0.0, spiral_q(2) = 0.0, spiral_q(3) = 0.25
    nbnd = 8
 /
 &electrons
    mixing_beta = 0.3
    conv_thr = 1.0d-13
 /
ATOMIC_SPECIES
 H  1.008  H.pz-vbc.UPF
ATOMIC_POSITIONS (crystal)
 H  0.06 0.0 0.0
 H -0.06 0.0 0.5
K_POINTS {automatic}
 3 3 4 0 0 0
"""
if case == "zigzag":
    text = ZIGZAG
else:
    text = (root / "tests/data/qe/h-fcc-spiral-scan.in").read_text().replace(
        "nosym = .true., noinv = .true.", "noinv = .true."
    ).replace("spiral_q(3) = 0.0", "spiral_q(3) = 0.125")
text = text.replace("angle1(1) = 90.0", f"angle1(1) = {angle1}")
if with_p:
    text = (text.replace(" H  1.008  H.pz-vbc.UPF", " Si 28.086 Si.pz-vbc.UPF")
            .replace("\n H ", "\n Si ").replace("ecutwfc = 25.0", "ecutwfc = 12.0")
            .replace("degauss = 0.01,", "degauss = 0.05,")
            .replace("nbnd = 8", "nbnd = 12"))


def nosym(t):
    if "noinv = .true." in t:
        return t.replace("noinv = .true.", "noinv = .true., nosym = .true.")
    return t.replace("    noncolin = .true.", "    noncolin = .true.\n    nosym = .true.")


def solve(t):
    system = build_system(parse_pw_input(t))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    calc = Calculation(system, pseudos)
    rho = calc.starting_density()
    t0 = time.time()
    calc, _, eig, psi = fixed_density_states(system, pseudos, rho, conv_thr=1.0e-10,
                                             calculation=calc)
    print("  solved", system.kpoints.nk, "k in", round(time.time() - t0, 1), "s")
    w, _ = calc.occupations(jnp.asarray(eig))
    w = np.asarray(w)[0]                                   # (nk, nbnd), k weights inside
    nk, npwx = system.kpoints.nk, calc.basis.planewaves.npwx
    phi2 = np.asarray(atomic_orbitals(calc, "ortho-atomic"))
    phi = np.concatenate([phi2[:nk, :npwx], phi2[nk:, npwx:]], axis=1)
    c = np.einsum("kgi,kbg->kib", phi.conj(), np.asarray(psi)[0])   # (nk, ncol, nbnd)
    return system, pseudos, calc, np.asarray(eig)[0], w, c


print("wedge:")
sy, pseudos, calc_w, eig_w, w_w, c_w = solve(text)
print("whole grid:")
sf, _, calc_f, eig_f, w_f, c_f = solve(nosym(text))
group = calc_w.symmetries
print("nsym", group.nsym, "nk wedge", sy.kpoints.nk, "nk full", sf.kpoints.nk,
      "use_symmetry", calc_w.use_symmetry, calc_f.use_symmetry)
print("sum of weights", w_w.sum(), w_f.sum())

spinor = calculation_channels(calc_w)
scalar = projection_channels(pseudos, sy.structure, False, False)
find = {(c.atom, c.wfc, c.l, c.m, c.s_z > 0): c.index for c in spinor}
up = np.array([find[(c.atom, c.wfc, c.l, c.m, True)] for c in scalar])
dn = np.array([find[(c.atom, c.wfc, c.l, c.m, False)] for c in scalar])
atom = np.array([c.atom for c in scalar])
q = np.asarray(sy.spiral_q, float)
tau = np.asarray(sy.structure.positions_crystal(sy.cell))
qtau = 2 * np.pi * tau @ q                                  # (nat,), radians
print("q.tau (deg) per atom:", np.degrees(qtau))
turn = np.exp(1j * qtau[atom])                              # e^{+i q.tau} per scalar column
half = np.exp(0.5j * qtau[atom])[:, None]                   # e^{+i q.tau/2}


def images(table, a):
    """ProjectionSymmetry.apply's work array: (nsym, ncol, nbnd)."""
    ind, coef = np.asarray(table.indices), np.asarray(table.coefficients)
    work = np.zeros((table.nsym,) + a.shape, complex)
    for j in range(ind.shape[-1]):
        work += coef[:, :, j, None] * a[ind[:, :, j]]
    return work


t_scalar = build_projection_symmetry(scalar, sy.cell, sy.structure, group)
t_rotate = build_projection_symmetry(spinor, sy.cell, sy.structure, group)


def four(u, d, w):
    """(n, x, s_z) per scalar column from (nsym, ncol, nbnd) images and band weights."""
    n = np.einsum("b,scb->c", w, np.abs(u) ** 2 + np.abs(d) ** 2) / u.shape[0]
    z = np.einsum("b,scb->c", w, np.abs(u) ** 2 - np.abs(d) ** 2) / u.shape[0]
    x = np.einsum("b,scb->c", w, np.conj(u) * d) / u.shape[0]
    return n, x, z


def reference():
    n = x = z = 0
    for ik in range(c_f.shape[0]):
        a, b, e = four(c_f[ik][up][None], c_f[ik][dn][None], w_f[ik])
        n, x, z = n + a, x + b * turn, z + e
    return n, x, z


def wedge(rule):
    n = x = z = 0
    for ik in range(c_w.shape[0]):
        cu, cd = c_w[ik][up], c_w[ik][dn]
        if rule == "none":                                   # no completion at all
            a, b, e = four(cu[None], cd[None], w_w[ik])
            b = b * turn
        elif rule == "scalar":                               # the plan's rule
            a, b, e = four(images(t_scalar, cu / half), images(t_scalar, cd * half), w_w[ik])
        elif rule == "lab":                                  # guard (i): no turning frame
            a, b, e = four(images(t_scalar, cu), images(t_scalar, cd), w_w[ik])
            b = b * turn
        elif rule == "minus":                                # guard (ii): the other sign
            a, b, e = four(images(t_scalar, cu * half), images(t_scalar, cd / half), w_w[ik])
            b = b * turn ** 2
        elif rule == "rotate":                               # guard (iii): D^l x conj(U)
            full = c_w[ik].copy()
            full[up], full[dn] = cu / half, cd * half
            work = images(t_rotate, full)
            a, b, e = four(work[:, up], work[:, dn], w_w[ik])
        elif rule == "identity":                             # D^l replaced by 1, atoms permuted
            ind = np.asarray(t_scalar.indices)
            coef = np.asarray(t_scalar.coefficients)
            # the image shell's own m: column of the same m on the image atom
            first = ind[:, :, 0]                             # image shell start
            m = np.array([c.m for c in scalar])
            pick = first + m[None, :]
            a, b, e = four((cu / half)[pick], (cd * half)[pick], w_w[ik])
        n, x, z = n + a, x + b, z + e
    return n, x, z


n0, x0, z0 = reference()
np.set_printoptions(precision=6, suppress=False, linewidth=200)
print("whole grid, per scalar column (atom, l, m):", [(c.atom, c.l, c.m) for c in scalar])
print("  n  ", n0)
print("  s_z", z0)
print("  |x|", np.abs(x0), " arg x (deg)", np.degrees(np.angle(x0)))
print("  largest |x|", np.abs(x0).max(), " largest n", n0.max(), " largest |s_z|", np.abs(z0).max())
for rule in ("scalar", "none", "lab", "minus", "rotate", "identity"):
    n, x, z = wedge(rule)
    print(f"{rule:8s}: max |dn| {np.abs(n - n0).max():.3e}   max |ds_z| {np.abs(z - z0).max():.3e}"
          f"   max |dx| {np.abs(x - x0).max():.3e}")
# the up and down weights along z, summed over the whole grid (section 2.2)
upw = np.einsum("kb,kcb->c", w_f, np.abs(c_f[:, up]) ** 2)
dnw = np.einsum("kb,kcb->c", w_f, np.abs(c_f[:, dn]) ** 2)
print("whole grid, sum of up minus sum of down weights per column:", upw - dnw)
print("largest eigenvalue difference is not compared (other k-sets); Fermi weights sum",
      w_w.sum() - w_f.sum())
