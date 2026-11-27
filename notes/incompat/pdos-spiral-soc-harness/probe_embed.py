"""Probe, no SCF: the spliced projection of a spiral state against the plain
noncollinear projection of the same state embedded in the N-cell supercell.

Usage: probe_embed.py <worktree> <spiral.in> <supercell.in> [old=new] [kind]

The spiral side builds the atomic orbitals on the doubled list (k + q/2, then
k - q/2) and lays the up half of row ik beside the down half of row nk + ik,
which is what Calculation._build_hubbard_projectors does for wfcU. The
supercell side embeds each random spiral state in the supercell's sphere by
its k + G vector and projects it with the plain noncollinear orbitals. The
two share no code beyond build_atomic_projectors itself.
"""
import sys
from pathlib import Path

import numpy as np

import defuqumat

print("defuqumat from", defuqumat.__file__)
from defuqumat.io.pwin import parse_pw_input
from defuqumat.projwfc.projections import atomic_orbitals, calculation_channels
from defuqumat.pseudo import read_upf
from defuqumat.scf.driver import Calculation
from defuqumat.system.builder import build_system

root = Path(sys.argv[1])
PSEUDO = root / "tests" / "data" / "pseudo"
swap = sys.argv[4].split("=") if len(sys.argv) > 4 and "=" in sys.argv[4] else None
kind = sys.argv[5] if len(sys.argv) > 5 else "ortho-atomic"


def calc(name):
    text = (root / "tests" / "data" / "qe" / name).read_text()
    if swap:
        text = text.replace(swap[0], swap[1])
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    return Calculation(system, pseudos)


sp = calc(sys.argv[2])
sc = calc(sys.argv[3])
assert sp.spiral and not sc.spiral
nk = sp.system.kpoints.nk
npwx = sp.basis.planewaves.npwx
q = np.asarray(sp.system.spiral_q, float)
nat = sp.system.structure.nat
N = int(round(sc.system.structure.nat / nat))
print("nk", nk, "npwx", npwx, "N", N, "q", q, "ultrasoft", sp.is_ultrasoft, "kind", kind)

# --- the spiral side: orbitals on the doubled list, spliced
phi2 = np.asarray(atomic_orbitals(sp, kind))  # (2 nk, 2 npwx, ncol)
phi = np.concatenate([phi2[:nk, :npwx], phi2[nk:, npwx:]], axis=1)
ch_sp = calculation_channels(sp)
up_cols = [c.index for c in ch_sp if c.s_z > 0]
dn_cols = [c.index for c in ch_sp if c.s_z < 0]
print("the halves the splice drops:", np.abs(phi2[:, npwx:, up_cols]).max(),
      np.abs(phi2[:, :npwx, dn_cols]).max())

mask = np.asarray(sp.basis.planewaves.mask)  # (2 nk, npwx)
rng = np.random.default_rng(0)
nb = 5
psi = rng.standard_normal((nk, nb, 2 * npwx)) + 1j * rng.standard_normal((nk, nb, 2 * npwx))
psi = psi * np.concatenate([mask[:nk], mask[nk:]], axis=1)[:, None, :]
psi /= np.linalg.norm(psi, axis=-1, keepdims=True)
c_sp = np.einsum("kgi,kbg->kib", phi.conj(), psi)  # (nk, ncol, nb)

# --- the supercell side: embed by k + G, project by the plain noncollinear path
kpg_sp = np.asarray(sp.basis.planewaves.kplusg(sp.basis.smooth, sp.basis_kpoints, sp.system.cell))
kpg_sc = np.asarray(sc.basis.planewaves.kplusg(sc.basis.smooth, sc.basis_kpoints, sc.system.cell))
mask_sc = np.asarray(sc.basis.planewaves.mask)
assert kpg_sc.shape[0] == 1, "one supercell k-point expected"
npwx_sc = sc.basis.planewaves.npwx


def key(v):
    return tuple(np.round(v * 1.0e6).astype(np.int64))


where = {key(v): i for i, v in enumerate(kpg_sc[0]) if mask_sc[0, i]}
psi_sc = np.zeros((nk * nb, 2 * npwx_sc), complex)
for ik in range(nk):
    for half, row in ((0, ik), (1, nk + ik)):
        for ig in np.flatnonzero(mask[row]):
            target = where[key(kpg_sp[row, ig])]
            psi_sc[ik * nb:(ik + 1) * nb, half * npwx_sc + target] = psi[ik, :, half * npwx + ig]
print("embedded norms off one by:", np.abs(np.linalg.norm(psi_sc, axis=-1) - 1).max())
phi_sc = np.asarray(atomic_orbitals(sc, kind))[0]  # (2 npwx_sc, ncol_sc)
c_sc = np.einsum("gi,bg->ib", phi_sc.conj(), psi_sc)  # (ncol_sc, nk nb)
ch_sc = calculation_channels(sc)

worst_diag = worst_cross = worst_minus = worst_lab = 0.0
for a_sc in range(sc.system.structure.nat):
    R, a = divmod(a_sc, nat)
    ups = [c for c in ch_sp if c.atom == a and c.s_z > 0]
    dns = [c for c in ch_sp if c.atom == a and c.s_z < 0]
    for cu, cd in zip(ups, dns):
        same = lambda c: c.atom == a_sc and (c.wfc, c.l, c.m) == (cu.wfc, cu.l, cu.m)
        su = next(c for c in ch_sc if same(c) and c.s_z > 0)
        sd = next(c for c in ch_sc if same(c) and c.s_z < 0)
        for ik in range(nk):
            sl = slice(ik * nb, (ik + 1) * nb)
            up_sc, dn_sc = c_sc[su.index, sl], c_sc[sd.index, sl]
            up, dn = c_sp[ik, cu.index], c_sp[ik, cd.index]
            worst_diag = max(worst_diag,
                             np.abs(N * np.abs(up_sc) ** 2 - np.abs(up) ** 2).max(),
                             np.abs(N * np.abs(dn_sc) ** 2 - np.abs(dn) ** 2).max())
            cross_sc = N * np.conj(up_sc) * dn_sc
            cross = np.conj(up) * dn
            phase = np.exp(-2j * np.pi * q[2] * R)
            worst_cross = max(worst_cross, np.abs(cross_sc - cross * phase).max())
            worst_minus = max(worst_minus, np.abs(cross_sc - cross * np.conj(phase)).max())
            worst_lab = max(worst_lab, np.abs(cross_sc - cross).max())
print(f"largest |c|^2: {np.abs(c_sp).max() ** 2:.3e}")
print(f"diagonal blocks, N |c_sc|^2 - |c_spiral|^2: {worst_diag:.3e}")
print(f"cross block conj(c_up) c_dn, supercell cell R against spiral * exp(-i q.R): {worst_cross:.3e}")
print(f"  the other sense, exp(+i q.R) (guard): {worst_minus:.3e}")
print(f"  unturned (guard): {worst_lab:.3e}")
print("sum over columns of |c|^2, spiral:", np.sum(np.abs(c_sp) ** 2, axis=1).mean(),
      " supercell:", np.sum(np.abs(c_sc) ** 2, axis=0).mean())
