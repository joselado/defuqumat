"""Our A, M against pw2wannier90.x's, by the band-gauge invariants of P162's V1.

usage: compare.py <case dir> <seed> <ours.npz> [amn file of the reference, default <seed>.amn]

G(k) = A(k)^H A(k) and T(k, b) = A(k)^H M(k, b) A(k + b) are invariant under any unitary
rotation of the band set at each k, provided the set does not cut a degenerate multiplet;
so are the singular values of A(k) and of M(k, b). They are compared element by element
(complex). The control swaps the up and down columns of our A (what a wrong ipol does).
"""
import sys
from pathlib import Path

import numpy as np

from defuqumat.wannier import files

case = Path(sys.argv[1])
seed = sys.argv[2]
ours = np.load(sys.argv[3])
amn_name = sys.argv[4] if len(sys.argv) > 4 else f"{seed}.amn"
skip_mmn = len(sys.argv) > 5 and sys.argv[5] == "nommn"

a_o, m_o, e_o = ours["amn"], ours["mmn"], ours["eig_ev"]
nnlist, nncell = ours["nnlist"], ours["nncell"]
nb, nw, nk = a_o.shape
nntot = nnlist.shape[1]
a_r = files.read_amn(case / amn_name, nb, nk, nw)
e_r = files.read_eig(case / f"{seed}.eig", nb, nk)  # (nb, nk) eV
m_r = None if skip_mmn else files.read_mmn(case / f"{seed}.mmn", nb, nk, nnlist, nncell)

print(f"{case.name}: num_bands {nb}, num_wann {nw}, nk {nk}, nntot {nntot}")
print(f"  eigenvalues, max |ours - ref|            {np.max(np.abs(e_o.T - e_r)):.3e} eV")


def gram(a):
    return np.einsum("mik,mjk->kij", a.conj(), a)


def link(a, m):
    out = np.empty((nk, nntot, nw, nw), dtype=complex)
    for k in range(nk):
        for b in range(nntot):
            kb = nnlist[k, b] - 1
            out[k, b] = a[:, :, k].conj().T @ m[:, :, b, k] @ a[:, :, kb]
    return out


def svals_a(a):
    return np.linalg.svd(np.moveaxis(a, -1, 0), compute_uv=False)


def report(label, a, m):
    g_o, g_r = gram(a), gram(a_r)
    s_o, s_r = svals_a(a), svals_a(a_r)
    line = (f"  {label:28s} G: max|d| {np.max(np.abs(g_o - g_r)):.3e} (max|G| "
            f"{np.max(np.abs(g_r)):.3f}); sv(A): {np.max(np.abs(s_o - s_r)):.3e}")
    if m_r is not None:
        t_o, t_r = link(a, m), link(a_r, m_r)
        line += (f"; T: max|d| {np.max(np.abs(t_o - t_r)):.3e} (max|T| "
                 f"{np.max(np.abs(t_r)):.3f})")
    print(line)


report("ours", a_o, m_o)
if m_r is not None:
    sv_o = np.linalg.svd(np.moveaxis(m_o, (2, 3), (0, 1)), compute_uv=False)
    sv_r = np.linalg.svd(np.moveaxis(m_r, (2, 3), (0, 1)), compute_uv=False)
    print(f"  singular values of M, max |d|           {np.max(np.abs(sv_o - sv_r)):.3e}")
    print(f"  |M| traces sum_n sv, max |d|            "
          f"{np.max(np.abs(sv_o.sum(-1) - sv_r.sum(-1))):.3e}")
swap = np.arange(nw).reshape(-1, 2)[:, ::-1].reshape(-1)
report("control: up <-> down in A", a_o[:, swap, :], m_o)
