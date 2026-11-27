"""Probe 2: platinum of tests/regression/test_spinor_pdos.py, the prototype KPM PDOS against the SCF's projections.

**This probe uses the shipped start rule, S^(1/2) chi, which is wrong** (`atomic_orbitals` returns
chi = S phi_L; the plan's section 2.5). Its 0.70 miss in probe2.log is the measured control;
probe4.py part C is the corrected comparison.

`tests/data/qe/pt-soc-nosym.in` as committed (30/250 Ry, 2x2x2 whole grid, nosym, lspinorb, US),
its SCF, and three sets of projected moments on the same 12 |l j m_j> Loewdin orbitals:

  kpm    the prototype S^(-1/2) H S^(-1/2) recursion on S^(1/2) phi (probe1's operator),
  dense  sum over every state of eigh(H, S): sum_n |<phi|S|x_n>|^2 T_n(e_n'),
  bands  the SCF's nbnd states and `atomic_projections` (what get_pdos projects, held to
         projwfc.x by test_spinor_pdos.py): sum_{n <= nbnd} |<phi|S|psi_n>|^2 T_n(e_n').

kpm - dense is the identity at the converged cutoff; kpm - bands, read through the Jackson
kernel below the lowest empty band, is what a test "get_kpm_pdos against get_pdos" would read.
Run through tools/local/py1.sh with PYTHONPATH=<worktree>.
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import scipy.linalg

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)

import jax.numpy as jnp  # noqa: E402

from defuqumat import Calculator  # noqa: E402
from defuqumat.kpm.kernels import get_kernel  # noqa: E402
from defuqumat.kpm.moments import recursion  # noqa: E402
from defuqumat.kpm.profile import chebyshev_profile  # noqa: E402
from defuqumat.projwfc.projections import atomic_orbitals, atomic_projections  # noqa: E402
from defuqumat.workflows.nscf import fixed_density_hamiltonians  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from probe1 import apply_spinor_power, cheb, spinor_factors  # noqa: E402

ROOT = Path(defuqumat.__file__).parents[1]
N_LIST = (1000, 2000)

t0 = time.time()
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    calc = Calculator.from_file(ROOT / "tests/data/qe/pt-soc-nosym.in",
                                pseudo_dir=ROOT / "tests/data/pseudo", announce=False)
    scf = calc.get_scf()
calculation = calc.calculation
print(f"SCF {time.time() - t0:.1f} s, E_F {float(scf.fermi_energy):.6f} Ry", flush=True)
h = fixed_density_hamiltonians(calculation, scf.density, becsum=scf.becsum)[0]
mask = np.asarray(h.mask)
weights = np.asarray(calculation.system.kpoints.weights)
qq4 = np.asarray(h.qq)
states = np.asarray(scf.wavefunctions)
states = states.reshape((1,) + states.shape[-3:])
projections = np.asarray(atomic_projections(calculation, states, symmetrize=False))[0]  # (nk, natw, nbnd), |<phi|S|psi>|^2
eigenvalues = np.asarray(scf.eigenvalues).reshape(projections.shape[0], -1)
occupations = np.asarray(scf.occupations).reshape(eigenvalues.shape)
orbitals = np.asarray(atomic_orbitals(calculation))  # (nk, 2 npwx, natw)
natw = orbitals.shape[-1]
print(f"npwx {h.npwx}, nkb {h.projectors.at_k(0).shape[1]}, natw {natw}, nbnd {eigenvalues.shape[1]}",
      flush=True)

dense = []
for ik in range(mask.shape[0]):
    live = np.concatenate([mask[ik], mask[ik]])
    eye = np.eye(h.ndim, dtype=complex)
    s_app = np.asarray(h.apply_s(jnp.asarray(eye), ik)).T[np.ix_(live, live)]
    hd = np.asarray(h.matrix(ik))[np.ix_(live, live)]
    values, vectors = scipy.linalg.eigh(hd, s_app)
    p = orbitals[ik][live].T.conj() @ s_app @ vectors  # (natw, n)
    dense.append((values, np.abs(p) ** 2))
    # the SCF states against the dense ones: the lowest nbnd eigenvalues
    if ik == 0:
        print(f"  k0: SCF eigenvalues against eigh(H, S), max diff over nbnd "
              f"{np.abs(values[:eigenvalues.shape[1]] - eigenvalues[0]).max():.3e} Ry", flush=True)
lo = min(d[0].min() for d in dense)
hi = max(d[0].max() for d in dense)
centre, half = 0.5 * (hi + lo), 0.5 * (hi - lo) * 1.02
print(f"dense spectrum [{lo:.4f}, {hi:.4f}] Ry; dense {time.time() - t0:.1f} s", flush=True)

nmax = max(N_LIST)
kpm = np.zeros((natw, nmax))
for ik, w in enumerate(weights):
    live = np.concatenate([mask[ik], mask[ik]])
    table = np.where(mask[ik][:, None], np.asarray(h.projectors.at_k(ik)), 0.0)
    u, sh, _ = spinor_factors(table, qq4, -0.5)
    _, sp, _ = spinor_factors(table, qq4, 0.5)

    def apply(vv, ik=ik, u=u, sh=sh, live=live):
        x = apply_spinor_power(u, sh, vv, mask[ik], xp=jnp)
        x = h.apply(x, ik)
        x = apply_spinor_power(u, sh, x, mask[ik], xp=jnp)
        return jnp.where(live, (x - centre * vv) / half, 0.0)

    raised = apply_spinor_power(u, sp, orbitals[ik].T, mask[ik])
    kpm += w * np.asarray(recursion(apply, jnp.asarray(raised), nmax // 2 - 1))
print(f"kpm recursion {time.time() - t0:.1f} s", flush=True)

ref_dense = sum(w * d[1] @ cheb(d[0], centre, half, nmax).T for d, w in zip(dense, weights))
ref_bands = sum(w * projections[ik] @ cheb(eigenvalues[ik], centre, half, nmax).T
                for ik, w in enumerate(weights))
scale = np.abs(ref_dense).max()
print(f"moments, N = {nmax}: max|kpm - dense| / max {np.abs(kpm - ref_dense).max() / scale:.3e}",
      flush=True)

per_band = np.abs(occupations).max(axis=0)
n_occ = int(np.count_nonzero(per_band > 1e-3 * per_band.max()))
edge_empty = eigenvalues[:, n_occ:].min()
fermi = float(scf.fermi_energy)
jackson = get_kernel("jackson")
energies = np.arange(lo - 0.1, edge_empty, 0.002)
for n in N_LIST:
    width = float(half * jackson.width_at(n, (fermi - centre) / half))
    window = energies <= edge_empty - 5 * width
    factors = jackson.factors(n)
    curves = {}
    for label, m in (("kpm", kpm), ("dense", ref_dense), ("bands", ref_bands)):
        dos, count = chebyshev_profile(m[:, :n], factors, centre, half, energies)
        curves[label] = (np.asarray(dos), np.asarray(count))
    total = {k: v[0].sum(axis=0) for k, v in curves.items()}
    peak = total["dense"][window].max()
    gap_bd = np.abs(total["kpm"] - total["bands"])[window].max() / peak
    gap_kd = np.abs(total["kpm"] - total["dense"])[window].max() / peak
    per_orb = np.abs(curves["kpm"][0] - curves["bands"][0])[:, window].max() / np.abs(
        curves["dense"][0][:, window]).max()
    ie = np.searchsorted(energies, fermi)
    charge_k = curves["kpm"][1][:, ie].sum()
    charge_b = curves["bands"][1][:, ie].sum()
    print(f"N = {n}: Jackson HWHM at E_F {width:.4f} Ry; window {window.sum()} points up to "
          f"{edge_empty - 5 * width:.4f} Ry (lowest empty band {edge_empty:.4f}, n_occ {n_occ})",
          flush=True)
    print(f"   total curve: |kpm - bands| {gap_bd:.3e}, |kpm - dense| {gap_kd:.3e} of the peak; "
          f"worst orbital |kpm - bands| {per_orb:.3e}", flush=True)
    print(f"   count of the 12 orbitals below E_F: kpm {charge_k:.6f}, bands {charge_b:.6f}",
          flush=True)
print(f"({time.time() - t0:.1f} s)", flush=True)
