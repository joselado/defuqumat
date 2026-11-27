"""Probe 3: why probe2's "bands" moments miss the dense ones on platinum (a diagnosis).

Per k-point: the weights, the band sums of |<phi|S|psi_n>|^2 from `atomic_projections` on the SCF
states against the same from eigh(H, S), multiplet by multiplet (a degenerate pair is mixed freely).
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import scipy.linalg

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)

import jax.numpy as jnp  # noqa: E402

from defuqumat import Calculator  # noqa: E402
from defuqumat.projwfc.projections import atomic_orbitals, atomic_projections  # noqa: E402
from defuqumat.workflows.nscf import fixed_density_hamiltonians  # noqa: E402

ROOT = Path(defuqumat.__file__).parents[1]
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    calc = Calculator.from_file(ROOT / "tests/data/qe/pt-soc-nosym.in",
                                pseudo_dir=ROOT / "tests/data/pseudo", announce=False)
    scf = calc.get_scf()
calculation = calc.calculation
h = fixed_density_hamiltonians(calculation, scf.density, becsum=scf.becsum)[0]
weights = np.asarray(calculation.system.kpoints.weights)
print("weights", weights, "sum", weights.sum())
raw = np.asarray(scf.wavefunctions)
print("wavefunctions shape", raw.shape, "eigenvalues shape", np.asarray(scf.eigenvalues).shape)
states = raw.reshape((1,) + raw.shape[-3:])
proj = np.asarray(atomic_projections(calculation, states, symmetrize=False))[0]
eig = np.asarray(scf.eigenvalues).reshape(proj.shape[0], -1)
orbitals = np.asarray(atomic_orbitals(calculation))
mask = np.asarray(h.mask)
for ik in range(2):
    live = np.concatenate([mask[ik], mask[ik]])
    eye = np.eye(h.ndim, dtype=complex)
    s = np.asarray(h.apply_s(jnp.asarray(eye), ik)).T[np.ix_(live, live)]
    hd = np.asarray(h.matrix(ik))[np.ix_(live, live)]
    values, vectors = scipy.linalg.eigh(hd, s)
    p = np.abs(orbitals[ik][live].T.conj() @ s @ vectors) ** 2
    nb = eig.shape[1]
    print(f"k{ik}: band sums over orbitals, dense {np.round(p[:, :nb].sum(0), 4)}")
    print(f"k{ik}: band sums over orbitals, scf   {np.round(proj[ik].sum(0), 4)}")
    print(f"k{ik}: orbital sums over all dense states {np.round(p.sum(1), 6)}")
    print(f"k{ik}: orbital sums over the {nb} scf bands {np.round(proj[ik].sum(1), 4)}; dense first {nb}: "
          f"{np.round(p[:, :nb].sum(1), 4)}")
    psi = np.asarray(states[0, ik])
    print(f"k{ik}: state block shape {psi.shape}; <psi|S|psi> of band 0 via the dense S: ",
          end="")
    v = psi[0] if psi.shape[0] == eig.shape[1] else psi[:, 0]
    print(np.vdot(v[live], s @ v[live]).real)

# --- part 2: is atomic_orbitals S-orthonormal in the run's own S?
print("\npart 2: O = phi^H S phi with S = h.apply_s, full vector, no live restriction")
for kind in ("ortho-atomic", "atomic"):
    orb = np.asarray(atomic_orbitals(calculation, kind))
    for ik in range(2):
        phi = orb[ik].T  # (natw, ndim)
        sphi = np.asarray(h.apply_s(jnp.asarray(phi), ik))
        o = phi.conj() @ sphi.T
        print(f"  {kind:13s} k{ik}: diag {np.round(np.diag(o).real, 4)}  max offdiag "
              f"{np.abs(o - np.diag(np.diag(o))).max():.3e}")
        sc = np.asarray(calculation._spinor_overlap(jnp.asarray(phi), ik))
        print(f"  {kind:13s} k{ik}: |calculation._spinor_overlap - h.apply_s| {np.abs(sc - sphi).max():.3e};"
              f" |h.qq - calculation.qq_so| {np.abs(np.asarray(h.qq) - np.asarray(calculation.qq_so)).max():.3e}")
kc = np.asarray(calculation.basis_kpoints.coords) if hasattr(calculation.basis_kpoints, "coords") else None
print("  basis_kpoints vs system kpoints:", None if kc is None else
      np.abs(kc - np.asarray(calculation.system.kpoints.coords)).max())
