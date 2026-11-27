"""P204 on the branch: get_kpm_pdos itself (not a hand-built start) against the dense projections,
the sum rule, the Gram matrix of atomic_orbitals, and the mid-gap charges, with two mutants of the
start: the old S^(1/2) chi and S^0 chi (chi itself). Si2, P171's cell (cost-chosen: 12/48 Ry, 2x2x2).

Run: PYTHONPATH=<worktree> py1.sh b_branch.py [dataset ...]
"""
import sys
import time
import warnings
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import scipy.linalg

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
import defuqumat.kpm.overlap as overlap
from defuqumat import Calculator
from defuqumat.kpm.traces import whole_grid_calculation
from defuqumat.projwfc.projections import atomic_orbitals, atomic_projections
from defuqumat.workflows.nscf import fixed_density_hamiltonians

np.set_printoptions(linewidth=200, precision=6, suppress=True)
ROOT = Path(defuqumat.__file__).parents[1]
PSEUDO = ROOT / "tests" / "data" / "pseudo"
names = sys.argv[1:] or ["Si.pz-n-rrkjus_psl.0.1.UPF", "Si.pz-n-kjpaw_psl.0.1.UPF", "Si.pz-vbc.UPF"]
CORRECT = overlap.half_inverse_vectors


def raised(wrapped, vectors, k_batch=None):  # mutant 1: the shipped S^(1/2) chi
    if not isinstance(wrapped, overlap.SymmetrizedHamiltonian):
        return vectors
    eye = jnp.eye(wrapped.shifted.shape[-1], dtype=wrapped.dtype)
    up = jnp.linalg.inv(eye[None] + wrapped.shifted) - eye[None]
    return overlap._half_inverse_block(wrapped.basis, up, jnp.asarray(vectors).astype(wrapped.dtype),
                                       wrapped.mask)


def plain(wrapped, vectors, k_batch=None):  # mutant 2: S^0 chi
    return vectors


STARTS = {"correct S^(-1/2) chi": CORRECT, "mutant S^(1/2) chi": raised, "mutant S^0 chi": plain}


def kpm(calc, start, **options):
    overlap.half_inverse_vectors = start
    try:
        t = time.time()
        out = calc.get_kpm_pdos(**options)
        return out, time.time() - t
    finally:
        overlap.half_inverse_vectors = CORRECT


t0 = time.time()
N = 30
for dataset in names:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calc = Calculator.from_keywords(
            pseudo_dir=PSEUDO, announce=False, conv_thr=1e-10, lattice="fcc", a=5.398,
            pseudos={"Si": dataset},
            atoms=[("Si", (0.0, 0.0, 0.0)), ("Si", (0.25, 0.25, 0.25))],
            ecut=163.3, ecutrho=4 * 163.3, kmesh=(2, 2, 2))
        result = calc.get_scf()
    calculation = whole_grid_calculation(calc.calculation)
    h = fixed_density_hamiltonians(calculation, result.density, becsum=result.becsum)[0]
    mask = np.asarray(h.mask)
    nk, npwx = mask.shape
    weights = np.asarray(calculation.system.kpoints.weights)
    print(f"\n######## {dataset}: has_overlap {h.has_overlap}, nk {nk}, npwx {npwx}, live "
          f"{mask.sum(axis=1)}, sum w {weights.sum():.3f} ({time.time() - t0:.1f} s)", flush=True)
    dense = []
    for ik in range(nk):
        live = mask[ik]
        s = (np.asarray(h.overlap_matrix(ik))[np.ix_(live, live)] if h.has_overlap
             else np.eye(int(live.sum())))
        values, x = scipy.linalg.eigh(np.asarray(h.matrix(ik))[np.ix_(live, live)], s)
        dense.append((live, s, values, x))
    top = max(d[2][3] for d in dense)
    bottom = min(d[2][4] for d in dense)
    mid = 0.5 * (top + bottom)
    print(f"   dense gap {bottom - top:.4f} Ry, mid-gap {mid:.5f}", flush=True)
    # every state, padded to npwx bands with zero rows (a zero row has zero weight)
    pad = np.zeros((1, nk, npwx, npwx), complex)
    for ik, (live, s, values, x) in enumerate(dense):
        pad[0, ik, :x.shape[1]][:, live] = x.T
    for kind in ("ortho-atomic", "norm-atomic", "atomic"):
        chi = np.asarray(atomic_orbitals(calculation, kind))  # (nk, npwx, r)
        gram = gram_diag = 0.0
        for ik, (live, s, values, x) in enumerate(dense):
            c = chi[ik][live]
            g = c.conj().T @ np.linalg.solve(s, c)
            gram = max(gram, np.abs(g - np.eye(g.shape[0])).max())
            gram_diag = max(gram_diag, np.abs(np.diag(g) - 1).max())
        w_all = np.asarray(atomic_projections(calculation, jnp.asarray(pad), kind,
                                              symmetrize=False))[0]  # (nk, r, npwx)
        zero_rows = max(np.abs(w_all[ik][:, dense[ik][3].shape[1]:]).max(initial=0.0)
                        for ik in range(nk))
        print(f"\n== {kind!r}: Gram chi^H S^-1 chi - 1: whole {gram:.2e}, diagonal {gram_diag:.2e};"
              f" weight of a padded zero row {zero_rows:.1e}", flush=True)
        for name, start in STARTS.items():
            pdos, seconds = kpm(calc, start, n_moments=N, projectors=kind)
            ref = 0.0
            for ik, (live, s, values, x) in enumerate(dense):
                xs = (values - pdos.centre) / pdos.half_width
                cheb = np.cos(np.arccos(xs)[:, None] * np.arange(N)[None, :])
                ref = ref + weights[ik] * w_all[ik][:, :len(values)] @ cheb
            scale = np.abs(ref).max()
            mu0 = pdos.moments[0][:, 0]
            print(f"   {name:22s} mu_0 {mu0}  |mu_0 - sum w| {np.abs(mu0 - weights.sum()).max():.2e};"
                  f" moments vs atomic_projections(dense, every state) {np.abs(pdos.moments[0] - ref).max() / scale:.3e}"
                  f" ({seconds:.1f} s)", flush=True)
    # mid-gap charges against the Loewdin charges of the SCF states (the form of test_kpm_traces)
    projections = np.asarray(atomic_projections(calc.calculation, result.wavefunctions))[0]
    loewdin = np.einsum("kb,kab->a", np.asarray(result.occupations), projections)
    print(f"\n   Loewdin charges of the SCF states (wedge, symmetrised): {loewdin} total {loewdin.sum():.5f}")
    try:
        pd = calc.get_pdos()
        by_l = np.zeros_like(pd.charges.charges if hasattr(pd.charges, 'charges') else pd.charges)
        for c in pd.channels:
            by_l[c.atom, c.l] += loewdin[c.index]
        print(f"   get_pdos charges (atom, l): {np.asarray(pd.charges.charges).ravel()};"
              f" the SCF-state form summed the same way: {by_l.ravel()};"
              f" largest difference {np.abs(np.asarray(pd.charges.charges) - by_l).max():.2e}", flush=True)
    except Exception as error:  # noqa: BLE001
        print(f"   get_pdos comparison skipped: {type(error).__name__}: {error}", flush=True)
    for broadening in (0.02, 0.01, 0.005, 0.0025):
        line = f"   broadening {broadening}:"
        for name, start in STARTS.items():
            if not h.has_overlap and name != "correct S^(-1/2) chi":
                continue
            fine, seconds = kpm(calc, start, broadening=broadening, reference_energy=mid,
                                projectors="ortho-atomic")
            q = fine.charges_at(mid)[0]
            line += (f" [{name}: N {fine.n_moments}, total {q.sum():.5f}, max miss"
                     f" {np.abs(q - loewdin).max():.2e}, {seconds:.1f} s]")
        print(line, flush=True)
    print(f"({time.time() - t0:.1f} s)", flush=True)
