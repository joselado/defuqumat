"""Probe 4: `atomic_orbitals` returns S|phi_L>, not |phi_L>, and what that does to the KPM PDOS.

`hubbard/projectors.py:build_atomic_projectors` returns `chi = S phi O^(-1/2)` (QE's wfcU
convention, so that `<chi|psi> = <phi_L|S|psi>`), and `atomic_projections` contracts `<chi|psi>`
with no S. `kpm/traces.py:run_kpm_pdos` raises the same `chi` with `S^(1/2)`, so its start vector
is `S^(3/2) phi_L` where `<phi_L|S|x> = <S^(1/2) phi_L|S^(1/2) x>` asks for `S^(1/2) phi_L =
S^(-1/2) chi`.

A. The shipped collinear route (P171's cell: Si2 US, 12 Ry, 2x2x2): `get_kpm_pdos` moments against
   the correct `sum_n |<phi_L|S|x_n>|^2 T_n = sum_n |<chi|x_n>|^2 T_n` and against the reference
   P171's test uses, `sum_n |<chi|S|x_n>|^2 T_n`.
B. The same wrapper started from `S^(-1/2) chi` (`half_inverse`), against the correct reference.
C. Platinum (`pt-soc-nosym.in`, the spinor prototype of probe1): started from `S^(-1/2) chi`,
   against the SCF's projections through one Jackson kernel (probe2's comparison).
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
PSEUDO = ROOT / "tests" / "data" / "pseudo"
t0 = time.time()


def part_a_b():
    from defuqumat.kpm.overlap import symmetrized
    from defuqumat.kpm.traces import _given_moments, whole_grid_calculation

    for dataset in ("Si.pz-n-rrkjus_psl.0.1.UPF", "Si.pz-n-kjpaw_psl.0.1.UPF"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            calc = Calculator.from_keywords(
                pseudo_dir=PSEUDO, announce=False, conv_thr=1e-10, lattice="fcc", a=5.398,
                pseudos={"Si": dataset},
                atoms=[("Si", (0.0, 0.0, 0.0)), ("Si", (0.25, 0.25, 0.25))],
                ecut=163.3, ecutrho=4 * 163.3, kmesh=(2, 2, 2))
            result = calc.get_scf()
        n = 30
        pdos = calc.get_kpm_pdos(n_moments=n)
        calculation = whole_grid_calculation(calc.calculation)
        h = fixed_density_hamiltonians(calculation, result.density, becsum=result.becsum)[0]
        chi = np.asarray(atomic_orbitals(calculation))  # (nk, npwx, r): S phi_L
        weights = np.asarray(calculation.system.kpoints.weights)
        mask = np.asarray(h.mask)
        correct = shipped_ref = 0.0
        for ik in range(mask.shape[0]):
            live = mask[ik]
            hd = np.asarray(h.matrix(ik))[np.ix_(live, live)]
            s = np.asarray(h.overlap_matrix(ik))[np.ix_(live, live)]
            values, vectors = scipy.linalg.eigh(hd, s)
            c = chi[ik][live]
            t = cheb(values, pdos.centre, pdos.half_width, n).T  # (nvals, N)
            correct = correct + weights[ik] * np.abs(c.conj().T @ vectors) ** 2 @ t
            shipped_ref = shipped_ref + weights[ik] * np.abs(c.conj().T @ s @ vectors) ** 2 @ t
        scale = np.abs(correct).max()
        shipped = pdos.moments[0]
        print(f"\nA [{dataset}] sum of weights {weights.sum():.3f}; mu_0 per orbital: correct "
              f"{np.round(correct[:, 0], 6)}, shipped {np.round(shipped[:, 0], 6)}", flush=True)
        print(f"A shipped get_kpm_pdos against the correct reference: "
              f"{np.abs(shipped - correct).max() / scale:.3e}; against P171's test reference "
              f"(<chi|S|x>): {np.abs(shipped - shipped_ref).max() / scale:.3e}", flush=True)
        wrapped = symmetrized((h,))
        starts = jnp.stack([wrapped[0].half_inverse(jnp.asarray(chi[ik].T), ik)
                            for ik in range(mask.shape[0])])
        fixed = _given_moments(wrapped, starts, pdos.centre, pdos.half_width, n, weights, None)[0]
        print(f"B started from S^(-1/2) chi: against the correct reference "
              f"{np.abs(fixed - correct).max() / scale:.3e}", flush=True)
    print(f"({time.time() - t0:.1f} s)", flush=True)


def part_c(n_moments=1000):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calc = Calculator.from_file(ROOT / "tests/data/qe/pt-soc-nosym.in", pseudo_dir=PSEUDO,
                                    announce=False)
        scf = calc.get_scf()
    calculation = calc.calculation
    h = fixed_density_hamiltonians(calculation, scf.density, becsum=scf.becsum)[0]
    mask = np.asarray(h.mask)
    weights = np.asarray(calculation.system.kpoints.weights)
    qq4 = np.asarray(h.qq)
    states = np.asarray(scf.wavefunctions)
    states = states.reshape((1,) + states.shape[-3:])
    projections = np.asarray(atomic_projections(calculation, states, symmetrize=False))[0]
    eigenvalues = np.asarray(scf.eigenvalues).reshape(projections.shape[0], -1)
    occupations = np.asarray(scf.occupations).reshape(eigenvalues.shape)
    chi = np.asarray(atomic_orbitals(calculation))
    natw = chi.shape[-1]
    dense = []
    for ik in range(mask.shape[0]):
        live = np.concatenate([mask[ik], mask[ik]])
        eye = np.eye(h.ndim, dtype=complex)
        s = np.asarray(h.apply_s(jnp.asarray(eye), ik)).T[np.ix_(live, live)]
        hd = np.asarray(h.matrix(ik))[np.ix_(live, live)]
        values, vectors = scipy.linalg.eigh(hd, s)
        dense.append((values, np.abs(chi[ik][live].T.conj() @ vectors) ** 2))
    lo = min(d[0].min() for d in dense)
    hi = max(d[0].max() for d in dense)
    centre, half = 0.5 * (hi + lo), 0.5 * (hi - lo) * 1.02
    kpm = np.zeros((natw, n_moments))
    for ik, w in enumerate(weights):
        live = np.concatenate([mask[ik], mask[ik]])
        table = np.where(mask[ik][:, None], np.asarray(h.projectors.at_k(ik)), 0.0)
        u, sh, _ = spinor_factors(table, qq4, -0.5)

        def apply(vv, ik=ik, u=u, sh=sh, live=live):
            x = apply_spinor_power(u, sh, vv, mask[ik], xp=jnp)
            x = h.apply(x, ik)
            x = apply_spinor_power(u, sh, x, mask[ik], xp=jnp)
            return jnp.where(live, (x - centre * vv) / half, 0.0)

        start = apply_spinor_power(u, sh, chi[ik].T, mask[ik])  # S^(-1/2) chi = S^(1/2) phi_L
        kpm += w * np.asarray(recursion(apply, jnp.asarray(start), n_moments // 2 - 1))
    dense_m = sum(w * d[1] @ cheb(d[0], centre, half, n_moments).T for d, w in zip(dense, weights))
    bands_m = sum(w * projections[ik] @ cheb(eigenvalues[ik], centre, half, n_moments).T
                  for ik, w in enumerate(weights))
    print(f"\nC platinum: mu_0 per orbital, kpm {np.round(kpm[:, 0], 6)}", flush=True)
    print(f"C moments: |kpm - dense| / max {np.abs(kpm - dense_m).max() / np.abs(dense_m).max():.3e}",
          flush=True)
    per_band = np.abs(occupations).max(axis=0)
    n_occ = int(np.count_nonzero(per_band > 1e-3 * per_band.max()))
    edge = eigenvalues[:, n_occ:].min()
    fermi = float(scf.fermi_energy)
    jackson = get_kernel("jackson")
    energies = np.arange(lo - 0.1, edge, 0.002)
    for n in (n_moments // 2, n_moments):
        width = float(half * jackson.width_at(n, (fermi - centre) / half))
        window = energies <= edge - 5 * width
        factors = jackson.factors(n)
        dk, ck = (np.asarray(a) for a in chebyshev_profile(kpm[:, :n], factors, centre, half, energies))
        db, cb = (np.asarray(a) for a in chebyshev_profile(bands_m[:, :n], factors, centre, half,
                                                          energies))
        peak = dk.sum(0)[window].max()
        ie = np.searchsorted(energies, fermi)
        print(f"C N = {n}: HWHM at E_F {width:.4f} Ry, window up to {edge - 5 * width:.4f} Ry "
              f"(lowest empty band {edge:.4f}); total curve |kpm - bands| "
              f"{np.abs(dk.sum(0) - db.sum(0))[window].max() / peak:.3e} of the peak; worst orbital "
              f"{np.abs(dk - db)[:, window].max() / np.abs(dk[:, window]).max():.3e} of its peak; "
              f"count below E_F kpm {ck[:, ie].sum():.6f}, bands {cb[:, ie].sum():.6f}", flush=True)
    print(f"({time.time() - t0:.1f} s)", flush=True)


if __name__ == "__main__":
    parts = sys.argv[1:] or ["ab", "c"]
    if "ab" in parts:
        part_a_b()
    if "c" in parts:
        part_c()
