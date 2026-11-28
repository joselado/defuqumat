"""Probe 1 of the KPM-spinor-augmented plan: structure, qq_so, the prototype S^(-1/2), controls.

Run through tools/local/py1.sh with PYTHONPATH=<worktree>. No SCF: every Hamiltonian
is at the starting density (and the starting becsum for PAW), since the identity
"moments of S^(-1/2) H S^(-1/2) = sum_i T_n(e_i') of eigh(H, S)" holds for any
Hermitian H and any positive S. The prototype S^(-1/2) lives here, not in the package.

Cells, chosen for cost (cutoffs far below the converged ones, nosym, 2x2x2 whole grid):
  pt-soc     Pt.rel-pz-n-rrkjus.UPF, lspinorb, nonmagnetic
  pt-soc-mag the same with starting_magnetization 0.5 at angle1 45, angle2 30 (nspin_mag 4)
  pt-nosoc   the same FR dataset with lspinorb = .false. (QE's average_pp)
  si-nc-mag  Si.pz-n-rrkjus_psl.0.1.UPF (scalar-relativistic), noncolin, m along angle1 90
  pt-paw-soc Pt.rel-pbe-n-kjpaw_psl.0.1.UPF, lspinorb, starting becsum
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
from defuqumat.kpm.moments import recursion, cross_recursion, pauli  # noqa: E402
from defuqumat.workflows.nscf import fixed_density_hamiltonians  # noqa: E402

ROOT = Path(defuqumat.__file__).parents[1]
PSEUDO = ROOT / "tests" / "data" / "pseudo"

PT = """
&control
  calculation = 'scf'
/
&system
  ibrav = 2, celldm(1) = 7.42, nat = 1, ntyp = 1,
  noncolin = .true., lspinorb = {soc}, nosym = .true., noinv = .true.,
  starting_magnetization(1) = {mag}, angle1(1) = 45.0, angle2(1) = 30.0,
  occupations = 'smearing', degauss = 0.02, smearing = 'mp',
  ecutwfc = {ecut}, ecutrho = {ecutrho},
/
&electrons
/
ATOMIC_SPECIES
 Pt 195.08 {dataset}
ATOMIC_POSITIONS alat
 Pt 0.0 0.0 0.0
K_POINTS automatic
 2 2 2 0 0 0
"""

SI = """
&control
  calculation = 'scf'
/
&system
  ibrav = 2, celldm(1) = 10.20, nat = 2, ntyp = 1,
  noncolin = .true., nosym = .true., noinv = .true.,
  starting_magnetization(1) = 0.5, angle1(1) = 90.0, angle2(1) = 30.0,
  occupations = 'smearing', degauss = 0.02,
  ecutwfc = 10.0, ecutrho = 40.0,
/
&electrons
/
ATOMIC_SPECIES
 Si 28.086 Si.pz-n-rrkjus_psl.0.1.UPF
ATOMIC_POSITIONS alat
 Si 0.00 0.00 0.00
 Si 0.25 0.25 0.25
K_POINTS automatic
 2 2 2 0 0 0
"""

CASES = {
    "pt-soc": PT.format(soc=".true.", mag=0.0, ecut=15.0, ecutrho=120.0,
                        dataset="Pt.rel-pz-n-rrkjus.UPF"),
    "pt-soc-mag": PT.format(soc=".true.", mag=0.5, ecut=15.0, ecutrho=120.0,
                            dataset="Pt.rel-pz-n-rrkjus.UPF"),
    "pt-nosoc": PT.format(soc=".false.", mag=0.0, ecut=15.0, ecutrho=120.0,
                          dataset="Pt.rel-pz-n-rrkjus.UPF"),
    "si-nc-mag": SI,
    "pt-soc0": PT.format(soc=".true.", mag=0.0, ecut=15.0, ecutrho=120.0,
                         dataset="Pt.rel-pz-n-rrkjus.UPF"),
    "pt-paw-soc": PT.format(soc=".true.", mag=0.0, ecut=15.0, ecutrho=120.0,
                            dataset="Pt.rel-pbe-n-kjpaw_psl.0.1.UPF"),
}
N_MOMENTS = 40


def spinor_factors(table, qq4, power):
    """(U, M^p - 1) for the spinor table diag(B, B) and Q[(a,i),(b,j)] = qq4[a,b,i,j]."""
    nkb = table.shape[1]
    u, r = np.linalg.qr(table, mode="reduced")
    r2 = scipy.linalg.block_diag(r, r)
    q2 = np.asarray(qq4).transpose(0, 2, 1, 3).reshape(2 * nkb, 2 * nkb)
    m = np.eye(2 * nkb) + r2 @ q2 @ r2.conj().T
    m = 0.5 * (m + m.conj().T)
    values, vectors = np.linalg.eigh(m)
    with np.errstate(invalid="ignore"):
        shifted = (vectors * (values.astype(complex) ** power - 1.0)) @ vectors.conj().T
    return u, shifted, values


def apply_spinor_power(u, shifted, psi, mask, xp=np):
    """psi + U2 (M^p - 1) U2^dagger psi on (..., 2 npwx), U2 = diag(U, U)."""
    npwx, nkb = u.shape
    comps = xp.where(mask, psi.reshape(psi.shape[:-1] + (2, npwx)), 0.0)
    c = xp.einsum("gk,...ag->...ak", u.conj(), comps).reshape(psi.shape[:-1] + (2 * nkb,))
    d = (c @ shifted.T).reshape(psi.shape[:-1] + (2, nkb))
    out = comps + xp.einsum("gk,...ak->...ag", u, d)
    return xp.where(mask, out, 0.0).reshape(psi.shape)


def cheb(values, centre, half, n):
    x = (np.asarray(values) - centre) / half
    return np.cos(np.arange(n)[:, None] * np.arccos(np.clip(x, -1, 1))[None, :])  # (N, nvals)


def run_case(name, text):
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calc = Calculator.from_text(text, PSEUDO, announce=False)
    calculation = calc.calculation
    if name.endswith("soc0"):
        # a fully relativistic dataset at soc_scale = 0: qq_so is its spin trace
        from defuqumat.scf.driver import Calculation

        calculation = Calculation(calc.system.with_soc_scale(0.0), calc.pseudos)
    becsum = calculation.starting_becsum() if calculation.is_paw else ()
    h = fixed_density_hamiltonians(calculation, calculation.starting_density(), becsum=becsum)[0]
    print(f"\n=== {name}: {type(h).__name__}, nspin_mag {h.nspin_mag}, npwx {h.npwx}, "
          f"nkb {h.projectors.at_k(0).shape[1]}, nk {h.mask.shape[0]}", flush=True)
    qq4 = np.asarray(h.qq)
    scalar = np.asarray(h.projectors.qq) if h.projectors.qq is not None else None
    print(f"  qq_so: max|[0,1]| {np.abs(qq4[0, 1]).max():.3e}  max|[1,0]| {np.abs(qq4[1, 0]).max():.3e}"
          f"  max|[0,0]-[1,1]| {np.abs(qq4[0, 0] - qq4[1, 1]).max():.3e}"
          f"  max|[0,0]-projectors.qq| "
          f"{(np.abs(qq4[0, 0] - scalar).max() if scalar is not None else float('nan')):.3e}"
          f"  max|qq_so| {np.abs(qq4).max():.3e}", flush=True)
    q2 = qq4.transpose(0, 2, 1, 3).reshape(2 * qq4.shape[2], 2 * qq4.shape[2])
    print(f"  Q2 anti-Hermitian part {np.abs(q2 - q2.conj().T).max():.3e}", flush=True)
    trace = 0.5 * (qq4[0, 0] + qq4[1, 1])
    zero = np.zeros_like(qq4[0, 0])
    controls = {
        "qq_so": qq4,
        "offdiag-zeroed": np.array([[qq4[0, 0], zero], [zero, qq4[1, 1]]]),
        "spin-trace x 1": np.array([[trace, zero], [zero, trace]]),
    }
    if scalar is not None:
        controls["projectors.qq x 1"] = np.array([[scalar, zero], [zero, scalar]])

    mask = np.asarray(h.mask)
    weights = np.asarray(calculation.system.kpoints.weights)
    dense = []
    worst_struct = worst_herm = worst_om = worst_back = worst_sigma = 0.0
    worst_comm = 0.0
    for ik in range(mask.shape[0]):
        live = np.concatenate([mask[ik], mask[ik]])
        table = np.where(mask[ik][:, None], np.asarray(h.projectors.at_k(ik)), 0.0)
        eye = np.eye(h.ndim, dtype=complex)
        s_app = np.asarray(h.apply_s(jnp.asarray(eye), ik)).T  # columns S e_j, unsymmetrised
        s_app = s_app[np.ix_(live, live)]
        s_mat = np.asarray(h.overlap_matrix(ik))[np.ix_(live, live)]
        worst_herm = max(worst_herm, np.abs(s_app - s_app.conj().T).max())
        worst_om = max(worst_om, np.abs(s_app - s_mat).max())
        u, sm1, _ = spinor_factors(table, qq4, 1.0)
        struct = apply_spinor_power(u, sm1, eye, np.concatenate([mask[ik]])).T  # S e_j
        worst_struct = max(worst_struct, np.abs(struct[np.ix_(live, live)] - s_app).max())
        u, sh, _ = spinor_factors(table, qq4, -0.5)
        rng = np.random.default_rng(ik)
        v = np.where(live, rng.normal(size=h.ndim) + 1j * rng.normal(size=h.ndim), 0.0)
        sv = np.zeros(h.ndim, complex)
        sv[live] = s_app @ v[live]
        back = apply_spinor_power(u, sh, apply_spinor_power(u, sh, sv, mask[ik]), mask[ik])
        worst_back = max(worst_back, np.abs(back - v).max() / np.abs(v).max())
        hd = np.asarray(h.matrix(ik))[np.ix_(live, live)]
        values, vectors = scipy.linalg.eigh(hd, s_app)
        dense.append((values, vectors, s_app, hd))
        # does sigma_z commute with S? and <y|sigma_z|y> against Re<x|sigma_z S|x>
        nl = live.sum() // 2
        sz = np.diag(np.concatenate([np.ones(nl), -np.ones(nl)]))
        worst_comm = max(worst_comm, np.abs(sz @ s_app - s_app @ sz).max())
        sw, sv_ = np.linalg.eigh(s_app)
        root = (sv_ * np.sqrt(sw)) @ sv_.conj().T
        y = root @ vectors
        a = np.einsum("in,ij,jn->n", y.conj(), sz, y).real
        b = np.einsum("in,ij,jn->n", vectors.conj(), sz @ s_app, vectors).real
        worst_sigma = max(worst_sigma, np.abs(a - b).max())
    print(f"  S by apply_s: anti-Hermitian {worst_herm:.3e}, against overlap_matrix {worst_om:.3e}, "
          f"against the 2nkb structure 1 + U2 (M - 1) U2^H {worst_struct:.3e}", flush=True)
    print(f"  prototype S^(-1/2) S^(-1/2) S v = v: {worst_back:.3e} (relative)", flush=True)
    print(f"  max|[sigma_z, S]| {worst_comm:.3e};  max_n |<y|sz|y> - Re<x|sz S|x>| {worst_sigma:.3e}",
          flush=True)
    lo = min(d[0].min() for d in dense)
    hi = max(d[0].max() for d in dense)
    centre, half = 0.5 * (hi + lo), 0.5 * (hi - lo) * 1.02
    exact = sum(w * cheb(d[0], centre, half, N_MOMENTS).sum(axis=1) for d, w in zip(dense, weights))
    print(f"  dense spectrum [{lo:.4f}, {hi:.4f}] Ry, mu_0 {exact[0]:.3f}", flush=True)
    n_steps = N_MOMENTS // 2 - 1
    for label, q in controls.items():
        moments = np.zeros(N_MOMENTS)
        min_m = np.inf
        for ik, w in enumerate(weights):
            live = np.concatenate([mask[ik], mask[ik]])
            table = np.where(mask[ik][:, None], np.asarray(h.projectors.at_k(ik)), 0.0)
            u, sh, mvals = spinor_factors(table, q, -0.5)
            min_m = min(min_m, mvals.min())
            if mvals.min() <= 0:
                continue

            def apply(vv, ik=ik, u=u, sh=sh, live=live):
                x = apply_spinor_power(u, sh, vv, mask[ik], xp=jnp)
                x = h.apply(x, ik)
                x = apply_spinor_power(u, sh, x, mask[ik], xp=jnp)
                return jnp.where(live, (x - centre * vv) / half, 0.0)

            start = np.eye(h.ndim, dtype=complex)[live]
            raw = np.asarray(recursion(apply, jnp.asarray(start), n_steps))  # (R, N)
            moments += w * raw.sum(axis=0)
        if min_m <= 0:
            print(f"  [{label:18s}] min eig M {min_m:.3e}: not positive definite, no S^(-1/2)",
                  flush=True)
            continue
        err = np.abs(moments - exact).max() / exact[0]
        print(f"  [{label:18s}] min eig M {min_m:.3e}; max|mu_n - dense| / mu_0 = {err:.3e}",
              flush=True)
    # S = 1: the plain H
    moments = np.zeros(N_MOMENTS)
    for ik, w in enumerate(weights):
        live = np.concatenate([mask[ik], mask[ik]])

        def apply(vv, ik=ik, live=live):
            x = h.apply(vv, ik)
            return jnp.where(live, (x - centre * vv) / half, 0.0)

        raw = np.asarray(recursion(apply, jnp.asarray(np.eye(h.ndim, dtype=complex)[live]), n_steps))
        moments += w * raw.sum(axis=0)
    finite = np.isfinite(moments).all() and np.abs(moments).max() <= 1.01 * moments[0]
    err = np.abs(moments - exact).max() / exact[0]
    print(f"  [{'S = 1':18s}] max|mu_n - dense| / mu_0 = {err:.3e}"
          f" (interval {'holds' if finite else 'broken: |mu_n| > mu_0'})", flush=True)

    # The projected moments: S^(1/2) phi on H^, against sum_n |<phi|S|x_n>|^2 T_n(e_n')
    from defuqumat.projwfc.projections import atomic_orbitals

    orbitals = np.asarray(atomic_orbitals(calculation))  # (nk, 2 npwx, natw)
    proj = np.zeros((orbitals.shape[-1], N_MOMENTS))
    plain = np.zeros_like(proj)
    ref = np.zeros_like(proj)
    for ik, w in enumerate(weights):
        live = np.concatenate([mask[ik], mask[ik]])
        table = np.where(mask[ik][:, None], np.asarray(h.projectors.at_k(ik)), 0.0)
        u, sh, _ = spinor_factors(table, qq4, -0.5)
        u, sp, _ = spinor_factors(table, qq4, 0.5)

        def apply(vv, ik=ik, u=u, sh=sh, live=live):
            x = apply_spinor_power(u, sh, vv, mask[ik], xp=jnp)
            x = h.apply(x, ik)
            x = apply_spinor_power(u, sh, x, mask[ik], xp=jnp)
            return jnp.where(live, (x - centre * vv) / half, 0.0)

        phi = orbitals[ik].T  # (natw, ndim)
        raised = apply_spinor_power(u, sp, phi, mask[ik])
        proj += w * np.asarray(recursion(apply, jnp.asarray(raised), n_steps))
        plain += w * np.asarray(recursion(apply, jnp.asarray(phi), n_steps))
        values, vectors, s_app, _ = dense[ik]
        p = phi[:, live].conj() @ s_app @ vectors
        ref += w * (np.abs(p) ** 2) @ cheb(values, centre, half, N_MOMENTS).T
    scale = np.abs(ref).max()
    print(f"  PDOS ({orbitals.shape[-1]} orbitals): S^(1/2) phi {np.abs(proj - ref).max() / scale:.3e};"
          f" unraised phi (control) {np.abs(plain - ref).max() / scale:.3e}", flush=True)
    print(f"  ({time.time() - t0:.1f} s)", flush=True)


def guard_lift_alone():
    """What the shipped wrapper does with a spinor if only the raise were removed."""
    from defuqumat.kpm.bounds import spectral_interval
    from defuqumat.kpm.overlap import SymmetrizedHamiltonian, _overlap_setup

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calc = Calculator.from_text(CASES["pt-soc"], PSEUDO, announce=False)
    calculation = calc.calculation
    h = fixed_density_hamiltonians(calculation, calculation.starting_density())[0]
    print("\n=== the guard lifted alone (pt-soc): the shipped wrapper on a spinor", flush=True)
    try:
        basis, upper, shifted = _overlap_setup(h)
        print(f"  _overlap_setup ran: U {basis.shape}, W {shifted.shape} (from projectors.qq, "
              f"the scalar qq, not h.qq)", flush=True)
        wrapped = SymmetrizedHamiltonian(h, basis, shifted)
        print(f"  wrapper mask {wrapped.mask.shape} against the state {h.ndim}; "
              f"hasattr _as_state {hasattr(wrapped, '_as_state')}", flush=True)
        spectral_interval((wrapped,))
        print("  spectral_interval ran: SILENT", flush=True)
    except Exception as error:  # noqa: BLE001
        print(f"  {type(error).__name__}: {str(error)[:300]}", flush=True)


if __name__ == "__main__":
    names = sys.argv[1:] or list(CASES)
    for name in names:
        if name == "guard":
            guard_lift_alone()
        else:
            run_case(name, CASES[name])
