"""Reviewer's own measurement of job A: what atomic_orbitals returns, and the start of get_kpm_pdos.

Nothing imported from the plan's probes. Si2, P171's cell (tests/unit/test_kpm_augmented.py::_silicon).
"""
import sys, time, warnings
from pathlib import Path
import numpy as np
import scipy.linalg
import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
import jax.numpy as jnp
from defuqumat import Calculator
from defuqumat.kpm.overlap import symmetrized
from defuqumat.kpm.traces import _given_moments, whole_grid_calculation
from defuqumat.kpm.dos import _evaluate
from defuqumat.projwfc.projections import atomic_orbitals, atomic_projections
from defuqumat.pseudo.atomic import atomic_wavefunctions
from defuqumat.workflows.nscf import fixed_density_hamiltonians

np.set_printoptions(linewidth=200, precision=6, suppress=True)
ROOT = Path(defuqumat.__file__).parents[1]
PSEUDO = ROOT / "tests" / "data" / "pseudo"
t0 = time.time()
N = 30
names = sys.argv[1:] or ["Si.pz-n-rrkjus_psl.0.1.UPF", "Si.pz-n-kjpaw_psl.0.1.UPF", "Si.pz-vbc.UPF"]

def tcheb(values, centre, half, n):
    return np.cos(np.arccos((values - centre) / half)[:, None] * np.arange(n)[None, :])  # (nvals, N)

def eye_dev(g):
    return np.abs(g - np.eye(g.shape[0])).max()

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
    print(f"\n######## {dataset}: has_overlap {h.has_overlap}, nk {nk}, npwx {npwx}, sum w {weights.sum():.3f}", flush=True)
    # raw atomic orbitals phi (no S, no orthonormalisation), straight from the pseudo module
    system = calculation.system
    phi_raw = np.asarray(atomic_wavefunctions(calculation.pseudos, system.structure, system.cell,
                                              calculation.basis.smooth, calculation.basis.planewaves,
                                              calculation.basis_kpoints))  # (nk, r, npwx)
    # dense S (from apply_s on the identity, unsymmetrised), dense H, eigh(H, S)
    dense = []
    for ik in range(nk):
        live = mask[ik]
        if h.has_overlap:
            s = np.asarray(h.apply_s(jnp.eye(npwx, dtype=h.dtype), ik)).T[np.ix_(live, live)]
            s_pkg = np.asarray(h.overlap_matrix(ik))[np.ix_(live, live)]
            assert np.abs(s - s_pkg).max() < 1e-12 and np.abs(s - s.conj().T).max() < 1e-12
        else:
            s = np.eye(int(live.sum()))
        hd = np.asarray(h.matrix(ik))[np.ix_(live, live)]
        values, x = scipy.linalg.eigh(hd, s)
        assert eye_dev(x.conj().T @ s @ x) < 1e-10
        dense.append((live, s, hd, values, x))
    nb = min(int(d[0].sum()) for d in dense)
    for kind in ("ortho-atomic", "atomic"):
        chi = np.asarray(atomic_orbitals(calculation, kind))  # (nk, npwx, r)
        r = chi.shape[-1]
        g_inv = g_plain = g_s = d_sphiL = d_phiL = 0.0
        for ik, (live, s, hd, values, x) in enumerate(dense):
            c = chi[ik][live]
            g_inv = max(g_inv, eye_dev(c.conj().T @ np.linalg.solve(s, c)))
            g_plain = max(g_plain, eye_dev(c.conj().T @ c))
            g_s = max(g_s, eye_dev(c.conj().T @ s @ c))
            p = phi_raw[ik][:, live].T  # (npw, r)
            if kind == "ortho-atomic":
                o = p.conj().T @ s @ p
                w, v = np.linalg.eigh(o)
                p = p @ ((v / np.sqrt(w)) @ v.conj().T)  # my own Loewdin: phi O^(-1/2)
            d_sphiL = max(d_sphiL, np.abs(c - s @ p).max())
            d_phiL = max(d_phiL, np.abs(c - p).max())
        print(f"\n== kind {kind!r}: Gram of chi = atomic_orbitals(...), max deviation from 1 over k:"
              f"\n   chi^H S^-1 chi: {g_inv:.2e}   chi^H chi: {g_plain:.2e}   chi^H S chi: {g_s:.2e}"
              f"\n   |chi - S phi_mine|: {d_sphiL:.2e}   |chi - phi_mine|: {d_phiL:.2e}"
              f"   (phi_mine = raw atomic wfc{' times O^(-1/2), my own' if kind == 'ortho-atomic' else ''})", flush=True)
        # weights per orbital and state: three forms
        pad = np.zeros((1, nk, nb, npwx), complex)
        for ik, (live, s, hd, values, x) in enumerate(dense):
            pad[0, ik][:, live] = x[:, :nb].T
        w_pkg = np.asarray(atomic_projections(calculation, jnp.asarray(pad), kind, symmetrize=False))[0]  # (nk, r, nb)
        dS = d1 = 0.0
        ref = {"<chi|x>": 0.0, "<chi|S|x>": 0.0}
        occ = {"<chi|x>": 0.0, "<chi|S|x>": 0.0}
        tot = {"<chi|x>": 0.0, "<chi|S|x>": 0.0}
        pdos = calc.get_kpm_pdos(n_moments=N, projectors=kind)
        for ik, (live, s, hd, values, x) in enumerate(dense):
            c = chi[ik][live]
            forms = {"<chi|x>": np.abs(c.conj().T @ x) ** 2, "<chi|S|x>": np.abs(c.conj().T @ s @ x) ** 2}
            d1 = max(d1, np.abs(forms["<chi|x>"][:, :nb] - w_pkg[ik]).max())
            dS = max(dS, np.abs(forms["<chi|S|x>"][:, :nb] - w_pkg[ik]).max())
            t = tcheb(values, pdos.centre, pdos.half_width, N)
            for key, f in forms.items():
                ref[key] = ref[key] + weights[ik] * f @ t
                occ[key] = occ[key] + weights[ik] * f[:, :4].sum(axis=1)
                tot[key] = tot[key] + weights[ik] * f.sum(axis=1)
        print(f"   atomic_projections (the projwfc route) on the dense eigenvectors, lowest {nb} states:"
              f" against |<chi|x>|^2 {d1:.2e}; against |<chi|S|x>|^2 {dS:.2e}", flush=True)
        shipped = pdos.moments[0]
        scale = np.abs(ref["<chi|x>"]).max()
        print(f"   shipped get_kpm_pdos mu_0 per orbital: {shipped[:, 0]}")
        print(f"   dense total weight, |<chi|x>|^2:   {tot['<chi|x>']}")
        print(f"   dense total weight, |<chi|S|x>|^2: {tot['<chi|S|x>']}")
        print(f"   shipped moments (N={N}) against dense |<chi|x>|^2: {np.abs(shipped - ref['<chi|x>']).max() / scale:.3e};"
              f" against dense |<chi|S|x>|^2: {np.abs(shipped - ref['<chi|S|x>']).max() / scale:.3e}", flush=True)
        if h.has_overlap:
            wrapped = symmetrized((h,))
            starts = jnp.stack([wrapped[0].half_inverse(jnp.asarray(chi[ik].T), ik) for ik in range(nk)])
            fixed = _given_moments(wrapped, starts, pdos.centre, pdos.half_width, N, weights, None)[0]
            print(f"   corrected start S^(-1/2) chi: mu_0 {fixed[:, 0]}"
                  f"\n   its moments against dense |<chi|x>|^2: {np.abs(fixed - ref['<chi|x>']).max() / scale:.3e};"
                  f" against dense |<chi|S|x>|^2: {np.abs(fixed - ref['<chi|S|x>']).max() / scale:.3e}", flush=True)
        print(f"   kernel-free Loewdin charges (4 occupied bands, weights sum to 2), per orbital:"
              f"\n     |<chi|x>|^2   {occ['<chi|x>']}  total {occ['<chi|x>'].sum():.5f}"
              f"\n     |<chi|S|x>|^2 {occ['<chi|S|x>']}  total {occ['<chi|S|x>'].sum():.5f}"
              f"\n     ratio         {occ['<chi|S|x>'] / occ['<chi|x>']}", flush=True)
        if kind == "ortho-atomic":
            # T0c of the plan: the KPM charges at mid-gap against the Loewdin charges
            top = max(d[3][3] for d in dense); bottom = min(d[3][4] for d in dense)
            mid = 0.5 * (top + bottom)
            print(f"   gap of the dense spectrum on this grid: {bottom - top:.4f} Ry, mid-gap {mid:.4f}")
            for broadening in (0.005, 0.0025):
                fine = calc.get_kpm_pdos(broadening=broadening, reference_energy=mid, projectors=kind)
                q_ship = fine.charges_at(mid)[0]
                line = (f"   broadening {broadening} (N = {fine.n_moments}): shipped charges_at(mid-gap) total {q_ship.sum():.5f},"
                        f" max per-orbital miss from Loewdin {np.abs(q_ship - occ['<chi|x>']).max():.2e}"
                        f" (from the <chi|S|x> sum {np.abs(q_ship - occ['<chi|S|x>']).max():.2e})")
                if h.has_overlap:
                    fm = _given_moments(wrapped, starts, fine.centre, fine.half_width, fine.n_moments, weights, None)
                    _, count = _evaluate(fm, fine.kernel, fine.n_moments, fine.centre, fine.half_width, np.array([mid]))
                    q_fix = count[0, :, 0]
                    line += f"; corrected start total {q_fix.sum():.5f}, max miss {np.abs(q_fix - occ['<chi|x>']).max():.2e}"
                print(line, flush=True)
    print(f"({time.time() - t0:.1f} s)", flush=True)
