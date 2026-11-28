"""KPM spiral plan, probe 4: the regimes K1 also hid, the sign of q, and the PDOS supercell.

Usage: probe_extra.py <worktree> <hubbard|sign|nii|pdos_supercell>

No SCF; the starting density (and the starting ``ns`` for DFT+U); the guard
bypassed as in probe_guard.py.

  hubbard         h2 at 8 Ry with ``HUBBARD (ortho-atomic) U H-1s 4.0``: exact DOS
                  moments against the dense ``matrix(ik)``, which adds
                  ``hubbard.matrix(ik)``; and the PDOS moments against the dense
                  eigenvectors on the spliced orbitals.
  sign            h2 at 8 Ry, exact DOS moments at ``spiral_q(3) = -0.25`` against
                  ``+0.25``: planar (``angle1 = 90``) and conical (``angle1 = 60``).
  nii             ``nii-chain-spiral.in`` (fully relativistic dojo at
                  ``soc_scale = 0``) at 12 Ry: exact DOS moments against the dense
                  matrix, and the PDOS moments on the j-averaged spliced set.
  pdos_supercell  h2 and si2 at 6/24 Ry against the four-cell supercell at the
                  unfolded density: the z columns of each supercell atom against
                  the spiral's, and the cross moment turned by ``q . tau`` on both
                  sides (``tau`` the spiral's stored position, and for the
                  supercell atom its position in the spiral's crystal
                  coordinates).
"""
import sys
import time
from pathlib import Path

import numpy as np

root = Path(sys.argv[1]).resolve()
what = sys.argv[2]
sys.path.insert(0, str(root))
import defuqumat  # noqa: E402

print("defuqumat from", defuqumat.__file__, flush=True)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import defuqumat.kpm.dos as kdos  # noqa: E402
from defuqumat.io.pwin import parse_pw_input  # noqa: E402
from defuqumat.kpm.bounds import spectral_interval  # noqa: E402
from defuqumat.kpm.moments import chebyshev_moments, live_mask  # noqa: E402
from defuqumat.projwfc.projections import atomic_orbitals, calculation_channels  # noqa: E402
from defuqumat.pseudo import read_upf  # noqa: E402
from defuqumat.scf.driver import Calculation  # noqa: E402
from defuqumat.system.builder import build_system  # noqa: E402
from defuqumat.workflows.nscf import fixed_density_hamiltonians  # noqa: E402

T0 = time.time()
PSEUDO = root / "tests" / "data" / "pseudo"
QE = root / "tests" / "data" / "qe"
original_guard = kdos.require_a_kpm_regime


def guard_without_spiral(calculation, hamiltonians):
    class Shadow:
        spiral = False

    original_guard(Shadow(), hamiltonians)


kdos.require_a_kpm_regime = guard_without_spiral


def stamp():
    return f"[t={time.time() - T0:.0f}s]"


def calculation_of(text):
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    return Calculation(system, pseudos)


def swapped(name, swaps, append=""):
    text = (QE / name).read_text()
    for old, new in swaps:
        assert old in text, old
        text = text.replace(old, new)
    return text + append


def dense_spectra(h):
    mask = np.asarray(live_mask(h))
    out = []
    for ik in range(mask.shape[0]):
        live = mask[ik]
        e, v = np.linalg.eigh(np.asarray(h.matrix(ik))[np.ix_(live, live)])
        full = np.zeros((h.ndim, v.shape[1]), complex)
        full[live] = v
        out.append((e, full))
    return out


def cheb(e, centre, half, N):
    x = np.clip((np.asarray(e) - centre) / half, -1, 1)
    return np.cos(np.arange(N)[None, :] * np.arccos(x)[:, None])


def dos_and_pdos(calc, h, label, ns=None, N=40):
    weights = np.asarray(calc.system.kpoints.weights)
    centre, half, _ = spectral_interval((h,), k_batch=None)
    spectra = dense_spectra(h)
    lo = min(s[0][0] for s in spectra)
    hi = max(s[0][-1] for s in spectra)
    exact = kdos.kpm_moments((h,), weights, centre, half, N, trace="exact", k_batch=None)[0, 0]
    ref = sum(w * cheb(e, centre, half, N).sum(0) for (e, _), w in zip(spectra, weights))
    print(stamp(), f"{label}: interval holds dense [{lo:.4f}, {hi:.4f}]:"
          f" {centre - half < lo and centre + half > hi}; exact DOS moments vs dense"
          f" {np.max(np.abs(exact - ref)):.2e} of mu_0 {ref[0]:.2f}", flush=True)
    orbitals = jnp.swapaxes(atomic_orbitals(calc), 1, 2)
    raw = np.asarray(chebyshev_moments(h, centre, half, jax.random.PRNGKey(0), N // 2 - 1,
                                       orbitals.shape[1], kind="given", k_batch=None,
                                       given=orbitals))
    got = np.einsum("k,krn->rn", weights, raw)
    pref = 0
    orb = np.asarray(orbitals)
    for (e, full), w, ik in zip(spectra, weights, range(len(weights))):
        pref = pref + w * (np.abs(np.conj(orb[ik]) @ full) ** 2) @ cheb(e, centre, half, N)
    print(stamp(), f"{label}: PDOS moments ({orb.shape[1]} columns) vs dense"
          f" {np.max(np.abs(got - pref)):.2e} of {np.max(pref[:, 0]):.3f}", flush=True)
    return exact


if what == "hubbard":
    text = swapped("h2-chain-spiral.in", (("ecutwfc = 25.0, ecutrho = 100.0",
                                           "ecutwfc = 8.0, ecutrho = 32.0"),),
                   "HUBBARD {ortho-atomic}\n U H-1s 4.0\n")
    calc = calculation_of(text)
    assert calc.is_hubbard and calc.spiral
    ns = calc.starting_ns()
    (h,) = fixed_density_hamiltonians(calc, calc.starting_density(), ns=ns)
    print(stamp(), "hubbard term present:", h.hubbard is not None, flush=True)
    dos_and_pdos(calc, h, "DFT+U h2")

elif what == "sign":
    cheap = (("ecutwfc = 25.0, ecutrho = 100.0", "ecutwfc = 8.0, ecutrho = 32.0"),)
    for angle in ("90.0", "60.0"):
        moments = {}
        for sign in ("0.25", "-0.25"):
            calc = calculation_of(swapped("h2-chain-spiral.in", cheap + (
                ("angle1(1) = 90.0", f"angle1(1) = {angle}"),
                ("spiral_q(3) = 0.25", f"spiral_q(3) = {sign}"))))
            (h,) = fixed_density_hamiltonians(calc, calc.starting_density())
            moments[sign] = (h, np.asarray(calc.system.kpoints.weights))
        c, hw, _ = spectral_interval((moments["0.25"][0], moments["-0.25"][0]), k_batch=None)
        a, b = (kdos.kpm_moments((moments[s][0],), moments[s][1], c, 1.02 * hw, 40,
                                 trace="exact", k_batch=None)[0, 0] for s in ("0.25", "-0.25"))
        print(stamp(), f"angle1 = {angle}: exact DOS moments at -q against +q"
              f" {np.max(np.abs(a - b)):.2e} of mu_0 {a[0]:.1f}", flush=True)

elif what == "nii":
    calc = calculation_of(swapped("nii-chain-spiral.in", (("ecutwfc = 34.0", "ecutwfc = 12.0"),)))
    assert calc.spiral and calc.system.lspinorb
    (h,) = fixed_density_hamiltonians(calc, calc.starting_density())
    print(stamp(), "nii npwx", h.npwx, "nkb", h.projectors.nkb, "nk", calc.system.kpoints.nk,
          flush=True)
    dos_and_pdos(calc, h, "NiI soc_scale=0", N=24)

elif what == "pdos_supercell":
    from defuqumat.workflows.spiral import unfold_spiral_density

    for cell in ("h2", "si2"):
        swaps = [("ecutwfc = 25.0, ecutrho = 100.0", "ecutwfc = 6.0, ecutrho = 24.0")]
        if cell == "si2":
            swaps.append(("H  1.008  H.pz-vbc.UPF", "Si 28.086 Si.pz-vbc.UPF"))
        sp_text = swapped("h2-chain-spiral.in", swaps)
        sc_text = swapped("h2-chain-4cell.in", swaps)
        if cell == "si2":
            sp_text = sp_text.replace(" H 0.", " Si 0.").replace(" H 3.", " Si 3.")
            sc_text = sc_text.replace(" H 0.", " Si 0.").replace(" H 3.", " Si 3.")
        sp, sc = calculation_of(sp_text), calculation_of(sc_text)
        density = sp.starting_density()
        lab = unfold_spiral_density(np.asarray(density), sp.system.spiral_q, (1, 1, 4),
                                    sc.basis.dense.grid)
        (hs,) = fixed_density_hamiltonians(sp, density)
        (hc,) = fixed_density_hamiltonians(sc, jnp.asarray(lab))
        c1, h1, _ = spectral_interval((hc,), k_batch=None)
        c2, h2, _ = spectral_interval((hs,), k_batch=None)
        lo, hi = min(c1 - h1, c2 - h2), max(c1 + h1, c2 + h2)
        centre, half, N = 0.5 * (lo + hi), 0.51 * (hi - lo), 32

        def fam_moments(calc, h):
            """``(diag (r, N), cross {(up, dn): (N,)})`` k-weighted, doubling for both."""
            orb = jnp.swapaxes(atomic_orbitals(calc), 1, 2)  # (nk, r, ndim)
            weights = np.asarray(calc.system.kpoints.weights)
            mask = live_mask(h)
            ch = calculation_channels(calc)
            pairs = [(i, next(j for j, d in enumerate(ch) if d.atom == c.atom and d.s_z < 0
                              and (d.wfc, d.l, d.m) == (c.wfc, c.l, c.m)))
                     for i, c in enumerate(ch) if c.s_z > 0]
            diag = 0
            cross = {p: 0 for p in pairs}
            for ik, w in enumerate(weights):
                live = mask[ik]

                def apply(v, ik=ik, live=live):
                    return jnp.where(live, (h.apply(v, ik) - centre * v) / half, 0.0)

                fam = [orb[ik], apply(orb[ik])]
                for _ in range(N // 2 - 1):
                    fam.append(2.0 * apply(fam[-1]) - fam[-2])
                fam = np.asarray(jnp.stack(fam))  # (N/2, r, ndim)
                gram_same = np.einsum("mrg,mrg->mr", np.conj(fam), fam)
                gram_next = np.einsum("mrg,mrg->mr", np.conj(fam[1:]), fam[:-1])
                d = np.zeros((fam.shape[1], N))
                d[:, 0], d[:, 1] = gram_same[0].real, gram_next[0].real
                d[:, 2::2] = 2 * gram_same[1:N // 2].real.T - d[:, :1]
                d[:, 3::2] = 2 * gram_next[1:N // 2].real.T - d[:, 1:2]
                diag = diag + w * d
                for (i, j) in pairs:
                    s = np.einsum("mg,mg->m", np.conj(fam[:, j]), fam[:, i])
                    nx = np.einsum("mg,mg->m", np.conj(fam[1:, j]), fam[:-1, i])
                    cvec = np.zeros(N, complex)
                    cvec[0], cvec[1] = s[0], nx[0]
                    cvec[2::2] = 2 * s[1:N // 2] - s[0]
                    cvec[3::2] = 2 * nx[1:N // 2] - nx[0]
                    cross[(i, j)] = cross[(i, j)] + w * cvec
            return ch, diag, cross

        chs, ds, xs = fam_moments(sp, hs)
        chc, dc, xc = fam_moments(sc, hc)
        q = np.asarray(sp.system.spiral_q, dtype=float)
        tau_s = np.asarray(sp.system.structure.positions_crystal(sp.system.cell))
        # supercell positions in the spiral's crystal coordinates
        cart = np.asarray(sc.system.structure.positions_crystal(sc.system.cell)) @ np.asarray(
            sc.system.cell.at)
        tau_c = cart @ np.linalg.inv(np.asarray(sp.system.cell.at))
        nat = sp.system.structure.nat
        worst_d = worst_x = worst_x_arm = 0.0
        for i, c in enumerate(chs):
            for a_sc in range(sc.system.structure.nat):
                if a_sc % nat != c.atom:
                    continue
                j = next(k for k, d in enumerate(chc) if d.atom == a_sc and d.s_z == c.s_z
                         and (d.wfc, d.l, d.m) == (c.wfc, c.l, c.m))
                worst_d = max(worst_d, np.max(np.abs(ds[i] - dc[j])))
        for (i, j), xsp in xs.items():
            turned_sp = np.exp(2j * np.pi * q @ tau_s[chs[i].atom]) * xsp
            for (k, l), xsc in xc.items():
                if chc[k].atom % nat != chs[i].atom or (chc[k].wfc, chc[k].l, chc[k].m) != (
                        chs[i].wfc, chs[i].l, chs[i].m):
                    continue
                t = tau_c[chc[k].atom]
                worst_x = max(worst_x, np.max(np.abs(
                    turned_sp - np.exp(2j * np.pi * q @ t) * xsc)))
                worst_x_arm = max(worst_x_arm, np.max(np.abs(
                    turned_sp - np.exp(-2j * np.pi * q @ t) * xsc)))
        size = max(np.max(np.abs(v)) for v in xs.values())
        print(stamp(), f"{cell}: z columns, each supercell atom vs the spiral"
              f" {worst_d:.2e} of {np.max(ds[:, 0]):.4f}; turned cross"
              f" {worst_x:.2e} of {size:.3e}; arm, the other sense of the turn"
              f" {worst_x_arm:.2e}", flush=True)
print(stamp(), "DONE", flush=True)
