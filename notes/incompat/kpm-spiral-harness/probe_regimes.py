"""KPM spiral plan, probe 3: the wedge, q = 0, an augmented spiral, and the local axis.

Usage: probe_regimes.py <worktree> <wedge|zero|augmented|axis>

No SCF anywhere; the starting density, the guard bypassed as in probe_guard.py.

  wedge      the zigzag hydrogen chain of ``tests/unit/test_spiral_symmetry.py``
             (``ZIGZAG``, 3x3x4, the spin space group of four operations) at
             6 Ry: exact DOS moments on the wedge with its weights against the
             whole grid (``nosym``), and what ``whole_grid_calculation`` raises on
             the wedge (the PDOS, LDOS and conductivity call it).
  zero       ``h2-chain-spiral.in`` at ``spiral_q = 0`` against the same file
             without ``spiral_q``: the stochastic DOS moments at one seed, with
             the control variate, and the PDOS moments.
  augmented  ``o2-chain-spiral-us.in`` and the PAW swap: what the symmetrised
             overlap says once the spiral guard is gone.
  axis       the local axis of the h2 chain from moments: the Löwdin moment
             ``M_a = sum_n f(e_n) s_a,n`` from the dense spectrum (all states,
             the reference), from the lowest ``nbnd`` (what ``get_pdos`` sees),
             and from the exact moments through the Chebyshev series of the
             occupation function at N moments, with and without the Jackson
             kernel.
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
from defuqumat.kpm.moments import live_mask  # noqa: E402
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


def swapped(name, swaps):
    text = (QE / name).read_text() if not name.startswith("\n") else name
    for old, new in swaps:
        assert old in text, old
        text = text.replace(old, new)
    return text


if what == "wedge":
    sys.path.insert(0, str(root / "tests" / "unit"))
    from test_spiral_symmetry import ZIGZAG, _nosym  # noqa: E402

    # the wedge's FFT box follows its fractional translations, so a cutoff is
    # chosen at which the two boxes agree (P189): one Hamiltonian, two k-sets
    for ecut in (6.0, 5.0, 7.0, 8.0, 9.0, 10.0, 12.0):
        text = ZIGZAG.replace("ecutwfc = 25.0", f"ecutwfc = {ecut}")
        wedge = calculation_of(text)
        whole = calculation_of(_nosym(text))
        print(stamp(), "ecutwfc", ecut, "boxes", wedge.basis.dense.grid, whole.basis.dense.grid,
              flush=True)
        if wedge.basis.dense.grid == whole.basis.dense.grid:
            break
    print(stamp(), "wedge nk", wedge.system.kpoints.nk, "nsym", len(wedge.symmetries.rotations)
          if hasattr(wedge.symmetries, "rotations") else "?", "whole nk", whole.system.kpoints.nk,
          flush=True)
    dw, dwh = wedge.starting_density(), whole.starting_density()
    print(stamp(), f"starting densities differ by {float(jnp.max(jnp.abs(dw - dwh))):.2e}",
          flush=True)
    (hw,) = fixed_density_hamiltonians(wedge, dw)
    (hh,) = fixed_density_hamiltonians(whole, dw)
    c1, h1, _ = spectral_interval((hh,), k_batch=None)
    centre, half = c1, 1.02 * h1
    N = 24
    mw = kdos.kpm_moments((hw,), np.asarray(wedge.system.kpoints.weights), centre, half, N,
                          trace="exact", k_batch=None)[0, 0]
    mh = kdos.kpm_moments((hh,), np.asarray(whole.system.kpoints.weights), centre, half, N,
                          trace="exact", k_batch=None)[0, 0]
    print(stamp(), f"wedge exact DOS moments vs whole grid: {np.max(np.abs(mw - mh)):.2e}"
          f" of mu_0 {mh[0]:.2f}", flush=True)
    # the arm: the wedge's points with equal weights (no completion by multiplicity)
    nkw = wedge.system.kpoints.nk
    flat = kdos.kpm_moments((hw,), np.full(nkw, 1.0 / nkw), centre, half, N, trace="exact",
                            k_batch=None)[0, 0]
    print(stamp(), f"arm, equal weights on the wedge: {np.max(np.abs(flat - mh)):.2e}",
          flush=True)
    from defuqumat.kpm.traces import whole_grid_calculation

    try:
        whole_grid_calculation(wedge)
        print(stamp(), "whole_grid_calculation on the wedge RAN", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(stamp(), "whole_grid_calculation on the wedge raised", type(exc).__name__,
              str(exc)[:200], flush=True)

elif what == "zero":
    cheap = (("ecutwfc = 25.0, ecutrho = 100.0", "ecutwfc = 6.0, ecutrho = 24.0"),)
    zero = calculation_of(swapped("h2-chain-spiral.in", cheap + (
        ("spiral_q(3) = 0.25", "spiral_q(3) = 0.0"),)))
    plain = calculation_of(swapped("h2-chain-spiral.in", cheap + (
        ("    spiral_q(1) = 0.0, spiral_q(2) = 0.0, spiral_q(3) = 0.25\n", ""),)))
    print(stamp(), "zero spiral:", zero.spiral, "plain spiral:", plain.spiral, flush=True)
    d0 = zero.starting_density()
    dp = plain.starting_density()
    print(stamp(), f"starting densities differ by {float(jnp.max(jnp.abs(d0 - dp))):.2e}",
          flush=True)
    m0, mp = np.asarray(live_mask(fixed_density_hamiltonians(zero, d0)[0])), \
        np.asarray(live_mask(fixed_density_hamiltonians(plain, dp)[0]))
    print(stamp(), "live masks equal:", bool(np.array_equal(m0, mp)), flush=True)
    for label, variate in (("plain", False), ("variate", "auto")):
        r0 = kdos.run_kpm_dos(zero.system, zero.pseudos, d0, calculation=zero, n_moments=40,
                              n_random=4, fermi_energy=0.0, control_variate=variate)
        rp = kdos.run_kpm_dos(plain.system, plain.pseudos, dp, calculation=plain,
                              n_moments=40, n_random=4, fermi_energy=0.0,
                              control_variate=variate)
        print(stamp(), f"q = 0 vs plain, stochastic DOS samples ({label}):"
              f" {np.max(np.abs(r0.samples - rp.samples)):.2e} of"
              f" {np.max(np.abs(rp.samples)):.1f}", flush=True)
    from defuqumat.kpm.traces import run_kpm_pdos

    p0 = run_kpm_pdos(zero.system, zero.pseudos, d0, calculation=zero, n_moments=40)
    pp = run_kpm_pdos(plain.system, plain.pseudos, dp, calculation=plain, n_moments=40)
    print(stamp(), f"q = 0 vs plain, PDOS moments: {np.max(np.abs(p0.moments - pp.moments)):.2e}",
          flush=True)

elif what == "augmented":
    cheap = (("ecutwfc = 25.0, ecutrho = 200.0", "ecutwfc = 15.0, ecutrho = 120.0"),)
    for label, extra in (("ultrasoft", ()), ("paw", (("O.pz-rrkjus.UPF", "O.pz-kjpaw.UPF"),))):
        calc = calculation_of(swapped("o2-chain-spiral-us.in", cheap + extra))
        density = calc.starting_density()
        becsum = ()
        if calc.is_paw:
            becsum = calc.starting_becsum() if hasattr(calc, "starting_becsum") else ()
        try:
            kdos.kpm_setup(calc.system, calc.pseudos, density, calculation=calc,
                           symmetrize=True, becsum=becsum)
            print(stamp(), label, "kpm_setup RAN", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(stamp(), label, "raised", type(exc).__name__, str(exc)[:260], flush=True)
        qq = np.asarray(calc.qq_so) if getattr(calc, "qq_so", None) is not None else None
        if qq is not None:
            print(stamp(), label, f"max |qq_so[0,1]| {np.max(np.abs(qq[0, 1])):.1e},"
                  f" |qq_so[0,0] - qq_so[1,1]| {np.max(np.abs(qq[0, 0] - qq[1, 1])):.1e}",
                  flush=True)

elif what == "axis":
    from scipy.special import erfc

    from defuqumat.projwfc.projections import atomic_orbitals, calculation_channels

    cheap = (("ecutwfc = 25.0, ecutrho = 100.0", "ecutwfc = 6.0, ecutrho = 24.0"),)
    calc = calculation_of(swapped("h2-chain-spiral.in", cheap))
    density = calc.starting_density()
    (h,) = fixed_density_hamiltonians(calc, density)
    nk, npwx = calc.system.kpoints.nk, h.npwx
    weights = np.asarray(calc.system.kpoints.weights)
    mask = np.asarray(live_mask(h))
    orbitals = np.asarray(atomic_orbitals(calc))
    channels = calculation_channels(calc)
    ups = [i for i, c in enumerate(channels) if c.s_z > 0]
    downs = [next(j for j, d in enumerate(channels) if d.atom == channels[i].atom
                  and (d.wfc, d.l, d.m) == (channels[i].wfc, channels[i].l, channels[i].m)
                  and d.s_z < 0) for i in ups]
    q = np.asarray(calc.system.spiral_q, dtype=float)
    tau = np.asarray(calc.system.structure.positions_crystal(calc.system.cell), dtype=float)
    phase = np.exp(2j * np.pi * (tau[[channels[i].atom for i in ups]] @ q))
    spectra = []
    for ik in range(nk):
        live = mask[ik]
        e, v = np.linalg.eigh(np.asarray(h.matrix(ik))[np.ix_(live, live)])
        full = np.zeros((h.ndim, v.shape[1]), complex)
        full[live] = v
        p = np.conj(orbitals[ik]).T @ full
        u, d = p[ups], p[downs]
        cross = 2.0 * np.conj(u) * d * phase[:, None]
        spectra.append((e, np.stack([np.abs(u) ** 2 + np.abs(d) ** 2, cross.real, cross.imag,
                                     np.abs(u) ** 2 - np.abs(d) ** 2])))
    degauss, nelec, nbnd = 0.10, float(calc.nelec), calc.system.nbnd
    alle = np.concatenate([s[0] for s in spectra])
    allw = np.concatenate([np.full(s[0].size, w) for s, w in zip(spectra, weights)])

    def count(ef):
        return float(np.sum(allw * 0.5 * erfc(-(ef - alle) / degauss)))

    lo, hi = alle.min() - 1, alle.max()
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if count(mid) < nelec else (lo, mid)
    ef = 0.5 * (lo + hi)
    occ = lambda e: 0.5 * erfc(-(ef - e) / degauss)  # noqa: E731
    exact = sum(w * comp[1:] @ occ(e) for (e, comp), w in zip(spectra, weights))
    cut = sum(w * comp[1:, :, :nbnd] @ occ(e[:nbnd]) for (e, comp), w in zip(spectra, weights))
    print(stamp(), f"E_F {ef:.6f} Ry, nbnd {nbnd}, occupation of band nbnd+1 at most"
          f" {max(occ(e[nbnd]) for e, _ in spectra):.1e}", flush=True)

    def angle(a, b):
        a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
        return float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))

    print(stamp(), "moment per spatial orbital, all states:", np.round(exact.T, 6).tolist(),
          flush=True)
    print(stamp(), f"lowest nbnd against all: {np.max(np.abs(cut - exact)):.2e}", flush=True)
    c, hw, _ = spectral_interval((h,), k_batch=None)
    from defuqumat.kpm.kernels import get_kernel

    xs = np.cos(np.pi * (np.arange(4096) + 0.5) / 4096)  # Chebyshev-Gauss nodes
    fx = occ(c + hw * xs)
    for N in (64, 128, 256, 512, 1024):
        n = np.arange(N)
        coeff = (2.0 - (n == 0)) * (np.cos(np.outer(n, np.arccos(xs))) @ fx) / xs.size
        for kernel in ("none", "jackson"):
            g = np.ones(N) if kernel == "none" else np.asarray(get_kernel("jackson").factors(N))
            got = 0.0
            for (e, comp), w in zip(spectra, weights):
                x = np.clip((e - c) / hw, -1, 1)
                mom = comp[1:] @ np.cos(np.outer(np.arccos(x), n))  # (3, nproj, N)
                got = got + w * mom @ (g * coeff)
            worst = max(angle(got[:, p], exact[:, p]) for p in range(exact.shape[1]))
            print(stamp(), f"N = {N:5d} {kernel:8s}: |M - M_exact| {np.max(np.abs(got - exact)):.2e},"
                  f" largest angle {worst:.2e} deg", flush=True)
print(stamp(), "DONE", flush=True)
