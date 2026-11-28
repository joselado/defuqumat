"""KPM spiral plan, probe 1: what runs on a spin spiral once the guard is bypassed.

Usage: probe_guard.py <worktree> [cell]     cell in {h2, h, si2}

No SCF: the starting density of the spiral, which carries the moments by
construction. The guard ``kpm/dos.py:require_a_kpm_regime`` is replaced by a
copy without its spiral branch (module attribute, so ``kpm_setup`` and every
trace that calls it see the copy), and each trace is called as it is.

What is measured, each against the dense ``SpinorHamiltonian.matrix(ik)`` on
the live block of the doubled mask (an assembly that shares the rows with
``apply`` but not the code):

  A  the spectral interval against the dense edges;
  B  the exact-trace DOS moments against ``sum_i T_n(e_i')``, and the same with
     the live mask mutated (the up sphere's mask on both halves): the arm;
  C  ``k_batch = 1`` against the whole axis;
  D  the stochastic DOS with the control variate on ``"auto"``: does it run;
  E  the PDOS moments against ``sum_n |<phi|psi_n>|^2 T_n(e_n')`` from the dense
     eigenvectors on the spliced orbitals, and the cross moment
     ``sum_n conj(u_n) d_n T_n(e_n')`` from two Chebyshev families by the doubling
     trick (``c_2n = 2 <b_n|a_n> - c_0``, ``c_2n+1 = 2 <b_n+1|a_n> - c_1``);
  F  the spin-resolved trace: ``pauli`` on the doubled vector against the
     laboratory ``Tr[sigma_x T_n]``, which is exactly zero at each k (sigma_x
     has no element between k + q/2 + G and k - q/2 + G' unless q is a
     reciprocal vector);
  G  the LDOS, the unfolding and the conductivity: what they raise.
"""
import sys
import time
from pathlib import Path

import numpy as np

root = Path(sys.argv[1]).resolve()
cell = sys.argv[2] if len(sys.argv) > 2 else "h2"
sys.path.insert(0, str(root))
import defuqumat  # noqa: E402

print("defuqumat from", defuqumat.__file__, flush=True)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import defuqumat.kpm.dos as kdos  # noqa: E402
from defuqumat.io.pwin import parse_pw_input  # noqa: E402
from defuqumat.kpm.bounds import spectral_interval  # noqa: E402
from defuqumat.kpm.moments import chebyshev_moments, live_mask, spin_moments  # noqa: E402
from defuqumat.projwfc.projections import atomic_orbitals, calculation_channels  # noqa: E402
from defuqumat.pseudo import read_upf  # noqa: E402
from defuqumat.scf.driver import Calculation  # noqa: E402
from defuqumat.system.builder import build_system  # noqa: E402
from defuqumat.workflows.nscf import fixed_density_hamiltonians  # noqa: E402

T0 = time.time()
PSEUDO = root / "tests" / "data" / "pseudo"
QE = root / "tests" / "data" / "qe"
CELLS = {
    # chosen for cost: an identity of the route holds at any cutoff
    "h2": ("h2-chain-spiral.in", (("ecutwfc = 25.0, ecutrho = 100.0",
                                   "ecutwfc = 8.0, ecutrho = 32.0"),)),
    "h": ("h-chain-spiral.in", (("ecutwfc = 25.0", "ecutwfc = 8.0"),)),
    # the h2 geometry with a dataset that carries projectors (3s 3p, PP_CHI)
    "si2": ("h2-chain-spiral.in", (("ecutwfc = 25.0, ecutrho = 100.0",
                                    "ecutwfc = 6.0, ecutrho = 24.0"),
                                   ("H  1.008  H.pz-vbc.UPF", "Si 28.086 Si.pz-vbc.UPF"),
                                   (" H 0.0000000000", " Si 0.0000000000"),
                                   (" H 3.0000000000", " Si 3.0000000000"),
                                   ("nbnd = 8", "nbnd = 12"))),
}


def stamp():
    return f"[t={time.time() - T0:.0f}s]"


def text_of(name, swaps):
    text = (QE / name).read_text()
    for old, new in swaps:
        assert old in text, old
        text = text.replace(old, new)
    return text


def calculation_of(text):
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    return Calculation(system, pseudos)


original_guard = kdos.require_a_kpm_regime


def guard_without_spiral(calculation, hamiltonians):
    class Shadow:
        spiral = False

    shadow = Shadow()
    original_guard(shadow, hamiltonians)


kdos.require_a_kpm_regime = guard_without_spiral

name, swaps = CELLS[cell]
calc = calculation_of(text_of(name, swaps))
assert calc.spiral
density = calc.starting_density()
(h,) = fixed_density_hamiltonians(calc, density)
nk = calc.system.kpoints.nk
npwx = h.npwx
weights = np.asarray(calc.system.kpoints.weights)
mask = np.asarray(live_mask(h))
print(stamp(), cell, "nk", nk, "npwx", npwx, "ndim", h.ndim, "nkb", h.projectors.nkb,
      "live per k", mask.sum(axis=1).tolist(), "weights", weights.tolist(), flush=True)

# --- A: interval against the dense edges -----------------------------------
dense = []
for ik in range(nk):
    m = np.asarray(h.matrix(ik))
    live = mask[ik]
    sub = m[np.ix_(live, live)]
    e, v = np.linalg.eigh(sub)
    dense.append((e, v, live))
low = min(d[0][0] for d in dense)
high = max(d[0][-1] for d in dense)
centre, half, bottom = spectral_interval((h,), k_batch=None)
print(stamp(), f"A interval [{centre - half:.5f}, {centre + half:.5f}], lowest Ritz {bottom:.6f};"
      f" dense [{low:.6f}, {high:.6f}]; holds: {centre - half < low and centre + half > high}",
      flush=True)

N = 40
n = np.arange(N)


def cheb(e):
    x = (np.asarray(e) - centre) / half
    return np.cos(n[None, :] * np.arccos(np.clip(x, -1, 1))[:, None])


# --- B: exact DOS moments against the dense spectrum ------------------------
exact = kdos.kpm_moments((h,), weights, centre, half, N, trace="exact", k_batch=None)[0, 0]
reference = sum(w * cheb(d[0]).sum(axis=0) for w, d in zip(weights, dense))
print(stamp(), f"B exact DOS moments vs dense: {np.max(np.abs(exact - reference)):.2e}"
      f" of mu_0 = {reference[0]:.3f}", flush=True)

# the arm: the up sphere's mask on both halves of the doubled vector
import defuqumat.kpm.moments as kmom  # noqa: E402

true_live_mask = kmom.live_mask


def wrong_live_mask(hamiltonian):
    if getattr(hamiltonian, "spiral", False):
        up = hamiltonian.mask[: hamiltonian.nk]
        return jnp.concatenate([up, up], axis=-1)
    return true_live_mask(hamiltonian)


kmom.live_mask = wrong_live_mask
kdos.live_mask = wrong_live_mask
jax.clear_caches()  # chebyshev_moments is jitted: a cached trace would not call the mutant
try:
    arm = kdos.kpm_moments((h,), weights, centre, half, N, trace="exact", k_batch=None)[0, 0]
    print(stamp(), f"B arm (up mask on both halves): {np.max(np.abs(arm - reference)):.2e}",
          flush=True)
except Exception as exc:  # noqa: BLE001
    print(stamp(), "B arm raised", type(exc).__name__, str(exc)[:200], flush=True)
finally:
    kmom.live_mask = true_live_mask
    kdos.live_mask = true_live_mask
jax.clear_caches()

# --- C: the k chunk ---------------------------------------------------------
chunked = kdos.kpm_moments((h,), weights, centre, half, N, trace="exact", k_batch=1)[0, 0]
print(stamp(), f"C k_batch=1 vs whole axis: {np.max(np.abs(chunked - exact)):.2e}", flush=True)

# --- D: the stochastic DOS with the variate ---------------------------------
try:
    t = time.time()
    res = kdos.run_kpm_dos(calc.system, calc.pseudos, density, calculation=calc,
                           fermi_energy=float(centre - half + 0.3 * half), n_moments=N,
                           n_random=4, control_variate="auto")
    print(stamp(), f"D run_kpm_dos ran ({time.time() - t:.1f}s): mu_0 samples",
          np.round(res.samples[0, :, 0], 6).tolist(), "against sum_k w n_live",
          float((weights * mask.sum(axis=1)).sum()), "exact", reference[0], flush=True)
except Exception as exc:  # noqa: BLE001
    print(stamp(), "D run_kpm_dos raised", type(exc).__name__, str(exc)[:300], flush=True)

# --- E: the PDOS moments and the cross moment by doubling -------------------
orbitals = np.asarray(atomic_orbitals(calc))  # (nk, 2 npwx, natw)
channels = calculation_channels(calc)
print(stamp(), "E orbitals", orbitals.shape, "channels", len(channels), flush=True)
pd_ref = np.zeros((len(channels), N))
cross_ref = {}
for (e, v, live), w, ik in zip(dense, weights, range(nk)):
    full = np.zeros((h.ndim, v.shape[1]), complex)
    full[live] = v
    proj = np.conj(orbitals[ik]).T @ full  # <phi|psi>
    pd_ref += w * (np.abs(proj) ** 2) @ cheb(e)
    for a, c in enumerate(channels):
        if c.s_z > 0:
            b = next(j for j, d in enumerate(channels)
                     if d.atom == c.atom and (d.wfc, d.l, d.m) == (c.wfc, c.l, c.m) and d.s_z < 0)
            cross_ref[(a, b)] = cross_ref.get((a, b), 0) + w * (np.conj(proj[a]) * proj[b]) @ cheb(e)
try:
    from defuqumat.kpm.traces import run_kpm_pdos

    t = time.time()
    kp = run_kpm_pdos(calc.system, calc.pseudos, density, calculation=calc, n_moments=N,
                      fermi_energy=float(centre))
    got = kp.moments[0]
    # the trace's own interval differs from A's (Lanczos seed 0 on both: same)
    print(stamp(), f"E run_kpm_pdos ran ({time.time() - t:.1f}s), interval"
          f" [{kp.centre - kp.half_width:.5f}, {kp.centre + kp.half_width:.5f}];"
          f" moments vs dense: {np.max(np.abs(got - pd_ref)):.2e} of max mu_0"
          f" {pd_ref[:, 0].max():.4f}", flush=True)
except Exception as exc:  # noqa: BLE001
    print(stamp(), "E run_kpm_pdos raised", type(exc).__name__, str(exc)[:300], flush=True)

# the arm: the orbitals not spliced, both halves from row ik (the sphere of k + q/2)
from defuqumat.projwfc.projections import build_atomic_projectors  # noqa: E402

whole = np.asarray(build_atomic_projectors(
    calc.pseudos, calc.system.structure, calc.system.cell, calc.basis.smooth,
    calc.basis.planewaves, calc.basis_kpoints, calc._spinor_overlap, kind="ortho-atomic",
    noncolin=True, spinor_basis="updown"))  # (2 nk, 2 npwx, natw)
unspliced = whole[:nk]
arm = np.zeros_like(pd_ref)
for (e, v, live), w, ik in zip(dense, weights, range(nk)):
    full = np.zeros((h.ndim, v.shape[1]), complex)
    full[live] = v
    arm += w * (np.abs(np.conj(unspliced[ik]).T @ full) ** 2) @ cheb(e)
print(stamp(), f"E arm (orbitals of k + q/2 on both halves): {np.max(np.abs(arm - pd_ref)):.2e}",
      flush=True)

# the cross moment from the two families, on the device recursion of moments.py
for (a, b), ref in list(cross_ref.items())[:2]:
    worst = 0.0
    for ik, w in enumerate(weights):
        live = mask[ik]

        def apply(vec, ik=ik, live=live):
            out = (h.apply(vec, ik) - centre * vec) / half
            return jnp.where(live, out, 0.0)

        up = jnp.asarray(orbitals[ik][:, a])[None]
        dn = jnp.asarray(orbitals[ik][:, b])[None]
        fam_a, fam_b = [up, apply(up)], [dn, apply(dn)]
        for _ in range(N // 2 - 1):
            fam_a.append(2.0 * apply(fam_a[-1]) - fam_a[-2])
            fam_b.append(2.0 * apply(fam_b[-1]) - fam_b[-2])
        c0 = complex(jnp.vdot(fam_b[0], fam_a[0]))
        c1 = complex(jnp.vdot(fam_b[1], fam_a[0]))
        got = np.zeros(N, complex)
        got[0], got[1] = c0, c1
        for k in range(1, N // 2):
            got[2 * k] = 2 * complex(jnp.vdot(fam_b[k], fam_a[k])) - c0
            if 2 * k + 1 < N:
                got[2 * k + 1] = 2 * complex(jnp.vdot(fam_b[k + 1], fam_a[k])) - c1
        if ik == 0:
            total = w * got
        else:
            total = total + w * got
    print(stamp(), f"E cross <phi_dn|T_n|phi_up> by doubling, columns {a},{b}:"
          f" {np.max(np.abs(total - ref)):.2e} of max |c| {np.max(np.abs(ref)):.3e}",
          flush=True)

# --- F: the spin-resolved trace on the doubled vector -----------------------
raw = np.asarray(spin_moments(h, centre, half, jax.random.PRNGKey(0), N, 1,
                              kind="exact"))  # (nk, 3, R, N)
pauli = np.einsum("k,kirn->in", weights, raw)
sz_ref = np.zeros(N)
for (e, v, live), w in zip(dense, weights):
    full = np.zeros((h.ndim, v.shape[1]), complex)
    full[live] = v
    sz = np.sum(np.abs(full[:npwx]) ** 2, axis=0) - np.sum(np.abs(full[npwx:]) ** 2, axis=0)
    sz_ref += w * sz @ cheb(e)
print(stamp(), f"F pauli on the doubled vector: s_x moments max {np.max(np.abs(pauli[0])):.3e},"
      f" s_y {np.max(np.abs(pauli[1])):.3e} (laboratory value exactly 0);"
      f" s_z vs dense {np.max(np.abs(pauli[2] - sz_ref)):.2e} of {np.max(np.abs(sz_ref)):.3e}",
      flush=True)

# --- G: the LDOS, the unfolding and the conductivity ------------------------
from defuqumat.kpm.traces import run_kpm_ldos, run_kpm_unfolded  # noqa: E402
from defuqumat.kpm.conductivity import run_kpm_conductivity  # noqa: E402

for label, call in [
    ("ldos", lambda: run_kpm_ldos(calc.system, calc.pseudos, density, [(0.1, 0.2, 0.3)],
                                  calculation=calc, n_moments=N)),
    ("unfolded", lambda: run_kpm_unfolded(calc.system, calc.pseudos, density,
                                          np.asarray(calc.system.cell.at), [(0, 0, 0.1)],
                                          calculation=calc, n_moments=N)),
    ("conductivity", lambda: run_kpm_conductivity(calc.system, calc.pseudos, density,
                                                  calculation=calc, n_moments=N, n_random=1,
                                                  fermi_energy=float(centre),
                                                  control_variate=False)),
]:
    try:
        out = call()
        print(stamp(), f"G {label} RAN, shape", getattr(out, "ldos", getattr(out, "spectral", None)).shape
              if hasattr(out, "ldos") or hasattr(out, "spectral") else type(out).__name__,
              flush=True)
    except Exception as exc:  # noqa: BLE001
        print(stamp(), f"G {label} raised", type(exc).__name__, str(exc)[:300], flush=True)
print(stamp(), "DONE", flush=True)
