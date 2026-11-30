"""P207 probe 1: the KPM traces of a lelfield run, today and with H_E attached. No SCF.

Usage: probe_route.py <worktree> <cell>      cell in {h2c, h4, hsp, h2c-nc}

  h2c  h2-dimer-chain-lelfield.in (this folder): nspin = 1, field along the chain, 12 Ry
  h4   tests/data/qe/h-chain-90deg-lelfield.in at 8 Ry: a magnetized spinor, field across
  hsp  tests/data/qe/h-chain-spiral-lelfield.in at 8 Ry: the spiral of I85 (q = b3/4), with
       the spiral branch of require_a_kpm_regime bypassed (a shadow calculation whose
       ``spiral`` is False), so that every trace is called as it is

The density is the starting one; the frozen states are the dense eigenvectors of H at that
density (so the term is built from eigenstates of H, which is what makes the H_E-dropped
arm second order in the field, section 2 of the plan). The term is
``calculation.berry_field.term(states, 0, calculation)``, attached with ``eqx.tree_at`` as the
SCF loop attaches it.

  T  today: run_kpm_dos(trace="exact") on the lelfield calculation, against the dense
     spectrum of H alone and of H + H_E (the silent path of OPEN XXXVI.6);
  A  the exact moments of H + H_E against the dense matrix(ik) (which adds berry.matrix);
  B  the second reference: H + H_E with H_E built by hand (common.hand_term), and the hand
     matrix against berry.matrix(ik) element by element;
  C  the arm: H_E dropped, at the field and at twice the field (the ratio says the order);
  D  k_batch = 1 against the whole axis, with the term;
  E  the entry points with fixed_density_hamiltonians patched to attach the term: the DOS
     (exact; stochastic with the variate), the PDOS, the LDOS, and spin_resolved (h4);
  F  conductivity and unfolding: what they raise today.
"""
import dataclasses
import sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__file__))
import common  # noqa: E402

root = common.setup(sys.argv[1])
cell = sys.argv[2] if len(sys.argv) > 2 else "h2c"

import jax.numpy as jnp  # noqa: E402

import defuqumat.kpm.dos as kdos  # noqa: E402
import defuqumat.workflows.nscf as nscf  # noqa: E402
from defuqumat.kpm.bounds import spectral_interval  # noqa: E402
from defuqumat.kpm.traces import point_vectors, run_kpm_ldos, run_kpm_pdos  # noqa: E402
from defuqumat.projwfc.projections import atomic_orbitals  # noqa: E402

CELLS = {
    "h2c": ("h2-dimer-chain-lelfield.in", (), 1),
    "h4": ("h-chain-90deg-lelfield.in",
           (("ecutwfc = 25.0", "ecutwfc = 8.0"),
            (", startingwfc = 'file', startingpot = 'file'", "")), 4),
    "hsp": ("h-chain-spiral-lelfield.in", (("ecutwfc = 25.0", "ecutwfc = 8.0"),), 1),
    # the dimer chain as a magnetized spinor (no spin-orbit coupling): the cheap spinor
    "h2c-nc": ("h2-dimer-chain-lelfield.in",
               (("nosym = .true.", "nosym = .true.\n    noncolin = .true.,"
                 " starting_magnetization(1) = 0.5, angle1(1) = 90.0"),), 2),
}
name, swaps, nocc_expected = CELLS[cell]
text = common.text_of(root, name, swaps)
calc, system, pseudos = common.calculation_of(root, text)
field = calc.berry_field
print(common.stamp(), cell, "nk", system.kpoints.nk, "nspin", system.nspin, "npol", system.npol,
      "efield", field.efield, "nocc", field.occupied(), "fact", field.fact, flush=True)
assert field.active and field.occupied() == nocc_expected
density = calc.starting_density()
(h,) = nscf.fixed_density_hamiltonians(calc, density)
nk, ndim = system.kpoints.nk, h.ndim
weights = np.asarray(system.kpoints.weights)
nbnd = calc.band_count() if hasattr(calc, "band_count") else 8
blocks0 = common.dense_blocks(h, nk)
print(common.stamp(), "npwx", h.npwx, "ndim", ndim, "live", [int(b[2].sum()) for b in blocks0],
      "nkb", h.projectors.nkb, flush=True)
u0, e0 = common.dense_states(blocks0, max(nbnd, field.occupied()), ndim)
print(common.stamp(), "lowest dense levels of H (k=0):", np.round(e0[0, :6], 6).tolist(),
      flush=True)
term = field.term(jnp.asarray(u0), 0, calc)
hb = common.attach(h, term)
blocks_b = common.dense_blocks(hb, nk)
N = 40

# --- T: today ------------------------------------------------------------------
if calc.spiral:
    try:
        kdos.run_kpm_dos(system, pseudos, density, calculation=calc, trace="exact",
                         n_moments=N, control_variate=False)
        print(common.stamp(), "T spiral: run_kpm_dos RUNS today", flush=True)
    except NotImplementedError as error:
        print(common.stamp(), "T spiral: run_kpm_dos refuses today:", str(error)[:160],
              flush=True)
    original_guard = kdos.require_a_kpm_regime

    def bypass(calculation, hamiltonians, trace):
        class Shadow:
            spiral = False
        original_guard(Shadow(), hamiltonians, trace)

    kdos.require_a_kpm_regime = bypass
today = kdos.run_kpm_dos(system, pseudos, density, calculation=calc, trace="exact",
                         n_moments=N, control_variate=False)
c_t, h_t = today.centre, today.half_width
ref_h = common.dense_dos_moments(blocks0, weights, c_t, h_t, N)
ref_hb = common.dense_dos_moments(blocks_b, weights, c_t, h_t, N)
common.report("T run_kpm_dos today vs dense H (no H_E)", today.samples[0, 0], ref_h)
common.report("T run_kpm_dos today vs dense H + H_E", today.samples[0, 0], ref_hb)

# --- A, B, C: the route ----------------------------------------------------------
centre, half, _ = spectral_interval((hb,), k_batch=None)
half = 1.05 * half
route = kdos.kpm_moments((hb,), weights, centre, half, N, trace="exact", k_batch=None)[0, 0]
ref = common.dense_dos_moments(blocks_b, weights, centre, half, N)
hand = common.hand_term(calc, np.asarray(u0[0, :, :field.occupied()]))
blocks_hand = [(m0 + hm[np.ix_(live, live)], None, live)
               for (m0, _, live), hm in zip(blocks0, hand)]
ref_hand = common.dense_dos_moments(blocks_hand, weights, centre, half, N)
field2 = dataclasses.replace(field, efield=2.0 * field.efield)
blocks_2 = common.dense_blocks(common.attach(h, field2.term(jnp.asarray(u0), 0, calc)), nk)
ref_2 = common.dense_dos_moments(blocks_2, weights, centre, half, N)
ref_0 = common.dense_dos_moments(blocks0, weights, centre, half, N)
common.report("A exact moments H + H_E vs dense matrix(ik)", route, ref,
              arms=[("H_E dropped", ref_0)])
common.report("B exact moments H + H_E vs hand-built H_E", route, ref_hand)
worst = 0.0
scale = 0.0
for ik in range(nk):
    live = blocks0[ik][2]
    bm = np.asarray(term.matrix(ik))[np.ix_(live, live)]
    hm = hand[ik][np.ix_(live, live)]
    worst = max(worst, np.abs(bm - hm).max())
    scale = max(scale, np.abs(bm).max())
print(common.stamp(), f"B berry.matrix vs hand H_E: {worst:.3e} of max |H_E| {scale:.4g}",
      flush=True)
arm1 = np.abs(ref_0 - ref)
arm2 = np.abs(ref_0 - ref_2)
print(common.stamp(), "C arm per order at E:", " ".join(f"{x:.2e}" for x in arm1[:8]),
      flush=True)
print(common.stamp(), "C arm per order at 2E:", " ".join(f"{x:.2e}" for x in arm2[:8]),
      flush=True)
print(common.stamp(), f"C arm max at E {arm1.max():.3e}, at 2E {arm2.max():.3e}, ratio "
      f"{arm2.max() / arm1.max():.3f} (4 for second order, 2 for first)", flush=True)
# eigenvalue shift of the occupied levels, with and without the term
shift = max(np.abs(np.linalg.eigvalsh(b[0])[:field.occupied()]
                   - np.linalg.eigvalsh(b0[0])[:field.occupied()]).max()
            for b, b0 in zip(blocks_b, blocks0))
print(common.stamp(), f"C occupied levels H + H_E vs H: {shift:.3e} Ry", flush=True)

# --- D: chunked k axis ---------------------------------------------------------------
chunked = kdos.kpm_moments((hb,), weights, centre, half, N, trace="exact", k_batch=1)[0, 0]
common.report("D k_batch = 1 vs whole axis, with H_E", chunked, route)

# --- E: entry points, fixed_density_hamiltonians patched -------------------------------
original = nscf.fixed_density_hamiltonians


def with_term(calculation, density, **kw):
    hs = original(calculation, density, **kw)
    assert calculation.system.kpoints.nk == nk, "the term is for the SCF's own k-set"
    return tuple(common.attach(x, term) for x in hs)


nscf.fixed_density_hamiltonians = with_term
dos = kdos.run_kpm_dos(system, pseudos, density, calculation=calc, trace="exact",
                       n_moments=N, control_variate=False)
ref_e = common.dense_dos_moments(blocks_b, weights, dos.centre, dos.half_width, N)
common.report("E run_kpm_dos exact, patched", dos.samples[0, 0], ref_e,
              arms=[("H_E dropped", common.dense_dos_moments(blocks0, weights, dos.centre,
                                                               dos.half_width, N))])
sto = kdos.run_kpm_dos(system, pseudos, density, calculation=calc, n_random=4,
                       n_moments=N, control_variate="auto")
print(common.stamp(), "E stochastic + variate, patched: mu_0 per sample",
      np.round(sto.samples[0, :, 0], 3).tolist(), "exact", round(float(ref_e[0]), 3),
      "; mean |mu_n - exact| n=1..5",
      " ".join(f"{x:.2e}" for x in np.abs(sto.samples[0].mean(0)[1:6] - ref_e[1:6])),
      flush=True)

try:
    pdos = run_kpm_pdos(system, pseudos, density, calculation=calc, n_moments=N,
                        spin_axis="z" if calc.spiral else None)
    orbitals = np.asarray(atomic_orbitals(calc))  # (nk, ndim, natw)
    ref_p = np.zeros(pdos.moments.shape[1:])
    ref_p0 = np.zeros_like(ref_p)
    for ik in range(nk):
        for blocks, out in ((blocks_b, ref_p), (blocks0, ref_p0)):
            m, _, live = blocks[ik]
            w, v = np.linalg.eigh(m)
            proj = np.abs(orbitals[ik][live].conj().T @ v) ** 2  # (natw, nlive)
            out += weights[ik] * proj @ common.chebyshev(w, pdos.centre, pdos.half_width, N)
    common.report("E run_kpm_pdos, patched", pdos.moments[0], ref_p,
                  arms=[("H_E dropped", ref_p0)])
except Exception as error:  # noqa: BLE001
    print(common.stamp(), "E run_kpm_pdos raised", type(error).__name__, str(error)[:300],
          flush=True)

try:
    point = np.array([[0.1, 0.2, 0.3]])
    ldos = run_kpm_ldos(system, pseudos, density, point, calculation=calc, n_moments=N)
    kset = calc.basis_kpoints if calc.spiral else system.kpoints
    vec = np.asarray(point_vectors(h, np.asarray(kset.crystal(system.cell)), point,
                                   float(system.cell.volume)))  # (nk, p or 2p, ndim)
    ref_l = np.zeros(N)
    ref_l0 = np.zeros(N)
    for ik in range(nk):
        for blocks, out in ((blocks_b, ref_l), (blocks0, ref_l0)):
            m, _, live = blocks[ik]
            w, v = np.linalg.eigh(m)
            amp = np.abs(vec[ik][:, live].conj() @ v) ** 2  # (p, nlive)
            out += weights[ik] * amp.sum(axis=0) @ common.chebyshev(w, ldos.centre,
                                                                    ldos.half_width, N)
    common.report("E run_kpm_ldos at (0.1, 0.2, 0.3), patched", ldos.moments[0, 0], ref_l,
                  arms=[("H_E dropped", ref_l0)])
except Exception as error:  # noqa: BLE001
    print(common.stamp(), "E run_kpm_ldos raised", type(error).__name__, str(error)[:300],
          flush=True)

if system.npol == 2 and not calc.spiral:
    spin = kdos.run_kpm_dos(system, pseudos, density, calculation=calc, trace="exact",
                            n_moments=N, control_variate=False, spin_resolved=True)
    paulis = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]),
              np.array([[1, 0], [0, -1]])]
    ref_s = np.zeros((3, N))
    ref_s0 = np.zeros((3, N))
    npwx = h.npwx
    for ik in range(nk):
        for blocks, out in ((blocks_b, ref_s), (blocks0, ref_s0)):
            m, _, live = blocks[ik]
            w, v = np.linalg.eigh(m)
            full = np.zeros((ndim, v.shape[1]), dtype=complex)
            full[live] = v
            up, dn = full[:npwx], full[npwx:]
            t = common.chebyshev(w, spin.centre, spin.half_width, N)
            for i, s in enumerate(paulis):
                expect = np.real(np.sum(up.conj() * (s[0, 0] * up + s[0, 1] * dn)
                                        + dn.conj() * (s[1, 0] * up + s[1, 1] * dn), axis=0))
                out[i] += weights[ik] * expect @ t
    common.report("E spin_resolved (x, y, z), patched", spin.spin_moments, ref_s,
                  arms=[("H_E dropped", ref_s0)])
nscf.fixed_density_hamiltonians = original

# --- F: what the conductivity and the unfolding do today --------------------------------
from defuqumat.kpm.conductivity import run_kpm_conductivity  # noqa: E402
from defuqumat.kpm.traces import run_kpm_unfolded  # noqa: E402

for label, call in (
        ("conductivity", lambda: run_kpm_conductivity(system, pseudos, density,
                                                      calculation=calc, n_moments=8)),
        ("unfolded", lambda: run_kpm_unfolded(system, pseudos, density,
                                              np.asarray(system.cell.at), [[0, 0, 0]],
                                              calculation=calc, n_moments=8))):
    try:
        call()
        print(common.stamp(), "F", label, "RUNS today (no H_E)", flush=True)
    except Exception as error:  # noqa: BLE001
        print(common.stamp(), "F", label, "raises", type(error).__name__, str(error)[:240],
              flush=True)
print(common.stamp(), "done", flush=True)
