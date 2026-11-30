"""P207 review (Fable, 2026-11-30), probe A: what the fast-test references can and cannot see.

Usage: run_a.py <worktree>

h2c (``../h2-dimer-chain-lelfield.in``), one Python, no change under ``defuqumat/``.

  R1  the stand-in states of the plan's fast tests are dense eigenvectors of H, an invariant
      subspace. Then H_E has only occupied-empty blocks and (P - Q)(H + T)(P - Q) = H - T, so
      the exact DOS moments cannot see the sign or the phase of the term, at any order.
      Measured: dense DOS moments of H - T, of H + T_phi (a -> i a) against H + T; the same
      arms on the PDOS and the LDOS moments.
  R2  stand-in states rotated out of the eigenbasis (occupied band mixed with the first
      empty one, angle 0.3): the DOS arm "H_E dropped" at E and 2E (its order), and the sign
      arm.
  R3  at the SCF (conv_thr 1e-8 and 1e-11): H + T' = P H P + Q H Q, with P the projector on
      result.wavefunctions and H the fixed-density dense matrix; no berryfield code on the
      reference side. Elementwise, and in the DOS moments; arms: no term, the term with the
      other sign.
  R4  wfc_store = 'stream': the type of result.wavefunctions, whether term() takes it, and
      host_term against it.
"""
import dataclasses
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common  # noqa: E402

root = common.setup(sys.argv[1])

import jax.numpy as jnp  # noqa: E402

import defuqumat.workflows.nscf as nscf  # noqa: E402
from defuqumat import Calculator  # noqa: E402
from defuqumat.kpm.bounds import spectral_interval  # noqa: E402
from defuqumat.kpm.traces import point_vectors  # noqa: E402
from defuqumat.projwfc.projections import atomic_orbitals  # noqa: E402
from defuqumat.scf.berryfield import BerryTerm  # noqa: E402

text = common.text_of(root, "h2-dimer-chain-lelfield.in")
calc, system, pseudos = common.calculation_of(root, text)
field = calc.berry_field
nk = system.kpoints.nk
weights = np.asarray(system.kpoints.weights)
nocc = field.occupied()
N = 40


def moments_of(blocks, centre, half, orbitals=None, vectors=None):
    """Dense DOS moments, and PDOS / LDOS moments when start vectors are given."""
    dos = np.zeros(N)
    pd = None if orbitals is None else np.zeros((orbitals.shape[2], N))
    ld = None if vectors is None else np.zeros(N)
    for ik, (m, _, live) in enumerate(blocks):
        w, v = np.linalg.eigh(m)
        t = common.chebyshev(w, centre, half, N)
        dos += weights[ik] * t.sum(axis=0)
        if orbitals is not None:
            pd += weights[ik] * (np.abs(orbitals[ik][live].conj().T @ v) ** 2) @ t
        if vectors is not None:
            ld += weights[ik] * ((np.abs(vectors[ik][:, live].conj() @ v) ** 2) @ t).sum(axis=0)
    return dos, pd, ld


def blocks_with(blocks0, mats, scale=1.0):
    return [(m0 + scale * np.asarray(t)[np.ix_(live, live)], None, live)
            for (m0, _, live), t in zip(blocks0, mats)]


def gap(a, b):
    return float(np.abs(np.asarray(a) - np.asarray(b)).max())


# --- R1, R2: the starting density, dense states ---------------------------------------
density = calc.starting_density()
(h,) = nscf.fixed_density_hamiltonians(calc, density)
ndim = h.ndim
blocks0 = common.dense_blocks(h, nk)
u0, e0 = common.dense_states(blocks0, 4, ndim)
orbitals = np.asarray(atomic_orbitals(calc))
vectors = np.asarray(point_vectors(h, np.asarray(system.kpoints.crystal(system.cell)),
                                   np.array([[0.1, 0.2, 0.3]]), float(system.cell.volume)))
term = field.term(jnp.asarray(u0), 0, calc)
mats = [np.asarray(term.matrix(ik)) for ik in range(nk)]
phased = BerryTerm(u=term.u, a=1j * term.a)
mats_phase = [np.asarray(phased.matrix(ik)) for ik in range(nk)]
centre, half, _ = spectral_interval((common.attach(h, term),), k_batch=None)
half = 1.05 * half
ref = moments_of(blocks_with(blocks0, mats), centre, half, orbitals, vectors)
arms = {
    "H_E dropped": moments_of(blocks0, centre, half, orbitals, vectors),
    "the sign of H_E": moments_of(blocks_with(blocks0, mats, -1.0), centre, half, orbitals,
                                  vectors),
    "a -> i a": moments_of(blocks_with(blocks0, mats_phase), centre, half, orbitals, vectors),
}
print(common.stamp(), "R1 eigenstate stand-in, scales: DOS", f"{np.abs(ref[0]).max():.4g}",
      "PDOS", f"{np.abs(ref[1]).max():.4g}", "LDOS", f"{np.abs(ref[2]).max():.4g}", flush=True)
for name, arm in arms.items():
    print(common.stamp(), f"R1 arm [{name}]: DOS {gap(arm[0], ref[0]):.3e}, PDOS "
          f"{gap(arm[1], ref[1]):.3e}, LDOS {gap(arm[2], ref[2]):.3e}", flush=True)

theta = 0.3
u_rot = np.array(u0[:, :, :nocc])
u_rot[0, :, 0] = np.cos(theta) * u0[0, :, 0] + np.sin(theta) * u0[0, :, 1]
term_r = field.term(jnp.asarray(u_rot), 0, calc)
mats_r = [np.asarray(term_r.matrix(ik)) for ik in range(nk)]
field2 = dataclasses.replace(field, efield=2.0 * field.efield)
mats_r2 = [np.asarray(field2.term(jnp.asarray(u_rot), 0, calc).matrix(ik)) for ik in range(nk)]
ref_r = moments_of(blocks_with(blocks0, mats_r), centre, half, orbitals, vectors)
drop = arms["H_E dropped"]
twice = moments_of(blocks_with(blocks0, mats_r2), centre, half, orbitals, vectors)
minus = moments_of(blocks_with(blocks0, mats_r, -1.0), centre, half, orbitals, vectors)
print(common.stamp(), f"R2 rotated stand-in (theta {theta}): max |T| "
      f"{max(np.abs(m).max() for m in mats_r):.3e}; DOS arm dropped {gap(drop[0], ref_r[0]):.3e} "
      f"(n = 0, 1, 2: {abs(drop[0][0] - ref_r[0][0]):.1e} {abs(drop[0][1] - ref_r[0][1]):.1e} "
      f"{abs(drop[0][2] - ref_r[0][2]):.1e}), at 2E {gap(drop[0], twice[0]):.3e}, ratio "
      f"{gap(drop[0], twice[0]) / gap(drop[0], ref_r[0]):.3f}; DOS sign arm "
      f"{gap(minus[0], ref_r[0]):.3e}; PDOS sign arm {gap(minus[1], ref_r[1]):.3e}", flush=True)
# the engine on the rotated term: the route still meets the dense matrix
from defuqumat.kpm.dos import kpm_moments  # noqa: E402

route = kpm_moments((common.attach(h, term_r),), weights, centre, half, N, trace="exact",
                    k_batch=None)[0, 0]
print(common.stamp(), f"R2 exact KPM moments with the rotated term vs dense: "
      f"{gap(route, ref_r[0]):.3e} of {np.abs(ref_r[0]).max():.4g}", flush=True)

# --- R3: the SCF fixed point ------------------------------------------------------------
for conv_thr in (1e-8, 1e-11):
    t0 = time.time()
    c = Calculator.from_text(text, pseudo_dir=str(root / "tests" / "data" / "pseudo"),
                             conv_thr=conv_thr)
    result = c.get_scf()
    t_scf = time.time() - t0
    cn = c.calculation
    (hs,) = nscf.fixed_density_hamiltonians(cn, result.density)
    wf = np.asarray(result.wavefunctions)
    tp = cn.berry_field.term(jnp.asarray(wf), 0, cn)
    b0 = common.dense_blocks(hs, nk)
    worst = scale = 0.0
    split = []
    for ik, (m0, _, live) in enumerate(b0):
        psi = wf[0, ik, :nocc][:, live].T  # (nlive, nocc)
        p = psi @ psi.conj().T
        q = np.eye(p.shape[0]) - p
        offdiag = q @ m0 @ p + p @ m0 @ q
        t = np.asarray(tp.matrix(ik))[np.ix_(live, live)]
        worst = max(worst, np.abs(t + offdiag).max())
        scale = max(scale, np.abs(t).max())
        split.append((p @ m0 @ p + q @ m0 @ q, None, live))
    cs, hf, _ = spectral_interval((common.attach(hs, tp),), k_batch=None)
    hf = 1.05 * hf
    mats_s = [np.asarray(tp.matrix(ik)) for ik in range(nk)]
    with_t = moments_of(blocks_with(b0, mats_s), cs, hf)[0]
    print(common.stamp(), f"R3 conv_thr {conv_thr:g} (SCF {t_scf:.0f} s, {result.iterations} "
          f"iterations): |T' + QHP + PHQ| {worst:.3e} of max |T'| {scale:.3e} (no term: "
          f"{scale:.3e}; the other sign: {2 * scale:.3e}); DOS moments of PHP + QHQ vs H + T' "
          f"{gap(moments_of(split, cs, hf)[0], with_t):.3e} of {np.abs(with_t).max():.4g}, no "
          f"term {gap(moments_of(b0, cs, hf)[0], with_t):.3e}, the other sign "
          f"{gap(moments_of(blocks_with(b0, mats_s, -1.0), cs, hf)[0], with_t):.3e}", flush=True)

# --- R4: a streamed store ------------------------------------------------------------------
try:
    c = Calculator.from_text(text, pseudo_dir=str(root / "tests" / "data" / "pseudo"),
                             conv_thr=1e-8, wfc_store="stream", k_batch=1)
    result = c.get_scf()
    wf = result.wavefunctions
    cn = c.calculation
    print(common.stamp(), "R4 wfc_store='stream', k_batch=1: type", type(wf).__name__,
          "is numpy", isinstance(wf, np.ndarray), "shape", wf.shape, flush=True)
    direct = cn.berry_field.term(wf, 0, cn)
    hu, ha = cn.berry_field.host_term(wf, 0)
    print(common.stamp(), f"R4 term(host store) runs; |a(term) - a(host_term)| "
          f"{gap(direct.a, ha):.3e} of {np.abs(ha).max():.3e}, |u - u| {gap(direct.u, hu):.3e}",
          flush=True)
except Exception as error:  # noqa: BLE001
    print(common.stamp(), "R4 raised", type(error).__name__, str(error)[:300], flush=True)
print(common.stamp(), "done", flush=True)
