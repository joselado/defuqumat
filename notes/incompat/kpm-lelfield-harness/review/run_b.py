"""P207 review (Fable, 2026-11-30), probe B: the fast end-to-end test the plan lacks, sized.

Usage: run_b.py <worktree>

h2c at its SCF through the Calculator, conv_thr 1e-8 and 1e-11. The reference is
P H P + Q H Q, with H the dense fixed-density matrix (no ``h.berry``) and P the projector
on ``result.wavefunctions``: no code of ``scf/berryfield.py`` on that side. The route side
here is the dense H + T' (the KPM engine meets it to round-off, plan section 3), so each
line is the discrepancy a facade test will read at that conv_thr.

  B1  PDOS and LDOS moments (N = 40) of H + T' against P H P + Q H Q; arms: no term, the
      other sign.
  B2  wall times, each a second call in the process and the first one: the SCF, and today's
      ``get_kpm_dos(trace="exact", n_moments=40)``, ``get_kpm_pdos(n_moments=40)``,
      ``get_kpm_pdos(n_moments=1024)``, ``get_pdos()`` (the same recursions, no term).
"""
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

text = common.text_of(root, "h2-dimer-chain-lelfield.in")
N = 40


def gap(a, b):
    return float(np.abs(np.asarray(a) - np.asarray(b)).max())


def clock(label, call):
    t0 = time.time()
    out = call()
    print(common.stamp(), f"B2 {label}: {time.time() - t0:.1f} s", flush=True)
    return out


for conv_thr in (1e-8, 1e-11):
    c = Calculator.from_text(text, pseudo_dir=str(root / "tests" / "data" / "pseudo"),
                             conv_thr=conv_thr)
    result = clock(f"SCF at conv_thr {conv_thr:g}", c.get_scf)
    cn = c.calculation
    system = cn.system
    nk = system.kpoints.nk
    weights = np.asarray(system.kpoints.weights)
    nocc = cn.berry_field.occupied()
    (hs,) = nscf.fixed_density_hamiltonians(cn, result.density)
    wf = np.asarray(result.wavefunctions)
    tp = cn.berry_field.term(jnp.asarray(wf), 0, cn)
    b0 = common.dense_blocks(hs, nk)
    orbitals = np.asarray(atomic_orbitals(cn))
    vectors = np.asarray(point_vectors(hs, np.asarray(system.kpoints.crystal(system.cell)),
                                       np.array([[0.1, 0.2, 0.3]]),
                                       float(system.cell.volume)))
    cs, hf, _ = spectral_interval((common.attach(hs, tp),), k_batch=None)
    hf = 1.05 * hf

    def moments(kind):
        pd = np.zeros((orbitals.shape[2], N))
        ld = np.zeros(N)
        for ik, (m0, _, live) in enumerate(b0):
            t = np.asarray(tp.matrix(ik))[np.ix_(live, live)]
            psi = wf[0, ik, :nocc][:, live].T
            p = psi @ psi.conj().T
            q = np.eye(p.shape[0]) - p
            m = {"H + T'": m0 + t, "PHP + QHQ": p @ m0 @ p + q @ m0 @ q, "no term": m0,
                 "the other sign": m0 - t}[kind]
            w, v = np.linalg.eigh(m)
            ch = common.chebyshev(w, cs, hf, N)
            pd += weights[ik] * (np.abs(orbitals[ik][live].conj().T @ v) ** 2) @ ch
            ld += weights[ik] * ((np.abs(vectors[ik][:, live].conj() @ v) ** 2) @ ch).sum(axis=0)
        return pd, ld

    route = moments("H + T'")
    line = f"B1 conv_thr {conv_thr:g}: scales PDOS {np.abs(route[0]).max():.3g} LDOS " \
           f"{np.abs(route[1]).max():.3g}"
    for kind in ("PHP + QHQ", "no term", "the other sign"):
        other = moments(kind)
        line += f"; [{kind}] PDOS {gap(other[0], route[0]):.3e} LDOS {gap(other[1], route[1]):.3e}"
    print(common.stamp(), line, flush=True)
    if conv_thr == 1e-8:
        for label, call in (
                ("get_kpm_dos exact N=40, first call", lambda: c.get_kpm_dos(
                    trace="exact", n_moments=N, control_variate=False)),
                ("get_kpm_dos exact N=40, second call", lambda: c.get_kpm_dos(
                    trace="exact", n_moments=N, control_variate=False)),
                ("get_kpm_pdos N=40, first call", lambda: c.get_kpm_pdos(n_moments=N)),
                ("get_kpm_pdos N=1024", lambda: c.get_kpm_pdos(n_moments=1024)),
                ("get_kpm_ldos N=40", lambda: c.get_kpm_ldos([[0.1, 0.2, 0.3]], n_moments=N)),
                ("get_pdos", c.get_pdos)):
            clock(label, call)
print(common.stamp(), "done", flush=True)
