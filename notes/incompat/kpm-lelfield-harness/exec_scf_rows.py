"""P207 executor harness: the rows at an SCF, through the entry points as a user calls them.

Usage: exec_scf_rows.py <worktree> <cell> <conv_thr> [charges N ...]

  h2c     tests/data/qe/h2-dimer-chain-lelfield.in (nspin = 1, 12 Ry)
  h2c-s2  the same at nspin = 2, tot_magnetization = 0, a starting moment
  h4      tests/data/qe/h-chain-90deg-lelfield.in at 8 Ry, startingwfc/pot 'file' dropped:
          the spinor chain of I85, which at 8 Ry converges nonmagnetic (absolute moment 1.6e-4)
  h4-12   the same at 12 Ry, which converges magnetized (absolute moment 3.71 bohr magnetons)

At the lifted commit, no patch on the route. The Hamiltonians are those of
``kpm_setup(..., result=result)``, which attaches ``H_E`` rebuilt from the result.

  V10  the lowest nocc dense eigenvalues of H + T' at result.density against the SCF's
       occupied eigenvalues, per channel; arm: no term. (The logs before 2026-11-30 13:00
       took all nbnd bands; the occupied ones are the rows that see the term.)
  V12  |T' + (Q H P + P H Q)| elementwise, P the projector on the SCF's occupied rows,
       H the dense fixed-density matrix with no h.berry; of max |T'| (the no-term arm).
  DOS  (h2c, h2c-s2) get_kpm_dos(trace="exact", N=40) against the dense moments of
       P H P + Q H Q on the route's interval; arms: no term, the other sign.
  S1   (with "charges N"): get_kpm_pdos(n_moments=N).charges_at(mid-gap) against the Löwdin
       charges of get_pdos(); the arm (no H_E) is the same call with with_berry_terms
       replaced by the identity, labelled as an arm.
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

root = common.setup(sys.argv[1])
cell = sys.argv[2]
conv_thr = float(sys.argv[3])
charges_n = [int(x) for x in sys.argv[5:]] if len(sys.argv) > 4 and sys.argv[4] == "charges" else []

import defuqumat.kpm.dos as kdos  # noqa: E402
from defuqumat import Calculator  # noqa: E402
from defuqumat.kpm.moments import live_mask  # noqa: E402
from defuqumat.workflows.nscf import fixed_density_hamiltonians  # noqa: E402

CELLS = {
    "h2c": ("h2-dimer-chain-lelfield.in", ()),
    "h2c-s2": ("h2-dimer-chain-lelfield.in",
               (("nosym = .true.", "nosym = .true.\n    nspin = 2, tot_magnetization = 0,"
                 " starting_magnetization(1) = 0.5"),)),
    "h4": ("h-chain-90deg-lelfield.in",
           (("ecutwfc = 25.0", "ecutwfc = 8.0"),
            (", startingwfc = 'file', startingpot = 'file'", ""))),
    "h4-12": ("h-chain-90deg-lelfield.in",
              (("ecutwfc = 25.0", "ecutwfc = 12.0"),
               (", startingwfc = 'file', startingpot = 'file'", ""))),
}
name, swaps = CELLS[cell]
text = common.text_of(root, name, swaps)
calculator = Calculator.from_text(text, pseudo_dir=str(root / "tests" / "data" / "pseudo"),
                                  conv_thr=conv_thr)
t0 = time.time()
result = calculator.get_scf()
calc = calculator.calculation
system = calc.system
print(common.stamp(), f"{cell} SCF at conv_thr {conv_thr:g}: {time.time() - t0:.1f} s, "
      f"converged {result.converged}, nk {system.kpoints.nk}, nspin {system.nspin}, "
      f"npol {system.npol}, nocc {calc.berry_field.nocc}", flush=True)
if system.nspin == 4:
    m = np.asarray(result.density)
    dv = float(system.cell.volume) / m[0].size
    print(common.stamp(), "moment per cell (x, y, z) and absolute moment, bohr magnetons:",
          [round(float(m[i].sum() * dv), 6) for i in range(1, m.shape[0])],
          round(float(np.linalg.norm(m[1:], axis=0).sum() * dv), 6), flush=True)

_, attached, _ = kdos.kpm_setup(system, calculator.pseudos, result.density, calculation=calc,
                                trace="dos", result=result)
bare = fixed_density_hamiltonians(calc, result.density)
eigenvalues = np.asarray(result.eigenvalues_by_spin)
states = np.asarray(result.wavefunctions)
nk = system.kpoints.nk
nbnd = eigenvalues.shape[-1]
blocks = []
for s, (h, hb) in enumerate(zip(bare, attached)):
    nocc = calc.berry_field.occupied(s)
    mask = np.asarray(live_mask(h))
    v10, v10_arm, v12, scale = 0.0, 0.0, 0.0, 0.0
    per_k = []
    for ik in range(nk):
        live = mask[ik]
        m = np.asarray(h.matrix(ik))[np.ix_(live, live)]
        t = np.asarray(hb.berry.matrix(ik))[np.ix_(live, live)]
        psi = states[s, ik, :nocc][:, live].T
        p = psi @ psi.conj().T
        q = np.eye(p.shape[0]) - p
        coupling = q @ m @ p + p @ m @ q
        # V10 on the occupied bands: the top computed band carries the eigensolver's loose
        # empty-band threshold (1.1e-4 Ry on the spiral, with and without the term, the
        # Fable read of P207), which no term moves
        e_with = np.linalg.eigvalsh(m + t)[:nocc]
        e_without = np.linalg.eigvalsh(m)[:nocc]
        v10 = max(v10, float(np.abs(e_with - eigenvalues[s, ik, :nocc]).max()))
        v10_arm = max(v10_arm, float(np.abs(e_without - eigenvalues[s, ik, :nocc]).max()))
        v12 = max(v12, float(np.abs(t + coupling).max()))
        scale = max(scale, float(np.abs(t).max()))
        per_k.append((live, m, coupling))
    blocks.append(per_k)
    print(common.stamp(), f"channel {s}: V10 (occupied) dense H + T' vs SCF eigenvalues {v10:.3e} Ry "
          f"(no term {v10_arm:.3e}); V12 |T' + QHP + PHQ| {v12:.3e} of max |T'| {scale:.3e}",
          flush=True)

if not cell.startswith("h4"):
    t0 = time.time()
    out = calculator.get_kpm_dos(trace="exact", n_moments=40, control_variate=False)
    print(common.stamp(), f"get_kpm_dos exact N=40: {time.time() - t0:.1f} s", flush=True)
    weights = np.asarray(system.kpoints.weights)
    for s in range(len(bare)):
        moments = {}
        for kind in ("fixed point", "no term", "other sign"):
            total = np.zeros(40)
            for ik, (live, m, coupling) in enumerate(blocks[s]):
                matrix = {"fixed point": m - coupling, "no term": m,
                          "other sign": m + coupling}[kind]
                total += weights[ik] * common.chebyshev(np.linalg.eigvalsh(matrix), out.centre,
                                                        out.half_width, 40).sum(axis=0)
            moments[kind] = total
        ref = moments["fixed point"]
        print(common.stamp(), f"channel {s}: DOS vs PHP + QHQ "
              f"{np.abs(out.samples[s, 0] - ref).max():.3e} of {np.abs(ref).max():.4g}; "
              f"no term {np.abs(moments['no term'] - ref).max():.3e}; other sign "
              f"{np.abs(moments['other sign'] - ref).max():.3e}", flush=True)

if charges_n:
    e = eigenvalues[0]
    mid = 0.5 * (e[:, 0].max() + e[:, 1].min())
    lowdin = np.asarray(calculator.get_pdos().charges.charges)[:, 0]
    print(common.stamp(), f"mid-gap {mid:.5f} Ry; Löwdin s charges {lowdin.tolist()}",
          flush=True)
    original = kdos.with_berry_terms
    for n in charges_n:
        t0 = time.time()
        q = np.asarray(calculator.get_kpm_pdos(n_moments=n).charges_at(mid))[0]
        took = time.time() - t0
        kdos.with_berry_terms = lambda c, hs, r: hs  # the arm only
        q0 = np.asarray(calculator.get_kpm_pdos(n_moments=n).charges_at(mid))[0]
        kdos.with_berry_terms = original
        print(common.stamp(), f"S1 N = {n} ({took:.1f} s): KPM {q.tolist()} |minus Löwdin| "
              f"{np.abs(q - lowdin).max():.3e}; arm no H_E |minus Löwdin| "
              f"{np.abs(q0 - lowdin).max():.3e}; split Löwdin {lowdin[0] - lowdin[1]:.4e}, "
              f"KPM {q[0] - q[1]:.4e}, arm {q0[0] - q0[1]:.4e}", flush=True)
print(common.stamp(), "done", flush=True)
