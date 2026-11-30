"""P207 executor harness, S4: an augmented lelfield run at its SCF, end to end.

Usage: exec_si8.py <worktree> <us|paw> <ecutwfc> <ecutrho> <conv_thr> [N ...]

``tests/data/qe/si8-<kind>-lelfield.in`` (eight Si atoms, two strings of five along z at
(0, 0) and (1/2, 1/2)) at a lower cutoff, through the Calculator, at the lifted commit.

  R    the residual |(H + T') u_n - e_n S u_n| of the SCF's occupied states, T' the term
       ``with_berry_terms`` attaches (rebuilt from the result), H and S dense at the SCF's
       density and becsum; arm: no term.
  Q    get_kpm_pdos(n_moments=N).charges_at(mid-gap) against the Löwdin charges of
       get_pdos(), per atom summed over its orbitals; the arm (no H_E) is the same call with
       with_berry_terms replaced by the identity, labelled as an arm.
  T    D7's timing, single process on this workstation's cores: get_kpm_dos (stochastic,
       defaults, N = 400) with the term (unfolded apply) and with with_berry_terms replaced by
       the identity (the field-free operator, folded), each a second call.
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

root = common.setup(sys.argv[1])
kind, ecut, ecutrho, conv_thr = sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5])
counts = [int(x) for x in sys.argv[6:]]

import defuqumat.kpm.dos as kdos  # noqa: E402
from defuqumat import Calculator  # noqa: E402
from defuqumat.kpm.moments import live_mask  # noqa: E402
from defuqumat.workflows.nscf import fixed_density_hamiltonians  # noqa: E402

text = common.text_of(root, f"si8-{kind}-lelfield.in",
                      (("ecutwfc = 20.0, ecutrho = 160.0",
                        f"ecutwfc = {ecut}, ecutrho = {ecutrho}, nbnd = 20"),))
calculator = Calculator.from_text(text, pseudo_dir=str(root / "tests" / "data" / "pseudo"),
                                  conv_thr=conv_thr)
t0 = time.time()
result = calculator.get_scf()
calc = calculator.calculation
system = calc.system
print(common.stamp(), f"si8-{kind} at {ecut}/{ecutrho} Ry, SCF at conv_thr {conv_thr:g}: "
      f"{time.time() - t0:.1f} s, converged {result.converged}, nk {system.kpoints.nk}, npwx "
      f"{calc.basis.planewaves.npwx}, nocc {calc.berry_field.nocc}", flush=True)
becsum = getattr(result, "becsum", ())
(h,) = fixed_density_hamiltonians(calc, result.density, becsum=becsum)
(attached,) = kdos.with_berry_terms(calc, (h,), result)
states = np.asarray(result.wavefunctions)
e = np.asarray(result.eigenvalues)
nocc = calc.berry_field.occupied()
mask = np.asarray(live_mask(h))
worst, worst0 = 0.0, 0.0
for ik in range(system.kpoints.nk):
    live = mask[ik]
    m = np.asarray(h.matrix(ik))[np.ix_(live, live)]
    s = np.asarray(h.overlap_matrix(ik))[np.ix_(live, live)]
    t = np.asarray(attached.berry.matrix(ik))[np.ix_(live, live)]
    u = states[0, ik, :nocc][:, live].T
    r = (m + t) @ u - (s @ u) * e[ik, :nocc][None]
    r0 = m @ u - (s @ u) * e[ik, :nocc][None]
    worst = max(worst, float(np.abs(r).max()))
    worst0 = max(worst0, float(np.abs(r0).max()))
print(common.stamp(), f"R residual |(H + T') u - e S u| {worst:.3e}; no term {worst0:.3e}",
      flush=True)
mid = 0.5 * (e[:, nocc - 1].max() + e[:, nocc].min())
print(common.stamp(), f"gap {e[:, nocc].min() - e[:, nocc - 1].max():.5f} Ry, mid-gap {mid:.5f}",
      flush=True)
original = kdos.with_berry_terms
if counts:
    pdos = calculator.get_pdos()
    lowdin = np.asarray(pdos.charges.charges).sum(axis=1)
    print(common.stamp(), "Löwdin charge per atom", np.round(lowdin, 6).tolist(), flush=True)
for n in counts:
    t0 = time.time()
    kpm = calculator.get_kpm_pdos(n_moments=n)
    took = time.time() - t0
    per_atom = np.array([sum(q for q, c in zip(kpm.charges_at(mid)[0], kpm.channels)
                             if c.atom == a) for a in range(system.structure.nat)])
    kdos.with_berry_terms = lambda c, hs, r: hs  # the arm only
    bare = calculator.get_kpm_pdos(n_moments=n)
    kdos.with_berry_terms = original
    per_atom0 = np.array([sum(q for q, c in zip(bare.charges_at(mid)[0], bare.channels)
                              if c.atom == a) for a in range(system.structure.nat)])
    print(common.stamp(), f"Q N = {n} ({took:.1f} s, broadening {kpm.broadening:.4f} Ry): "
          f"|KPM - Löwdin| per atom {np.abs(per_atom - lowdin).max():.3e}; arm no H_E "
          f"{np.abs(per_atom0 - lowdin).max():.3e}", flush=True)
for label, swap in (("with the term (unfolded)", original),
                    ("field-free operator (folded)", lambda c, hs, r: hs)):
    kdos.with_berry_terms = swap
    calculator.get_kpm_dos(n_moments=400)
    t0 = time.time()
    calculator.get_kpm_dos(n_moments=400)
    print(common.stamp(), f"T get_kpm_dos N = 400, R = 8, {label}: {time.time() - t0:.1f} s "
          "(second call)", flush=True)
kdos.with_berry_terms = original
print(common.stamp(), "done", flush=True)
