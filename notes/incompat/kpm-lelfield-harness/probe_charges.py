"""P207 probe 7: a second reference that shares no machinery with matrix(ik): the KPM charges
of each orbital below the gap against the Löwdin charges of get_pdos() at the same SCF.

Usage: probe_charges.py <worktree> [conv_thr]

h2c at its SCF (the Calculator). ``get_pdos()`` without a grid projects the SCF's own states,
which are eigenstates of H + H_E (probe_scf, S3), so its Löwdin charges carry the field. The
KPM side is ``get_kpm_pdos`` with ``fixed_density_hamiltonians`` patched to attach the term
rebuilt from ``result.wavefunctions`` (what stage 1 does), its ``charges_at(mid-gap)`` at two
moment counts. The arm is ``get_kpm_pdos`` as it is today (no H_E). The two atoms are related
by inversion at zero field, so their charges split only through the field.
"""
import sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__file__))
import common  # noqa: E402

root = common.setup(sys.argv[1])
conv_thr = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-11

import defuqumat.workflows.nscf as nscf  # noqa: E402
from defuqumat import Calculator  # noqa: E402

text = common.text_of(root, "h2-dimer-chain-lelfield.in")
calc = Calculator.from_text(text, pseudo_dir=str(root / "tests" / "data" / "pseudo"),
                            conv_thr=conv_thr)
result = calc.get_scf()
calculation = calc.calculation
field = calculation.berry_field
e = np.asarray(result.eigenvalues)
mid = 0.5 * (e[:, 0].max() + e[:, 1].min())
pdos = calc.get_pdos()
lowdin = np.asarray(pdos.charges.charges)[:, 0]
print(common.stamp(), "conv_thr", conv_thr, "mid-gap", round(float(mid), 5),
      "Löwdin s charges (get_pdos, SCF states)", lowdin.tolist(), "spilling",
      pdos.charges.spilling, flush=True)
import jax.numpy as jnp  # noqa: E402

term = field.term(jnp.asarray(result.wavefunctions), 0, calculation)
original = nscf.fixed_density_hamiltonians


def with_term(c, density, **kw):
    return tuple(common.attach(x, term) for x in original(c, density, **kw))


for n in (1024, 2048, 4096):
    nscf.fixed_density_hamiltonians = with_term
    kpm = calc.get_kpm_pdos(n_moments=n)
    nscf.fixed_density_hamiltonians = original
    today = calc.get_kpm_pdos(n_moments=n)
    q = np.asarray(kpm.charges_at(mid))[0]
    q0 = np.asarray(today.charges_at(mid))[0]
    print(common.stamp(), f"N = {n}, broadening {kpm.broadening:.4f} Ry: KPM with H_E {q.tolist()},"
          f" |minus Löwdin| {np.abs(q - lowdin).max():.3e}; KPM today (no H_E) {q0.tolist()}, "
          f"|minus Löwdin| {np.abs(q0 - lowdin).max():.3e}; split q1 - q2: Löwdin "
          f"{lowdin[0] - lowdin[1]:.4e}, with H_E {q[0] - q[1]:.4e}, without {q0[0] - q0[1]:.4e}",
          flush=True)
print(common.stamp(), "done", flush=True)
