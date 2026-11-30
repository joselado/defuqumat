"""P207 probe 6: the spiral's per-component gather, the arm of the spiral rows. No SCF, no KPM.

Usage: probe_spiral_rows.py <worktree>

hsp (h-chain-spiral-lelfield.in at 8 Ry), the starting density, the dense states of H. The
hand-built H_E with each component gathered on its own rows (up on ``ik``, down on ``nk + ik``)
against ``berry.matrix``, and the I85 control: both components gathered on the up rows, which is
what ``BerryFieldSetup.build`` did before I85. Dense DOS moments of H + H_E for each, on one
interval; this is the arm the KPM identity of a lelfield spiral must be able to see.
"""
import sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__file__))
import common  # noqa: E402

root = common.setup(sys.argv[1])
import jax.numpy as jnp  # noqa: E402

from defuqumat.workflows.nscf import fixed_density_hamiltonians  # noqa: E402

text = common.text_of(root, "h-chain-spiral-lelfield.in", (("ecutwfc = 25.0", "ecutwfc = 8.0"),))
calc, system, _ = common.calculation_of(root, text)
field = calc.berry_field
nk = system.kpoints.nk
weights = np.asarray(system.kpoints.weights)
(h,) = fixed_density_hamiltonians(calc, calc.starting_density())
blocks0 = common.dense_blocks(h, nk)
u0, _ = common.dense_states(blocks0, 4, h.ndim)
term = field.term(jnp.asarray(u0), 0, calc)
occ = np.asarray(u0[0, :, :field.occupied()])
own = common.hand_term(calc, occ)
wrong = common.hand_term(calc, occ, up_rows_only=True)
for label, hand in (("own rows", own), ("up rows for both (the I85 control)", wrong)):
    worst = max(np.abs(np.asarray(term.matrix(ik)) - hand[ik]).max() for ik in range(nk))
    print(common.stamp(), f"berry.matrix vs hand H_E, {label}: {worst:.3e}", flush=True)
centre, half, n = 0.0, 1.0, 40
low = min(np.linalg.eigvalsh(m)[0] for m, _, _ in blocks0)
high = max(np.linalg.eigvalsh(m)[-1] for m, _, _ in blocks0)
centre, half = 0.5 * (low + high), 0.55 * (high - low)
ref = common.dense_dos_moments(common.dense_blocks(common.attach(h, term), nk), weights, centre,
                               half, n)
for label, hand in (("own rows", own), ("up rows for both", wrong)):
    blocks = [(m + hm[np.ix_(live, live)], None, live) for (m, _, live), hm in zip(blocks0, hand)]
    common.report(f"dense DOS moments, hand H_E with {label}, vs berry.matrix",
                  common.dense_dos_moments(blocks, weights, centre, half, n), ref)
print(common.stamp(), "done", flush=True)
