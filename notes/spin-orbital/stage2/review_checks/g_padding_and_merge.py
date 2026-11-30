"""Review check G: small things no fast test exercises. No SCF.

1. A setup with two manifolds of different width (a p shell beside a d shell, ldmx = 5):
   the rows are padded, the potential is zero in the padding, the group guard runs.
2. The merge of orbital_constraint_entries ignores the channel, build_constraints does not.
3. The 'sum' channel: the row, the read-out and the potential agree.

    PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage2/review_checks/g_padding_and_merge.py
"""
from types import SimpleNamespace

import numpy as np
import jax
import jax.numpy as jnp

import defuqumat
print("defuqumat from", defuqumat.__file__)

from defuqumat.hubbard.ftm import (build_constraints, collinear_constraint_energy,
                                   measured_moments, orbital_constraint_entries,
                                   orbital_constraint_records)

rng = np.random.default_rng(2)
setup = SimpleNamespace(types=[0, 1], atoms=[0, 1], noncolin=False, nslot=2, ldmx=5, ldims=(3, 5),
                        species=[SimpleNamespace(l=1, n=2), SimpleNamespace(l=2, n=3)])
a3, b3 = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
a5, b5 = np.array([0, 1.0, 0, 0, 0]), np.array([0, 0, 1.0, 0, 0])
entries = ((0, 1, tuple(a3), tuple(b3), 0.4, 0.7, None), (1, "sum", tuple(a5), tuple(b5), 1.1, 0.3, 0.5))
card = [("P", 2, 1, 2, 0, 2, 0, 0.2)]
c = build_constraints(setup, card, 1.5, ["P", "D"], orbital=entries, nspin=2)
print("rows:", c.labels, "slots", c.slot, "gamma", c.gamma.shape)
ns = rng.normal(size=(2, 2, 5, 5)); ns = 0.5 * (ns + np.swapaxes(ns, -1, -2))
ns[:, 0, 3:, :] = 0.0; ns[:, 0, :, 3:] = 0.0                      # the padding of the p slot
g = np.asarray(jax.grad(collinear_constraint_energy)(jnp.asarray(ns), c))
print("1. potential in the padding of the short slot:", np.abs(g[:, 0, 3:, :]).max(), np.abs(g[:, 0, :, 3:]).max(),
      "; symmetric:", np.abs(g - np.swapaxes(g, -1, -2)).max())
junk = ns.copy(); junk[:, 0, 3:, 3:] = 7.0                        # a value in the padding must not be read
print("   energy with junk in the padding - without:",
      float(collinear_constraint_energy(jnp.asarray(junk), c)) - float(collinear_constraint_energy(jnp.asarray(ns), c)))
records = orbital_constraint_records(ns, c)
m = measured_moments(ns, c)
print("   rows measured:", np.round(m, 6), "; records tau_perp:", [round(r.tau_perp, 6) for r in records],
      "tau_par of the 'sum' row:", round(records[1].tau_par, 6))
print("3. 'sum': record against the rows:", abs(m[2] - records[1].tau_perp), abs(m[3] - records[1].tau_par),
      "; penalty energies:", sum(r.penalty_energy for r in records)
      + 0.5 * 1.5 * (m[0] / c.scale[0] - c.target[0]) ** 2,
      float(collinear_constraint_energy(jnp.asarray(ns), c)))
print("   potential of the 'sum' row equal in both channels:", np.abs(g[0, 1] - g[1, 1]).max())

print("2. the merge and the channel")
calc = SimpleNamespace(hubbard=setup, nspin=2,
                       starting_ns=lambda: np.stack([np.eye(5)[None].repeat(2, 0), 0.2 * np.eye(5)[None].repeat(2, 0)]))
basis = SimpleNamespace(doublet_vectors=lambda atom, doublet: np.column_stack([a5, b5]))
first = orbital_constraint_entries(calc, basis, {1: (0, 0.1)}, channel=0)
second = orbital_constraint_entries(calc, basis, {1: (0, 0.2)}, channel=1, existing=first)
print("   channel 0 then channel 1 on one doublet:", [(e[0], e[1], e[4]) for e in second],
      "(build_constraints would hold both; the merge dropped the first)")
both = first + orbital_constraint_entries(calc, basis, {1: (0, 0.2)}, channel=1)
print("   build_constraints on the two channels given by hand:",
      build_constraints(setup, (), 1.0, [], orbital=both, nspin=2).labels)
odd = orbital_constraint_entries(calc, basis, {1: (0, 0.1)}, channel=np.int64(1))
print("   channel = np.int64(1) is stored as", type(odd[0][1]).__name__,
      "; channel = True is accepted:", orbital_constraint_entries(calc, basis, {1: (0, 0.1)}, channel=True)[0][1])
