"""Review check B: the lifted collinear TENSOR_MOMENTS card, row by row. No SCF.

1. Every label of l = 1, 2, 3 through the collinear branch of build_constraints: which
   pass, which are refused, and how much of a passing label the branch drops (the
   imaginary or antisymmetric part of its spin-diagonal blocks).
2. A passing row against the spinor constraint on the embedded ns [n_up, 0, 0, n_down]:
   the value, the read-out tensor_moments, and the potential.
3. Which card rows the full group of FeO lets through require_kept_targets.

    PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage2/review_checks/b_card_rows.py
"""
import os
from collections import Counter
from types import SimpleNamespace

import numpy as np
import jax
import jax.numpy as jnp

import defuqumat
print("defuqumat from", defuqumat.__file__)

from defuqumat.hubbard.ftm import (build_constraints, collinear_constraint_energy,
                                   constraint_energy, measured_moments, require_kept_targets)
from defuqumat.hubbard.occupations import build_ns_symmetry
from defuqumat.hubbard.tensormoments import moment_labels, moment_matrices, tensor_moments
from defuqumat.io.pwin import parse_pw_input
from defuqumat.system.builder import build_system

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
rng = np.random.default_rng(5)


def setup_for(l, noncolin=False, nslot=1):
    w = 2 * l + 1
    return SimpleNamespace(types=[0] * nslot, atoms=list(range(nslot)), noncolin=noncolin,
                           nslot=nslot, ldmx=w, ldims=(w,) * nslot,
                           species=[SimpleNamespace(l=l, n=3)])


print("=== 1. every label through the collinear branch ===")
for l in (1, 2, 3):
    setup = setup_for(l)
    labels = moment_labels(l)
    basis = moment_matrices(l)
    counts = Counter()
    dropped_worst, dropped_label = 0.0, None
    passing = []
    for label, gamma in zip(labels, basis):
        k, p, r, t = label
        try:
            c = build_constraints(setup, [("X", 3, l, k, p, r, t, 0.3)], 1.0, ["X"], nspin=2)
        except NotImplementedError:
            counts["refused: spin-flip blocks"] += 1
            continue
        except ValueError:
            counts["refused: identically zero"] += 1
            continue
        same = np.abs(c.gamma[0, 0] - c.gamma[0, 1]).max() < 1e-12
        opposite = np.abs(c.gamma[0, 0] + c.gamma[0, 1]).max() < 1e-12
        counts["held, up = down" if same else "held, up = -down" if opposite else "held, other"] += 1
        passing.append((k, p, r, t))
        for s in (0, 1):
            block = gamma[s, s]
            lost = max(np.abs(block.imag).max(), np.abs(block.real - block.real.T).max())
            if lost > dropped_worst:
                dropped_worst, dropped_label = lost, (k, p, r, t)
    kinds = sorted({(k, p, r) for k, p, r, t in passing})
    print(f" l = {l}: {len(labels)} labels; {dict(counts)}; passing (k, p, r): {kinds}")
    print(f"        largest part of a passing label that the branch drops: {dropped_worst:.2e} {dropped_label}")

print("\n=== 2. a passing row against the spinor constraint and the read-out ===")
l, w = 2, 5
col, spi = setup_for(l), setup_for(l, noncolin=True)
n_up = rng.normal(size=(w, w)); n_up = 0.5 * (n_up + n_up.T)
n_dn = rng.normal(size=(w, w)); n_dn = 0.5 * (n_dn + n_dn.T)
ns2 = np.stack([n_up, n_dn])[:, None]
ns4 = np.stack([n_up, 0 * n_up, 0 * n_up, n_dn]).astype(complex)[:, None]
read = tensor_moments(ns2, col)[0]
scale = np.sqrt(2.0 * (2 * l + 1))
worst_value = worst_read = worst_grad = 0.0
for (k, p, r, t) in [(0, 0, 0, 0), (0, 1, 1, 0), (2, 0, 2, -2), (2, 0, 2, 0), (2, 0, 2, 1),
                     (4, 0, 4, 0), (4, 0, 4, 3)]:
    entry = [("X", 3, l, k, p, r, t, 0.37)]
    cc = build_constraints(col, entry, 2.0, ["X"], nspin=2)
    cs = build_constraints(spi, entry, 2.0, ["X"], nspin=4)
    m2, m4 = measured_moments(ns2, cc)[0], measured_moments(ns4, cs)[0]
    from defuqumat.hubbard.tensormoments import MomentLabel
    r_out = read[MomentLabel((k, p, r, t))] * scale
    e2 = float(collinear_constraint_energy(jnp.asarray(ns2), cc))
    e4 = float(constraint_energy(jnp.asarray(ns4), cs))
    g2 = np.asarray(jax.grad(collinear_constraint_energy)(jnp.asarray(ns2), cc))
    g4 = np.asarray(jax.grad(constraint_energy)(jnp.asarray(ns4), cs))
    worst_value = max(worst_value, abs(m2 - m4), abs(e2 - e4))
    worst_read = max(worst_read, abs(m2 - r_out))
    worst_grad = max(worst_grad, np.abs(g2[0, 0] - g4[0, 0].real).max(), np.abs(g2[1, 0] - g4[3, 0].real).max(),
                     np.abs(g4[1]).max(), np.abs(g4[2]).max(), np.abs(g4[0].imag).max())
    if (k, p, r, t) == (0, 1, 1, 0):
        print(f"  (0,1,1)_0 on Tr n_up - Tr n_dn = {np.trace(n_up) - np.trace(n_dn):+.4f}: measured {m2:+.5f}; "
              f"-(Tr up - Tr dn) = {-(np.trace(n_up) - np.trace(n_dn)):+.5f} (scale {scale:.4f} applied)")
    if (k, p, r, t) == (0, 0, 0, 0):
        print(f"  (0,0,0)_0: measured {m2:+.5f}; Tr up + Tr dn = {np.trace(n_up) + np.trace(n_dn):+.5f}")
print(f"  collinear against spinor on the embedded ns: value and energy {worst_value:.1e}; "
      f"against tensor_moments x scale {worst_read:.1e}; potential (uu, dd, no flip, real) {worst_grad:.1e}")

print("\n=== 3. which card rows the full group of FeO lets through the guard ===")
feo = build_system(parse_pw_input(open(os.path.join(ROOT, "docs/figures/dft-plus-u_feo/feo.in")).read()))
group = feo.symmetry_group(parent=True)
fsetup = SimpleNamespace(types=[1, 2], atoms=[2, 3], noncolin=False, nslot=2, ldmx=5, ldims=(5, 5),
                         species=[None, SimpleNamespace(l=2, n=3), SimpleNamespace(l=2, n=3)])
names = ["O", "Fe1", "Fe2"]
symmetry = build_ns_symmetry(fsetup, feo.cell, feo.structure, group)
for (k, p, r) in ((0, 0, 0), (0, 1, 1), (2, 0, 2), (4, 0, 4)):
    ts = [0] if (k, p, r) != (2, 0, 2) and (k, p, r) != (4, 0, 4) else range(-r, r + 1)
    for t in ts:
        entry = [("Fe1", 3, 2, k, p, r, t, 0.2)]
        c = build_constraints(fsetup, entry, 1.0, names, nspin=2)
        try:
            require_kept_targets(c, symmetry)
            verdict = "passes"
        except ValueError as error:
            verdict = "refused: " + str(error)[:95]
        print(f"  ({k},{p},{r})_{t:+d} on Fe1 under the 12 operations: {verdict}")
