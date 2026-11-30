"""Stage 2 design, check 3: which TENSOR_MOMENTS labels a collinear run can hold.

For every label (k, p, r, t) of an l = 2 and an l = 1 shell: the spin-flip blocks of its
matrix (a collinear Hamiltonian has none), and the real symmetric part of its two
spin-diagonal blocks (a collinear ns is real and symmetric, so only that part is seen).
No SCF.

    PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage2/design_checks/check3_card_labels.py
"""
from collections import defaultdict

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__)

from defuqumat.hubbard.tensormoments import moment_labels, moment_matrices

rng = np.random.default_rng(5)
for l in (2, 1):
    labels, basis = moment_labels(l), moment_matrices(l)        # (n, 2, 2, w, w), the layout of ns
    w = 2 * l + 1
    classes = defaultdict(list)
    worst_value = 0.0
    for label, g in zip(labels, basis):
        flip = max(np.abs(g[0, 1]).max(), np.abs(g[1, 0]).max())
        up, down = np.real(g[0, 0]), np.real(g[1, 1])
        sym = max(np.abs(up - up.T).max(), np.abs(down - down.T).max())
        size = max(np.abs(up).max(), np.abs(down).max())
        imag = max(np.abs(np.imag(g[0, 0])).max(), np.abs(np.imag(g[1, 1])).max())
        if flip > 1e-12:
            kind = "spin-flip blocks: refused (coupled p = 1)"
        elif size < 1e-12:
            kind = "identically zero on a collinear ns: refused"
        elif np.abs(up - down).max() < 1e-12:
            kind = "held, Gamma_up = Gamma_down"
        elif np.abs(up + down).max() < 1e-12:
            kind = "held, Gamma_up = -Gamma_down"
        else:
            kind = "held, two different Gammas"
        classes[kind].append(tuple(label))
        assert sym < 1e-12, (label, sym)
        # w of a collinear ns from the two real symmetric blocks against decompose's contraction
        n = rng.normal(size=(2, w, w)); n = 0.5 * (n + np.swapaxes(n, -1, -2))
        packed = np.zeros((2, 2, w, w), dtype=complex); packed[0, 0], packed[1, 1] = n[0], n[1]
        full = float(np.real(np.einsum("stab,stab->", np.conj(g), packed)))
        mine = float(np.sum(up * n[0]) + np.sum(down * n[1]))
        worst_value = max(worst_value, abs(full - mine))
    print(f"\n=== l = {l}: {len(labels)} labels ===")
    for kind, members in classes.items():
        kp = sorted(set((k, p, r) for k, p, r, t in members))
        print(f"  {kind}: {len(members)} labels; (k, p, r) = {kp}")
        if kind.startswith("held") or "zero" in kind:
            by = defaultdict(list)
            for k, p, r, t in members:
                by[(k, p, r)].append(t)
            print("     t values:", {key: val for key, val in by.items()})
    print(f"  the real symmetric blocks are symmetric (asserted); max |w(decompose) - sum_s sum(Gamma_s n_s)| = {worst_value:.1e}")
