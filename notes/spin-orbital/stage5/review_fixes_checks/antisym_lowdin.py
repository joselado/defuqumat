"""The Loewdin step on a projection matrix that lacks rank: how far a perturbation of 1e-9
of ``A(k)`` moves ``H(k)`` (the review of the fixes of Stage 5, 2026-11-30). No SCF: it reads
``antisym_probe.npz``.

With ``num_bands = num_wann`` the starting gauge is ``U = Z V^+`` of ``A = Z s V^+``
(``defuqumat/wannier/overlap.py``). Where a singular value is zero by symmetry, its pair of
vectors is fixed by the noise of the solve. The script (1) checks that the stored ``U`` is
that polar factor and that ``U^+ E U`` is the stored ``H(k)``, (2) prints the singular
values, (3) replaces the singular values below 1e-6 by zero and adds a perturbation of
1e-9, complex or real, with five seeds, and prints how far ``H(k)`` moves and its
imaginary part.

Run from the worktree root:
    PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage5/review_fixes_checks/antisym_lowdin.py
"""

from pathlib import Path

import numpy as np

data = np.load(Path(__file__).with_name("antisym_probe.npz"))


def polar(a):
    z, s, vh = np.linalg.svd(a, full_matrices=False)
    return z @ vh, s


def model(u, e, phase):
    h = u.conj().T @ (e[:, None] * u)
    return np.conj(phase)[:, None] * h * phase[None, :]


for tag, name in (("A", "control, bands 1 to 8"), ("B", "bands 3 to 10"), ("C", "bands 5 to 12"),
                  ("E", "bands 5 to 8, four functions")):
    amn = data[f"{tag}__amn__0"]          # (nb, nw, nk)
    u = data[f"{tag}__u__0"]              # (nk, nb, nw)
    eig = data[f"{tag}__eig__0"]
    h = data[f"{tag}__h__0"]
    kpoints = data[f"{tag}__kpoints"]
    cells = data[f"{tag}__cells__0"]
    print(f"\n=== {tag}: {name}, up channel")
    print("  k   |U - polar(A)|  |U+EU - H|   singular values of A")
    for k in range(len(kpoints)):
        p, s = polar(amn[:, :, k])
        phase = np.exp(2j * np.pi * (cells @ kpoints[k]))
        print(f"  {k}   {np.abs(u[k] - p).max():9.1e}    "
              f"{np.abs(model(u[k], eig[k], phase) - h[k]).max():9.1e}   "
              + " ".join(f"{v:.1e}" for v in s))
    print("  a perturbation of 1e-9 of A(k) with the null singular values set to zero:")
    print("  k   lacking   complex: max |dH|, max |Im H| over 5 seeds    real: max |dH|, max |Im H|   (Ry)")
    for k in range(len(kpoints)):
        a = amn[:, :, k]
        z, s, vh = np.linalg.svd(a, full_matrices=False)
        keep = s > 1.0e-6
        a0 = (z[:, keep] * s[keep]) @ vh[keep]
        # a gauge of the bands in which A0 is real: the stored states have a phase per band,
        # so the "real" perturbation is real in the gauge of the stored A0, column by column
        phase = np.exp(2j * np.pi * (cells @ kpoints[k]))
        out = []
        for kind in ("complex", "real"):
            hs = []
            for seed in range(5):
                rng = np.random.default_rng(seed)
                noise = rng.normal(size=a.shape) + (1j * rng.normal(size=a.shape)
                                                    if kind == "complex" else 0.0)
                if kind == "real":
                    # real in the gauge where the largest row element of A0 is real
                    row = np.exp(1j * np.angle(a0[np.arange(a.shape[0]),
                                                  np.abs(a0).argmax(axis=1)]))
                    noise = row[:, None] * noise
                p, _ = polar(a0 + 1.0e-9 * noise)
                hs.append(model(p, eig[k], phase))
            hs = np.array(hs)
            out.append((np.abs(hs - hs[0]).max(), np.abs(hs.imag).max()))
        print(f"  {k}   {int((~keep).sum())}         {out[0][0]:9.1e}  {out[0][1]:9.1e}"
              f"                         {out[1][0]:9.1e}  {out[1][1]:9.1e}")
