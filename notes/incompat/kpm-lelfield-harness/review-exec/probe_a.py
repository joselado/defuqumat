"""Review probe A (P207, second read): what conv_thr = 1e-8 delivers for the F0 bounds on h2c.

Usage: probe_a.py <worktree>

For each stop (conv_thr and mixing_beta) of the h2c SCF through the Calculator: the
accuracy history at the stop, and the four quantities F0a to F0d bound, taken dense
against dense so that no KPM kernel is in them (the KPM meets the dense matrix to 1e-12):
V12 |T' + QHP + PHQ|, and the DOS, PDOS and LDOS moments (N = 40) of H + T' against
P H P + Q H Q on one interval. F0d's Loewdin gap is taken through the facade at N = 1024.
The helpers are the committed fast test file's (a snapshot of HEAD, fast_head.py).
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
sys.path.insert(0, str(HERE))
import defuqumat  # noqa: E402

print("defuqumat from", defuqumat.__file__, flush=True)
assert str(root) in defuqumat.__file__

import fast_head as fast  # noqa: E402

fast.ROOT = root / "tests"
fast.PSEUDO = fast.ROOT / "data" / "pseudo"
fast.QE = fast.ROOT / "data" / "qe"

from defuqumat import Calculator  # noqa: E402
from defuqumat.kpm.bounds import spectral_interval  # noqa: E402
from defuqumat.kpm.dos import with_berry_terms  # noqa: E402
from defuqumat.projwfc.projections import atomic_orbitals  # noqa: E402
from defuqumat.workflows.nscf import fixed_density_hamiltonians  # noqa: E402

N = 40
T0 = time.time()


def row(conv_thr, beta, facade=False):
    text = fast._text((("mixing_beta = 0.5", f"mixing_beta = {beta}"),))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calculator = Calculator.from_text(text, pseudo_dir=str(fast.PSEUDO), conv_thr=conv_thr,
                                          announce=False)
        result = calculator.get_scf()
    calc = calculator.calculation
    accuracies = [float(entry["accuracy"]) for entry in result.history]
    (h,) = fixed_density_hamiltonians(calc, result.density)
    (hb,) = with_berry_terms(calc, (h,), result)
    centre, half, _ = spectral_interval((hb,), k_batch=None)
    half = 1.05 * half
    nocc = calc.berry_field.occupied()
    states = np.asarray(result.wavefunctions)
    orbitals = np.asarray(atomic_orbitals(calc, "ortho-atomic"))
    weights = np.asarray(calc.system.kpoints.weights)
    v12 = 0.0
    sums = {"route": [0.0, 0.0, 0.0], "fixed": [0.0, 0.0, 0.0]}
    for ik, w in enumerate(weights):
        live = fast._live(calc, ik)
        m = np.asarray(h.matrix(ik))[np.ix_(live, live)]
        t = np.asarray(hb.berry.matrix(ik))[np.ix_(live, live)]
        psi = states[0, ik, :nocc][:, live].T
        p = psi @ psi.conj().T
        q = np.eye(p.shape[0]) - p
        coupling = q @ m @ p + p @ m @ q
        v12 = max(v12, float(np.abs(t + coupling).max()))
        for name, matrix in (("route", m + t), ("fixed", m - coupling)):
            e, v = np.linalg.eigh(matrix)
            full = np.zeros((h.ndim, v.shape[1]), complex)
            full[live] = v
            ch = fast._cheb(e, centre, half, N)
            sums[name][0] = sums[name][0] + w * ch.sum(axis=0)
            sums[name][1] = sums[name][1] + w * (np.abs(orbitals[ik].conj().T @ full) ** 2) @ ch
            sums[name][2] = sums[name][2] + w * fast._amplitudes(calc, full, ik) @ ch
    gaps = [float(np.abs(np.asarray(a) - np.asarray(b)).max())
            for a, b in zip(sums["route"], sums["fixed"])]
    lowdin = ""
    if facade:
        e = np.asarray(result.eigenvalues)
        mid = 0.5 * (e[:, 0].max() + e[:, 1].min())
        ref = np.asarray(calculator.get_pdos().charges.charges)[:, 0]
        kpm = np.asarray(calculator.get_kpm_pdos(n_moments=1024).charges_at(mid))[0]
        lowdin = f"; F0d |KPM - Loewdin| {np.abs(kpm - ref).max():.3e}"
    tail = ", ".join(f"{a:.2e}" for a in accuracies[-3:])
    print(f"[t={time.time() - T0:.0f}s] conv_thr {conv_thr:g} beta {beta}: {result.iterations} "
          f"iterations, accuracy at the last three [{tail}]; F0b V12 {v12:.3e}; F0a DOS "
          f"{gaps[0]:.3e}; F0c PDOS {gaps[1]:.3e}, LDOS {gaps[2]:.3e}{lowdin}", flush=True)


print("bounds of the fast file at conv_thr 1e-8: F0a 2e-8, F0b 5e-5, F0c PDOS 5e-5, LDOS 1e-6, "
      "F0d 5e-5", flush=True)
row(1e-8, 0.5, facade=True)
for beta in (0.2, 0.3, 0.4, 0.6, 0.7, 0.8):
    row(1e-8, beta, facade=True)
for conv_thr in (1e-6, 1e-7, 3e-8, 2e-8, 5e-9, 1e-9, 1e-10, 1e-11):
    row(conv_thr, 0.5)
print("done", flush=True)
