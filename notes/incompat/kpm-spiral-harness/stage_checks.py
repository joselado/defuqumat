"""KPM spiral, P206: the numbers of the fast tests, through the real route (no guard bypassed).

Usage: stage_checks.py <worktree> <dos|pdos|ldos|cond>

Each mode prints the agreement of a test's identity and the miss of each of its
arms, with the factor between them, using the helpers of
``tests/unit/test_kpm_spiral.py`` (the same cells, the same hand-built live
blocks, the same references). No SCF: the starting density.
"""
import sys
import time
from pathlib import Path

import numpy as np

root = Path(sys.argv[1]).resolve()
mode = sys.argv[2]
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / "tests" / "unit"))
import defuqumat  # noqa: E402

print("defuqumat from", defuqumat.__file__, flush=True)
import test_kpm_spiral as T  # noqa: E402

T0 = time.time()


def stamp():
    return f"[t={time.time() - T0:.0f}s]"


def row(label, agree, scale, arms):
    text = f"{label}: {agree:.2e} of {scale:.4g}"
    for name, miss in arms:
        text += f"; arm {name} {miss:.3e} (factor {miss / max(agree, 1e-300):.1e})"
    print(stamp(), text, flush=True)


def interval(spectra):
    low = min(e[0] for e, _ in spectra)
    high = max(e[-1] for e, _ in spectra)
    return 0.5 * (low + high), 0.51 * (high - low)


if mode == "dos":
    from defuqumat.kpm.dos import kpm_moments

    for name in ("c2", "si2"):
        calc, density, h, _ = T._cell(name)
        weights = np.asarray(calc.system.kpoints.weights)
        for n in (16, 40):
            result = T._exact_dos(calc, density, n_moments=n)
            got = result.samples[0, 0]
            c, hw = result.centre, result.half_width
            ref = T._trace_reference(T._dense(calc, h), weights, c, hw, n)
            one = T._trace_reference(T._dense(calc, h, up_on_both=True), weights, c, hw, n)
            arms = [("up mask on both halves", np.max(np.abs(got - one)))]
            if name == "c2":
                m, _, hm, _ = T._cell("c2-minus")
                ex = T._trace_reference(T._dense(m, hm), weights, c, hw, n)
                arms.append(("spheres exchanged (-q)", np.max(np.abs(got - ex))))
            row(f"V1 {name} N={n} exact DOS moments vs dense", np.max(np.abs(got - ref)),
                ref[0], arms)
    calc, density, h, _ = T._cell("c2")
    weights = np.asarray(calc.system.kpoints.weights)
    c, hw = interval(T._dense(calc, h))
    whole = kpm_moments((h,), weights, c, hw, 16, trace="exact", k_batch=None)
    chunk = kpm_moments((h,), weights, c, hw, 16, trace="exact", k_batch=1)
    row("F2 c2 k_batch=1 vs whole axis", np.max(np.abs(whole - chunk)), whole[0, 0, 0], [])
    own = T._exact_dos(calc, density)
    passed = T._exact_dos(calc, density, kpoints=calc.system.kpoints)
    row("F17 c2 kpoints= route vs own", np.max(np.abs(own.samples - passed.samples)),
        own.samples[0, 0, 0], [])
    from defuqumat.kpm.dos import run_kpm_dos

    zero, dz, _, _ = T._cell("h2-q0")
    plain, _, _, _ = T._cell("h2-plain")
    for variate in (False, True):
        a, b = (run_kpm_dos(x.system, x.pseudos, dz, calculation=x, n_moments=16, n_random=2,
                            seed=3, fermi_energy=-0.3, control_variate=variate)
                for x in (zero, plain))
        row(f"V3 h2 q=0 vs plain, variate {variate}", np.max(np.abs(a.samples - b.samples)),
            a.samples[0, 0, 0], [])
    calc, density, h, ns = T._cell("h2-u")
    weights = np.asarray(calc.system.kpoints.weights)
    spectra = T._dense(calc, h)
    c, hw = interval(spectra)
    got = kpm_moments((h,), weights, c, hw, 16, trace="exact", k_batch=None)[0, 0]
    ref = T._trace_reference(spectra, weights, c, hw, 16)
    bare = T._trace_reference(T._dense(calc, h, minus=h.hubbard.matrix), weights, c, hw, 16)
    row("V16 h2+U exact DOS moments vs dense with hubbard.matrix", np.max(np.abs(got - ref)),
        ref[0], [("Hubbard term dropped on the reference", np.max(np.abs(got - bare)))])

print(stamp(), "DONE", flush=True)
