"""Review probe C (P207, second read): S5 again, with the shapes of the two sides printed.

Usage: probe_c.py <package root at the lifted commit 64eab681> <data root> <conv_thr> [N ...]

The S5 harness (``exec_spiral.py``) compares ``kpm.charges_at(mid)`` with the reference
``einsum("k,skpb,kb->sp")``. This probe prints both shapes and takes the gap two ways:
as the harness does (numpy broadcasting of the two arrays as they come) and curve by
curve (both flattened in the order spin, orbital). The arm is the same call with
``with_berry_terms`` replaced by the identity. The package is an export of 64eab681, so
the spiral runs whatever the working tree refuses now.
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np

package, data = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
conv_thr = float(sys.argv[3])
counts = [int(x) for x in sys.argv[4:]] or [1024, 2048]
sys.path.insert(0, str(package))
import defuqumat  # noqa: E402

print("defuqumat from", defuqumat.__file__, flush=True)
assert str(package) in defuqumat.__file__

import defuqumat.kpm.dos as kdos  # noqa: E402
from defuqumat import Calculator  # noqa: E402
from defuqumat.projwfc.projections import atomic_projections, calculation_channels  # noqa: E402
from defuqumat.workflows.pdos import laboratory_to_turned, resolve_spin_axis  # noqa: E402

T0 = time.time()
text = (data / "tests" / "data" / "qe" / "h-chain-spiral-lelfield.in").read_text()
assert "ecutwfc = 25.0" in text
text = text.replace("ecutwfc = 25.0", "ecutwfc = 8.0")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    calculator = Calculator.from_text(text, pseudo_dir=str(data / "tests" / "data" / "pseudo"),
                                      conv_thr=conv_thr, announce=False)
    result = calculator.get_scf()
calc = calculator.calculation
system = calc.system
e = np.asarray(result.eigenvalues)
nocc = calc.berry_field.occupied()
mid = 0.5 * (e[:, nocc - 1].max() + e[:, nocc].min())
tail = ", ".join(f"{float(entry['accuracy']):.2e}" for entry in result.history[-2:])
print(f"[t={time.time() - T0:.0f}s] spiral SCF conv_thr {conv_thr:g}: accuracy [{tail}], "
      f"field active {calc.berry_field.active}", flush=True)
labels = [c for c in calculation_channels(calc) if c.s_z > 0]
below = (e < mid).astype(float)
k_weights = np.asarray(system.kpoints.weights)
components = atomic_projections(calc, result.wavefunctions, components="spin")


def reference(spin_axis, axes=None):
    weights, _, _ = resolve_spin_axis(
        components, labels, None, system.structure.nat, spin_axis, spiral=True,
        axes=None if axes is None else laboratory_to_turned(axes, calc))
    return np.einsum("k,skpb,kb->sp", k_weights, np.asarray(weights), below)


original = kdos.with_berry_terms
for n in counts:
    for label, options in (("z", dict(spin_axis="z")), ("local (default)", {})):
        kpm = calculator.get_kpm_pdos(n_moments=n, **options)
        ref = reference("z") if label == "z" else reference("local", kpm.spin_axes)
        kdos.with_berry_terms = lambda c, hs, r: hs
        bare = calculator.get_kpm_pdos(n_moments=n, **options)
        kdos.with_berry_terms = original
        q, q0 = np.asarray(kpm.charges_at(mid)), np.asarray(bare.charges_at(mid))
        print(f"[t={time.time() - T0:.0f}s] N = {n}, spin_axis {label}: charges_at shape "
              f"{q.shape}, reference shape {ref.shape}; KPM {np.round(q.ravel(), 7).tolist()}, "
              f"reference {np.round(ref.ravel(), 7).tolist()}; as the harness takes it "
              f"|q - ref| {np.abs(q - ref).max():.3e} (arm {np.abs(q0 - ref).max():.3e}); curve "
              f"by curve {np.abs(q.ravel() - ref.ravel()).max():.3e} (arm no H_E "
              f"{np.abs(q0.ravel() - ref.ravel()).max():.3e})", flush=True)
print("done", flush=True)
