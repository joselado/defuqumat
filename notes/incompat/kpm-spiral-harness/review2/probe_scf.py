"""Second read, probe 5: the facade end to end at an SCF on the cheap conical cell c2 (6/24 Ry,
4 k-points, q . tau /= 0 on both atoms): get_kpm_pdos() against get_pdos()' axes, and the KPM
charge below a gap of the discrete level list against P203's weights of the SCF's own states."""
import sys
import time
import warnings
from pathlib import Path

import numpy as np

import defuqumat

print("defuqumat:", defuqumat.__file__)
ROOT = Path(defuqumat.__file__).resolve().parents[1] / "tests"
sys.path.insert(0, str(ROOT / "unit"))
import test_kpm_spiral as fast  # noqa: E402

from defuqumat import Calculator  # noqa: E402
from defuqumat.projwfc.projections import atomic_projections, calculation_channels  # noqa: E402
from defuqumat.workflows.pdos import laboratory_to_turned, resolve_spin_axis  # noqa: E402

if len(sys.argv) > 1 and sys.argv[1] == "chain":
    # the magnetic hydrogen chain with its atom moved off the origin, so that q . tau /= 0
    text = fast._text("h-chain-spiral.in", (("ecutwfc = 25.0", "ecutwfc = 12.0"),
                                            ("conv_thr = 1.0d-11", "conv_thr = 1.0d-9"),
                                            (" H 0.0 0.0 0.0", " H 0.1 0.05 0.3")))
else:
    text = fast._text(*fast.CELLS["c2"]).replace("conv_thr = 1e-10", "conv_thr = 1e-9")
t0 = time.time()
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    calc = Calculator.from_text(text, ROOT / "data" / "pseudo", announce=False)
    result = calc.get_scf()
print(f"SCF: converged {result.converged}, {time.time() - t0:.1f} s, E_F {float(result.fermi_energy):.5f} Ry")
calculation = calc.calculation
system = calculation.system
nat = system.structure.nat
q = np.asarray(system.spiral_q, float)
tau = np.asarray(system.structure.positions_crystal(system.cell), float)
print("q . tau per atom:", (tau @ q).tolist())
eig = np.asarray(result.eigenvalues)
eig = eig[0] if eig.ndim == 3 else eig
weights = np.asarray(system.kpoints.weights)
print("eigenvalues", eig.shape, "k weights", weights.tolist())

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    bands = calc.get_pdos()
print("get_pdos: spin_axis", bands.spin_axis, "axes\n", np.asarray(bands.spin_axes))
print("get_pdos: charges_by_spin shape", np.asarray(bands.charges.charges_by_spin).shape)

# the gap of the level list below the lowest top band
top = eig[:, -1].min()
levels = np.sort(eig[eig < top - 1e-6])
gaps = np.diff(levels)
i = int(np.argmax(gaps))
estar = 0.5 * (levels[i] + levels[i + 1])
print(f"levels below the lowest top band: {len(levels)}, largest gap {gaps[i]:.4f} Ry at E* = {estar:.4f}"
      f" ({i + 1} levels below)")

labels = [c for c in calculation_channels(calculation) if c.s_z > 0]


def reference(axes_lab, rule=None, turn=True):
    comp = atomic_projections(calculation, result.wavefunctions, components="spin", _wrong_rule=rule)
    given = laboratory_to_turned(axes_lab, calculation) if turn else np.asarray(axes_lab)
    w, _, _ = resolve_spin_axis(comp, labels, None, nat, "local", spiral=True, axes=given)
    w = np.asarray(w)  # (2, nk, nproj, nbnd)
    below = (eig < estar)[:, : w.shape[-1]]
    return np.einsum("k,skpb,kb->sp", weights, w, below)


for n in (1024, 4096):
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kpm = calc.get_kpm_pdos(n_moments=n)
    if n == 1024:
        print("get_kpm_pdos: spin_axis", kpm.spin_axis, "kept_z", kpm.kept_z, "nspin", kpm.nspin,
              "pdos", kpm.pdos.shape)
        print("axes kpm - get_pdos:", float(np.max(np.abs(np.asarray(kpm.spin_axes) - np.asarray(bands.spin_axes)))))
        print("transverse part of the axes:", np.linalg.norm(np.asarray(kpm.spin_axes)[:, :2], axis=1).tolist())
    got = kpm.charges_at(float(estar))
    ref = reference(kpm.spin_axes)
    print(f"N = {n} (broadening {kpm.broadening:.4f} Ry, {time.time() - t0:.1f} s): KPM charges below E*\n", got)
    print("   P203 on the SCF states\n", ref)
    print(f"   max |KPM - reference| = {np.max(np.abs(got - ref)):.3e}")
    arms = {
        "the two rows exchanged": ref[::-1],
        "axes along z": reference(np.tile([0.0, 0.0, 1.0], (nat, 1))),
        "P203 turn with the other sign": reference(kpm.spin_axes, rule="minus"),
        "no turn": reference(kpm.spin_axes, rule="no-turn"),
        "laboratory axes used as turned": reference(kpm.spin_axes, turn=False),
    }
    for name, arm in arms.items():
        print(f"   arm, {name}: miss {np.max(np.abs(got - arm)):.3e}")

# every gap of the level list wider than 0.03 Ry, at the last N: where the polarisation is larger
print("every gap > 0.03 Ry of the level list, N =", n)
for j in np.flatnonzero(gaps > 0.03):
    estar = 0.5 * (levels[j] + levels[j + 1])
    got = kpm.charges_at(float(estar))
    ref = reference(kpm.spin_axes)
    arms = {"exchanged": ref[::-1], "z": reference(np.tile([0.0, 0.0, 1.0], (nat, 1))),
            "minus": reference(kpm.spin_axes, rule="minus"),
            "no-turn": reference(kpm.spin_axes, rule="no-turn"),
            "lab-as-turned": reference(kpm.spin_axes, turn=False)}
    print(f"  E* {estar:.4f} (gap {gaps[j]:.3f}, {j + 1} levels below): ref + {ref[0].tolist()} - {ref[1].tolist()};"
          f" |KPM - ref| {np.max(np.abs(got - ref)):.2e}; arms "
          + ", ".join(f"{k} {np.max(np.abs(got - v)):.2e}" for k, v in arms.items()))
# the Loewdin charges of get_pdos (smeared occupations) against the KPM charge at E_F: loose
ef = float(result.fermi_energy)
print("KPM charges at E_F\n", kpm.charges_at(ef), "\nget_pdos Loewdin charges_by_spin\n",
      np.asarray(bands.charges.charges_by_spin))
# the z option through the facade
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    kz = calc.get_kpm_pdos(n_moments=64, spin_axis="z")
print("facade spin_axis='z':", kz.spin_axis, kz.nspin, kz.pdos.shape)
