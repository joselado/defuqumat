"""Second read, probe 9: (a) run_kpm_dos with its defaults (random vectors, the variate on auto)
on the zigzag wedge against the exact trace of the same wedge; (b) the other facade methods at
the SCF of the shifted magnetic chain."""
import sys
import time
import warnings
from pathlib import Path

import jax
import numpy as np

import defuqumat

print("defuqumat:", defuqumat.__file__)
ROOT = Path(defuqumat.__file__).resolve().parents[1] / "tests"
sys.path.insert(0, str(ROOT / "unit"))
import test_kpm_spiral as fast  # noqa: E402
from test_spiral_symmetry import ZIGZAG  # noqa: E402

from defuqumat import Calculator  # noqa: E402
from defuqumat.kpm.dos import run_kpm_dos  # noqa: E402
from defuqumat.system.kpoints import is_reduced  # noqa: E402
from defuqumat.workflows.nscf import fixed_density_hamiltonians  # noqa: E402

# (a)
t0 = time.time()
wedge = fast._from_text(ZIGZAG.replace("ecutwfc = 25.0", "ecutwfc = 4.0"))
density = wedge.starting_density()
(h,) = fixed_density_hamiltonians(wedge, density)
weights = np.asarray(wedge.system.kpoints.weights)
print(f"zigzag wedge at 4 Ry: nk {wedge.system.kpoints.nk}, reduced {is_reduced(wedge.system.kpoints)},"
      f" use_symmetry {wedge.use_symmetry}, ndim {h.ndim}")
spectra = fast._dense(wedge, h)
devs, errs = [], []
for seed in range(8):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = run_kpm_dos(wedge.system, wedge.pseudos, density, calculation=wedge, n_moments=48,
                        fermi_energy=-0.2, seed=seed)
    ref = fast._trace_reference(spectra, weights, r.centre, r.half_width, 48)
    devs.append(r.samples[0].mean(axis=0) - ref)
    if seed == 0:
        print(f"   defaults: trace {r.trace}, n_random {r.n_random}, mu_0 {ref[0]:.2f}, dos finite "
              f"{bool(np.all(np.isfinite(r.dos)))}")
devs = np.array(devs)
err = devs.std(axis=0, ddof=1) / np.sqrt(len(devs))
z = np.abs(devs.mean(axis=0))[1:] / err[1:]
print(f"   8 seeds, each its own interval: max |mean - exact| {np.max(np.abs(devs.mean(axis=0))):.3e},"
      f" rms standard error {np.sqrt((err[1:] ** 2).mean()):.3e}, |dev|/stderr max {z.max():.2f} rms"
      f" {np.sqrt((z ** 2).mean()):.2f}; mu_0 deviation {np.abs(devs[:, 0]).max():.2e}   ({time.time() - t0:.0f} s)")
jax.clear_caches()

# (b)
text = fast._text("h-chain-spiral.in", (("ecutwfc = 25.0", "ecutwfc = 12.0"),
                                        ("conv_thr = 1.0d-11", "conv_thr = 1.0d-9"),
                                        (" H 0.0 0.0 0.0", " H 0.1 0.05 0.3")))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    calc = Calculator.from_text(text, ROOT / "data" / "pseudo", announce=False)
    result = calc.get_scf()
eig = np.asarray(result.eigenvalues)
eig = eig[0] if eig.ndim == 3 else eig
levels = np.sort(eig.ravel())
estar = 0.5 * (levels[3] + levels[4])
print(f"chain SCF: E* {estar:.4f} between levels 4 and 5 (gap {levels[4] - levels[3]:.3f} Ry)")
for name, call in (
        ("get_kpm_dos", lambda: calc.get_kpm_dos(n_moments=1024)),
        ("get_kpm_ldos", lambda: calc.get_kpm_ldos([(0.1, 0.05, 0.3), (0.5, 0.5, 0.8)], n_moments=1024)),
        ("get_kpm_conductivity", lambda: calc.get_kpm_conductivity(n_moments=32, n_random=1)),
        ("get_kpm_dos spin_resolved", lambda: calc.get_kpm_dos(n_moments=32, spin_resolved=True))):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = call()
    except Exception as error:  # noqa: BLE001
        print(f"[{type(error).__name__}] {name}: {str(error)[:160]}")
        continue
    if name == "get_kpm_dos":
        i = int(np.argmin(np.abs(out.energies - estar)))
        print(f"[RAN ] {name}: states below E* {float(np.asarray(out.integrated)[i]):.5f} (4 levels x 0.25 = 1)")
    elif name == "get_kpm_ldos":
        below = out.density_at(float(estar))
        # the density of the four levels below E* at the same points, from the SCF states on the FFT box
        print(f"[RAN ] {name}: density below E* at the atom and away from it {np.asarray(below).ravel().tolist()}")
    else:
        print(f"[RAN ] {name}: sigma finite {bool(np.all(np.isfinite(out.sigma)))}, shape {np.shape(out.sigma)}")
