"""Second read, probe 8: run_kpm_dos(kpoints=) on a nosym conical spiral handed a k-set halved
by time reversal (KPoints.automatic with the identity and its default time_reversal=True)."""
import sys
import warnings
from pathlib import Path

import numpy as np

import defuqumat

print("defuqumat:", defuqumat.__file__)
ROOT = Path(defuqumat.__file__).resolve().parents[1] / "tests"
sys.path.insert(0, str(ROOT / "unit"))
import test_kpm_spiral as fast  # noqa: E402

from defuqumat.system.kpoints import KPoints, is_reduced  # noqa: E402

for name in ("c2", "h2"):
    calc, density, h, _ = fast._cell(name)
    cell = calc.system.cell
    own = fast._exact_dos(calc, density)
    halved = KPoints.automatic((1, 1, 4), (0, 0, 0), cell, rotations=np.eye(3, dtype=int)[None])
    print(f"== {name}: halved k-set nk {halved.nk}, reduced {is_reduced(halved)}, weights "
          f"{np.asarray(halved.weights).tolist()}, own weights {np.asarray(calc.system.kpoints.weights).tolist()}")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            other = fast._exact_dos(calc, density, kpoints=halved)
        same = other.centre == own.centre and other.half_width == own.half_width
        scale = own.samples[0, 0, 0] / other.samples[0, 0, 0]
        print(f"   ran; same interval {same}; mu_0 own {own.samples[0, 0, 0]:.4f} halved {other.samples[0, 0, 0]:.4f};"
              f" max |own - halved * (mu_0 ratio)| = "
              f"{np.max(np.abs(own.samples[0, 0] - scale * other.samples[0, 0])):.3e}")
    except Exception as error:  # noqa: BLE001
        print(f"   [{type(error).__name__}] {str(error)[:300]}")
