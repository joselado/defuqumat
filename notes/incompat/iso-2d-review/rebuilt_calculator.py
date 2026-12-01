"""Does a Calculator rebuilt from a System keep the input's conv_thr? (the record's 3D control)

Usage: python rebuilt_calculator.py <pseudo_dir>
Runs the 3D arm of the tilted layer twice: Calculator.from_text (conv_thr 1e-13 from
&electrons) and Calculator(system, pseudo_dir=...) as notes' fd_tilt.py built it.
"""
import sys
from pathlib import Path

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
from defuqumat import Calculator

ROOT = Path(defuqumat.__file__).resolve().parents[1]
pseudo = sys.argv[1]
text = (ROOT / "tests" / "data" / "qe" / "hbn-tilt-2d.in").read_text()
text = text.replace("conv_thr = 1.0d-11", "conv_thr = 1.0d-13").replace("assume_isolated='2D',", "")
first = Calculator.from_text(text, pseudo)
second = Calculator(first.system, pseudo_dir=pseudo)
for name, calc in (("from_text", first), ("Calculator(system)", second)):
    r = calc.get_scf()
    s = np.asarray(calc.get_stress().tensor)
    print(f"{name}: defaults conv_thr {calc.defaults.get('conv_thr')} E {r.total_energy:.10f} "
          f"stress xx {s[0,0]:.5e} zz {s[2,2]:.5e}", flush=True)
