"""mixing_fixed_ns given in &electrons of the input, not as a keyword: does it reach the runs?

AlAs 1x1x1 as in probe_options.py, with `mixing_fixed_ns = 2` written into the input text.
"""
from pathlib import Path

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
from defuqumat import Calculator
from defuqumat.io.pwin import format_pw_input, read_pw_input

root = Path(defuqumat.__file__).resolve().parents[1]
text = format_pw_input(read_pw_input(root / "tests" / "data" / "qe" / "alas-ldau.in"))
text = text.replace("4 4 4 0 0 0", "2 2 2 0 0 0").replace(" &electrons\n", " &electrons\n    mixing_fixed_ns = 2\n")
assert "mixing_fixed_ns = 2" in text
calc = Calculator.from_text(text, pseudo_dir=root / "tests" / "data" / "pseudo")
print("calculator defaults:", {k: v for k, v in calc.defaults.items() if "mixing" in k}, flush=True)
r = calc.get_hubbard_u(supercell=(1, 1, 1))
print(f"bare {np.round(r.bare[0, :, 0], 8).tolist()} ground {r.ground[0]:.8f}")
print(f"bare slope {r.bare_slopes[0, 0]:+.6f} screened slope {r.screened_slopes[0, 0]:+.6f}")
try:
    print(f"U no {r.u('no')}, U neutral {r.u('neutral')}")
except Exception as error:  # noqa: BLE001
    print(f"reading U raised {type(error).__name__}: {error}")
