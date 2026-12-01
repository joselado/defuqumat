"""Does history[0] stay the bare response under the SCF options get_hubbard_u forwards?

AlAs 1x1x1 (alas-ldau.in at a 2x2x2 mesh, the As 4p shell), shifts +-0.05 and +-0.1 eV,
conv_thr = 1e-12: the default run, then mixing_fixed_ns = 2 (an &electrons variable that
Calculator.from_file adopts) and scf_solver = 'newton-krylov' (a residual solver that runs before
the mixing loop) and mixing_mode = 'robust'. The first-iteration traces and the bare slope of each are printed.
"""
from pathlib import Path

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
from defuqumat import Calculator
from defuqumat.io.pwin import format_pw_input, read_pw_input

root = Path(defuqumat.__file__).resolve().parents[1]
text = format_pw_input(read_pw_input(root / "tests" / "data" / "qe" / "alas-ldau.in"))
text = text.replace("4 4 4 0 0 0", "2 2 2 0 0 0")
calc = Calculator.from_text(text, pseudo_dir=root / "tests" / "data" / "pseudo")
for label, options in (("default", {}), ("mixing_fixed_ns = 2", {"mixing_fixed_ns": 2}),
                       ("scf_solver = 'newton-krylov'", {"scf_solver": "newton-krylov"}),
                       ("mixing_mode = 'robust'", {"mixing_mode": "robust"})):
    try:
        r = calc.get_hubbard_u(supercell=(1, 1, 1), conv_thr=1e-12, **options)
    except Exception as error:  # noqa: BLE001 -- the probe reports what any option does
        print(f"{label}: raised {type(error).__name__}: {str(error)[:300]}", flush=True)
        continue
    print(f"{label}: ground {r.ground[0]:.8f} bare {np.round(r.bare[0, :, 0], 8).tolist()} "
          f"screened {np.round(r.screened[0, :, 0], 8).tolist()}")
    print(f"   bare slope {r.bare_slopes[0, 0]:+.6f} screened slope {r.screened_slopes[0, 0]:+.6f}",
          flush=True)
    try:
        print(f"   U no {r.u('no')}, U neutral {r.u('neutral')}", flush=True)
    except Exception as error:  # noqa: BLE001
        print(f"   reading U raised {type(error).__name__}: {error}", flush=True)
