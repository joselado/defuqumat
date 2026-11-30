"""Review probe E (P207, second read): the SCF of a spiral moved with at_spiral_q under lelfield.

Usage: probe_e.py <worktree>

``Calculation.at_spiral_q`` is a ``copy.copy`` that keeps ``berry_field``, whose Miller
gathers belong to the spheres of the old q (probe D: 780 of 815 entries differ). Here the
SCF itself: ``h-chain-spiral-lelfield.in`` at 8 Ry, built at q = b3/4 and moved to
q = 0.3 b3, against a calculation built at q = 0.3 b3 from the input. Total energy and
the field's energy of the two, with the field and, as the control, at efield = 0, where
the two must agree to the SCF's stop.
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
import defuqumat  # noqa: E402

print("defuqumat from", defuqumat.__file__, flush=True)
assert str(root) in defuqumat.__file__

from defuqumat.io.pwin import parse_pw_input  # noqa: E402
from defuqumat.pseudo import read_upf  # noqa: E402
from defuqumat.scf.driver import Calculation, run_scf  # noqa: E402
from defuqumat.system.builder import build_system  # noqa: E402

T0 = time.time()
PSEUDO = root / "tests" / "data" / "pseudo"
base = (root / "tests" / "data" / "qe" / "h-chain-spiral-lelfield.in").read_text()
assert "ecutwfc = 25.0" in base and "spiral_q(3) = 0.25" in base and "efield = 0.001" in base
base = base.replace("ecutwfc = 25.0", "ecutwfc = 8.0")
Q = float(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != "find" else 0.3


def build(text):
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    return Calculation(system, pseudos), pseudos


def scf(calculation, pseudos):
    result = run_scf(calculation.system, pseudos, calculation=calculation, conv_thr=1e-10,
                     verbose=False)
    return result


for efield in ("0.001", "0.0"):
    text = base.replace("efield = 0.001", f"efield = {efield}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        home, pseudos = build(text)
        if len(sys.argv) > 2 and sys.argv[2] == "find":
            for trial in (0.2, 0.21, 0.22, 0.23, 0.24, 0.245, 0.255, 0.26, 0.27, 0.28, 0.29):
                width = home.at_spiral_q(np.array([0.0, 0.0, trial])).basis.planewaves.npwx
                print("q", trial, "npwx", width, "home", home.basis.planewaves.npwx, flush=True)
            sys.exit(0)
        moved = home.at_spiral_q(np.array([0.0, 0.0, Q]))
        fresh, _ = build(text.replace("spiral_q(3) = 0.25", f"spiral_q(3) = {Q}"))
        rows = {}
        for name, calculation in (("moved with at_spiral_q", moved), ("built at q", fresh)):
            try:
                result = scf(calculation, pseudos)
                rows[name] = (float(result.total_energy), result.efield_energy,
                              bool(result.converged), int(result.iterations))
            except Exception as error:  # noqa: BLE001
                rows[name] = f"{type(error).__name__}: {str(error)[:160]}"
    print(f"[t={time.time() - T0:.0f}s] efield {efield}, q = {Q} b3, npwx moved "
          f"{moved.basis.planewaves.npwx} built {fresh.basis.planewaves.npwx}: {rows}", flush=True)
    if all(isinstance(r, tuple) for r in rows.values()):
        a, b = rows["moved with at_spiral_q"], rows["built at q"]
        line = f"    total energy moved - built {a[0] - b[0]:.3e} Ry"
        if a[1] is not None and b[1] is not None:
            line += f"; field energy {a[1]:.6e} against {b[1]:.6e} Ry"
        print(line, flush=True)
print("done", flush=True)
