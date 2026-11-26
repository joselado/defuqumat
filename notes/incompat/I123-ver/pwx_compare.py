"""Independent pw.x comparisons for average_pp (I123): I2 (dojo, NLCC), mixed Se, bcc Nb.

usage: numbers.py case [case ...] [--control]
"""
import sys
import time
from pathlib import Path

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
from defuqumat import Calculator
from defuqumat.io import read_qe_output
from defuqumat.units import RY_TO_EV
import defuqumat.calculator as calculator_module
import defuqumat.scf.driver as driver_module

S = Path(__file__).resolve().parent
cases = [a for a in sys.argv[1:] if not a.startswith("--")]
control = "--control" in sys.argv


def raw_route(system, pseudos, **kw):
    return tuple(getattr(p, "averaged_from", None) or p for p in pseudos)


if control:
    calculator_module.datasets_for_run = raw_route
    driver_module.datasets_for_run = raw_route

for case in cases:
    print(f"\n===== {case}  ({'CONTROL: file datasets unaveraged' if control else 'averaged'})", flush=True)
    ref = read_qe_output(S / f"{case}.out")
    calc = Calculator.from_file(S / f"{case}.in", announce=False)
    print("nbeta", [p.nbeta for p in calc.pseudos], "has_so", [p.has_so for p in calc.pseudos],
          "averaged_from", [p.averaged_from is not None for p in calc.pseudos], flush=True)
    t0 = time.perf_counter()
    scf = calc.get_scf(conv_thr=1e-12, max_iterations=200)
    print(f"scf {time.perf_counter() - t0:.1f} s converged {scf.converged}")
    print(f"E ours {scf.total_energy:.10f} pw.x {ref.total_energy:.10f} "
          f"diff {scf.total_energy - ref.total_energy:.3e} Ry")
    ours = np.asarray(scf.eigenvalues_by_spin) * RY_TO_EV
    theirs = np.asarray(ref.eigenvalues)
    nb = min(ours.shape[-1], theirs.shape[-1])
    o = ours.reshape(-1, ours.shape[-1])[:, :nb]
    t = theirs.reshape(-1, theirs.shape[-1])[:, :nb]
    print("eig shapes", ours.shape, theirs.shape)
    if o.shape == t.shape:
        print(f"eig in order: max |diff| {np.abs(o - t).max():.3e} eV")
    if o.shape == t.shape:
        print("per-band max |diff| over k (eV):",
              np.array2string(np.abs(o - t).max(axis=0), precision=6))
    best = [min(np.abs(row - trow).max() for trow in t) for row in o]
    print(f"eig matched per k by spectrum: max {max(best):.3e} eV")
    if ref.fermi_energy is not None and getattr(scf, "fermi_energy", None) is not None:
        print(f"E_F ours {scf.fermi_energy * RY_TO_EV:.5f} pw.x {ref.fermi_energy:.5f} eV")
    if getattr(ref, "homo", None) is not None and getattr(scf, "homo", None) is not None:
        print(f"HOMO ours {scf.homo * RY_TO_EV:.5f} pw.x {ref.homo}; LUMO ours "
              f"{(scf.lumo or float('nan')) * RY_TO_EV:.5f} pw.x {ref.lumo}")
    if control:
        continue
    if ref.forces is not None:
        f = np.asarray(calc.get_forces().forces)
        print(f"forces max |diff| {np.abs(f - ref.forces).max():.3e} Ry/bohr; "
              f"max |F| {np.abs(ref.forces).max():.3e}")
        print(" ours", np.array2string(f, precision=7).replace("\n", ""))
        print(" pw.x", np.array2string(np.asarray(ref.forces), precision=7).replace("\n", ""))
    if ref.stress is not None:
        s = np.asarray(calc.get_stress().tensor)
        print(f"stress max |diff| {np.abs(s - ref.stress).max():.3e} Ry/bohr^3; "
              f"max |s| {np.abs(ref.stress).max():.3e}")
