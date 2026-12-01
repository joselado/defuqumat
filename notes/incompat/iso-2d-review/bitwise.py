"""A run without assume_isolated, for the bit-identity check against master.

Usage: PYTHONPATH=<checkout> python bitwise.py <out.npz> <repo with tests/data>
Pinned to CPU 2 before JAX loads (the two kinds of core of this workstation differ in
the last bits, CLAUDE.local.md 2026-10-03), so both arms run on the same core.
Cells: the tilted hBN layer of the branch with the cutoff line removed (PBE, NLCC, vacuum),
energy, autodiff forces, analytic forces and stress; and silicon (pw_scf/scf.in style).
"""
import os
import sys

os.sched_setaffinity(0, {2})
os.environ["OMP_NUM_THREADS"] = "1"
from pathlib import Path

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
from defuqumat.calculator import Calculator

out, data = sys.argv[1], Path(sys.argv[2]) / "tests" / "data"
text = (data / "qe" / "hbn-tilt-2d.in").read_text().replace("assume_isolated='2D',", "")
SI = """
 &control
    calculation = 'scf', tprnfor = .true., tstress = .true.
 /
 &system
    ibrav = 2, celldm(1) = 10.20, nat = 2, ntyp = 1, ecutwfc = 12.0
 /
 &electrons
    conv_thr = 1e-10
 /
ATOMIC_SPECIES
 Si 28.086 Si.pz-vbc.UPF
ATOMIC_POSITIONS alat
 Si 0.00 0.00 0.00
 Si 0.27 0.25 0.25
K_POINTS automatic
 2 2 2 0 0 0
"""
arrays = {}
for tag, src in (("hbn3d", text), ("si", SI)):
    calc = Calculator.from_text(src, pseudo_dir=data / "pseudo")
    r = calc.get_scf()
    arrays[f"{tag}_energy"] = np.array([r.total_energy] + [r.energy_terms[k] for k in sorted(r.energy_terms)])
    arrays[f"{tag}_density"] = np.asarray(r.density)
    arrays[f"{tag}_forces"] = np.asarray(calc.get_forces().forces)
    arrays[f"{tag}_forces_an"] = np.asarray(calc.get_forces(method="analytic").forces)
    arrays[f"{tag}_stress"] = np.asarray(calc.get_stress().tensor)
    print(tag, r.total_energy, flush=True)
np.savez(out, **arrays)
