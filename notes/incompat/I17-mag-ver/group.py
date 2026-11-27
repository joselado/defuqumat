"""Print the magnetic group of an input without an SCF: nsym, t_rev, irt, the k-set."""
import sys
from pathlib import Path

import numpy as np

import defuqumat
from defuqumat import Calculator
from defuqumat.system.symmetry import atom_mapping, cartesian_rotations

print("defuqumat from", defuqumat.__file__, flush=True)
repo = Path(defuqumat.__file__).resolve().parents[1]
for case in sys.argv[1:]:
    calc = Calculator.from_file(case, pseudo_dir=repo / "tests/data/pseudo")
    system = calc.system
    sym = system.symmetry_group()
    t_rev = np.asarray(sym.t_rev_array())
    irt = atom_mapping(system.cell, system.structure, sym)
    rot = cartesian_rotations(system.cell, sym)
    print(f"{Path(case).name}: domag={system.domag} nsym={sym.nsym} "
          f"t_rev={int(t_rev.sum())} nk={system.kpoints.nk} "
          f"moments={np.round(system.local_moments, 4).tolist()}")
    for s in range(sym.nsym):
        r = rot[s]
        print(f"  op {s:2d} t_rev={t_rev[s]} det={np.linalg.det(r):+.0f} "
              f"trace={np.trace(r):+.2f} irt={irt[s].tolist()} "
              f"f={np.round(np.asarray(sym.translation_array()[s]), 4).tolist()}")
