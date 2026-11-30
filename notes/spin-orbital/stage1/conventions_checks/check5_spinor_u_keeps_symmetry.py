"""Is a spinor run with a Hubbard U forced to nosym? Build the system only, no Calculation.

    PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage1/conventions_checks/check5_spinor_u_keeps_symmetry.py
"""
import os
import numpy as np
import defuqumat
print("defuqumat from", defuqumat.__file__)
from defuqumat.io.pwin import parse_pw_input
from defuqumat.system.builder import build_system

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
system = build_system(parse_pw_input(open(os.path.join(ROOT, "notes/qe-writer/inputs/ni-ldau-noncol.in")).read()))
group = system.symmetry_group(nosym=system.nosym)
print("noncolin:", system.noncolin, " hubbard:", system.hubbard is not None, " system.nosym:", system.nosym)
print("nsym of the group in force:", group.nsym, " operations with t_rev:", int(np.sum(np.asarray(group.t_rev_array()))))
