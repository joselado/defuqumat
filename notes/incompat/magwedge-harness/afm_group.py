"""No SCF: the group of an antiferromagnet whose time reversal comes with a translation."""
from pathlib import Path

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
from defuqumat.io.pwin import parse_pw_input
from defuqumat.response import shg
from defuqumat.system.builder import build_system
from defuqumat.system.wedge import wedge_group
from defuqumat.workflows.stm import _spatial_operations

ROOT = Path(defuqumat.__file__).resolve().parents[1]
text = (ROOT / "tests" / "data" / "qe" / "fe2-afm-soc.in").read_text()
text = text.replace("nosym = .true.", "").replace("4 4 4 1 1 1", "4 4 4 0 0 0")
system = build_system(parse_pw_input(text))
sym = system.symmetry_group()
t_rev = np.asarray(sym.t_rev_array())
print("nsym", len(t_rev), "t_rev", int(t_rev.sum()), "nk", system.kpoints.nk)
group = wedge_group(system, quantity="probe", magnetic=True)
print("order", group.order, "anti", int(group.antiunitary.sum()))
print("shg._magnetic", shg._magnetic(group), "spatial operations", len(_spatial_operations(group)))
for rot, tr, anti in zip(group.crystal, group.translations, group.antiunitary):
    if anti:
        print("  anti-unitary translation", np.round(tr, 3), "rotation is identity",
              bool(np.allclose(rot, np.eye(3))))
