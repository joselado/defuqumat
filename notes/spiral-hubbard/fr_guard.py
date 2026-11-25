from pathlib import Path
import numpy as np
from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.scf import Calculation
from defuqumat.system import build_system
ROOT = Path("/u/40/ladovj1/data/Documents/programs/claude/defuqumat")
base = (ROOT/"tests/data/qe/o-chain-spiral-us.in").read_text()
for ds, lab in [("Co.rel-pbe-nd-rrkjus.UPF", "Co"), ("Ni.rel-pbe-spn-kjpaw_psl.1.0.0.UPF", "Ni")]:
    t = base.replace(" O  16.0  O.pz-kjpaw.UPF", f" {lab}  58.0  {ds}").replace(" O 0.0 0.0 0.0", f" {lab} 0.0 0.0 0.0")
    t = t.replace(" O  16.0  O.pz-rrkjus.UPF", f" {lab}  58.0  {ds}")
    t += f"HUBBARD {{ortho-atomic}}\nU {lab}-3d 4.0\n"
    try:
        t = t.replace("noncolin = .true.", "noncolin = .true.\n    lspinorb = .true., soc_scale = 0.0")
        s = build_system(parse_pw_input(t))
        c = Calculation(s, tuple(read_upf(ROOT/"tests/data/pseudo"/x.pseudo_file) for x in s.structure.species))
        q = np.asarray(c.qq_so)
        print(ds, "built; spiral", bool(c.spiral), "soc_scale", s.soc_scale, "max ud", np.abs(q[0,1]).max(), "max uu", np.abs(q[0,0]).max())
    except Exception as e:
        print(ds, type(e).__name__, str(e)[:300])
