import sys, time, warnings; warnings.simplefilter("ignore")
import numpy as np
from pathlib import Path
F=Path(sys.argv[1])
from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.system import build_system
from defuqumat.scf.driver import run_scf
base=(F/"tests/data/qe/fe2-canted-nosoc.in").read_text()
cons=base.replace("    nosym = .true.\n","    nosym = .true.\n    constrained_magnetization = 'atomic fsm direction'\n    lambda = 0.02\n")
cases=[("free seeds (1.868x, 0)", base, "  1.868 0 0\n  0 0 0\n"),
       ("free seeds (1.868x, 1.868x)", base, "  1.868 0 0\n  1.868 0 0\n"),
       ("held x, atom 1 free, seed (1.868x, 1.868y) not possible -> rows", cons, "  1.868 0 0\n  0 0 0\n")]
for label,text,rows in cases[:2]:
    s=build_system(parse_pw_input(text+"STARTING_MOMENTS\n"+rows)); ps=tuple(read_upf(F/"tests/data/pseudo"/x.pseudo_file) for x in s.structure.species)
    t=time.time(); r=run_scf(s,ps,conv_thr=1e-8)
    print(label,"converged",r.converged,"it",r.iterations,f"{time.time()-t:.0f}s", "moments", np.round(np.asarray(r.site_moments),4).tolist(), flush=True)
