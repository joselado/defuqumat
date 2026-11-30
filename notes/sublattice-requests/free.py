import sys, time, warnings; warnings.simplefilter("ignore")
import numpy as np
from pathlib import Path
F=Path(sys.argv[1])
from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.system import build_system
from defuqumat.scf.driver import run_scf
text=(F/"tests/data/qe/fe2-canted-nosoc.in").read_text().replace("    nosym = .true.\n","    nosym = .true.\n    constrained_magnetization = 'atomic fsm direction'\n    lambda = 0.02\n")
for rows in ("  1.868 0 0\n  0 0 0\n",):
    s=build_system(parse_pw_input(text+"STARTING_MOMENTS\n"+rows)); ps=tuple(read_upf(F/"tests/data/pseudo"/x.pseudo_file) for x in s.structure.species)
    t=time.time(); r=run_scf(s,ps,conv_thr=1e-8, electron_maxstep=200) if False else run_scf(s,ps,conv_thr=1e-8)
    print("converged",r.converged,"it",r.iterations,f"{time.time()-t:.0f}s")
    for f in ("site_moments","constraint_residuals","site_residuals"):
        if hasattr(r,f): print(f, np.round(np.asarray(getattr(r,f)),5))
