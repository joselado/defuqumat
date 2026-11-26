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
def sysof(text,rows):
    s=build_system(parse_pw_input(text+"STARTING_MOMENTS\n"+rows)); return s, tuple(read_upf(F/"tests/data/pseudo"/x.pseudo_file) for x in s.structure.species)
s,ps=sysof(base,"  0 1.868 0\n  0 1.868 0\n"); a=run_scf(s,ps,conv_thr=1e-8)
print("FM along y: conv",a.converged,"it",a.iterations,"moments",np.round(np.asarray(a.site_moments),4).tolist(),"E",f"{a.total_energy:.8f}",flush=True)
for label,rows in (("atom 0 held 10deg, atom 1 free","  0.17365 0.98481 0\n  0 0 0\n"),("both held 10deg","  0.17365 0.98481 0\n  0.17365 0.98481 0\n")):
    s,ps=sysof(cons,rows); t=time.time(); b=run_scf(s,ps,conv_thr=1e-8,starting_from=a)
    print(label,": conv",b.converged,"it",b.iterations,f"{time.time()-t:.0f}s","moments",np.round(np.asarray(b.site_moments),4).tolist(),"E",f"{b.total_energy:.8f}","residuals",np.round(np.asarray(b.site_residuals),5).tolist(),flush=True)
