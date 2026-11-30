import sys, time, warnings; warnings.simplefilter("ignore")
import numpy as np
from pathlib import Path
F=Path(sys.argv[1])
from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.system import build_system
from defuqumat.scf.driver import run_scf
cons=(F/"tests/data/qe/fe2-canted-nosoc.in").read_text().replace("    nosym = .true.\n","    nosym = .true.\n    constrained_magnetization = 'atomic fsm direction'\n    lambda = 0.02\n")
def sysof(rows):
    s=build_system(parse_pw_input(cons+"STARTING_MOMENTS\n"+rows)); return s, tuple(read_upf(F/"tests/data/pseudo"/x.pseudo_file) for x in s.structure.species)
def angle(m):
    m=np.asarray(m); c=m[0]@m[1]/np.linalg.norm(m[0])/np.linalg.norm(m[1]); return np.degrees(np.arccos(np.clip(c,-1,1)))
s,ps=sysof("  1.868 0 0\n  0 1.868 0\n"); t=time.time(); a=run_scf(s,ps,conv_thr=1e-8)
print("held (x, y): conv",a.converged,"it",a.iterations,f"{time.time()-t:.0f}s","moments",np.round(np.asarray(a.site_moments),4).tolist(),"angle",round(angle(a.site_moments),3),"E",a.total_energy,flush=True)
s,ps=sysof("  1.868 0 0\n  0 0 0\n"); t=time.time(); b=run_scf(s,ps,conv_thr=1e-8,starting_from=a)
print("held x, atom 1 free, from (x, y): conv",b.converged,"it",b.iterations,f"{time.time()-t:.0f}s","moments",np.round(np.asarray(b.site_moments),4).tolist(),"angle",round(angle(b.site_moments),4),"E",b.total_energy,"residuals",np.asarray(b.site_residuals).tolist() if hasattr(b,'site_residuals') else None,flush=True)
