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
opt=dict(conv_thr=1e-9, mixing_mode="adaptive", mixing_beta=0.05, max_iterations=200)
s,ps=sysof(base,"  0 1.868 0\n  0 1.868 0\n"); fm=run_scf(s,ps,conv_thr=1e-9)
print(f"FM along y: E={fm.total_energy:.10f}", flush=True)
c,sn=np.cos(np.radians(100)),np.sin(np.radians(100))
for label,rows in (("atom 0 held 10 deg off y, atom 1 free",f"  {1.868*c} {1.868*sn} 0\n  0 0 0\n"),("both held 10 deg off y",f"  {1.868*c} {1.868*sn} 0\n  {1.868*c} {1.868*sn} 0\n")):
    s,ps=sysof(cons,rows); t=time.time(); r=run_scf(s,ps,starting_from=fm,**opt)
    m=np.asarray(r.site_moments); ang=np.degrees(np.arctan2(m[:,1],m[:,0]))
    print(f"{label}: conv={r.converged} it={r.iterations} {time.time()-t:.0f}s E={r.total_energy:.10f} dE vs FM {r.total_energy-fm.total_energy:+.2e} angles {np.round(ang,4).tolist()} |m| {np.round(np.linalg.norm(m,axis=1),4).tolist()} residuals {np.round(np.asarray(r.site_residuals),5).tolist()}", flush=True)
