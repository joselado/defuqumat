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
def report(label,r,t):
    m=np.asarray(r.site_moments); c=m[0]@m[1]/np.linalg.norm(m[0])/np.linalg.norm(m[1])
    B=np.asarray(r.magnetic_field.atomic) if r.magnetic_field is not None and r.magnetic_field.atomic is not None else np.zeros((2,3))
    tz=[float(np.cross(m[i],B[i])[2]) for i in range(2)]
    print(f"{label}: conv={r.converged} it={r.iterations} {time.time()-t:.0f}s E={r.total_energy:.10f} angle={np.degrees(np.arccos(np.clip(c,-1,1))):.4f} |m|={np.round(np.linalg.norm(m,axis=1),4).tolist()} (m x B)_z={tz} res={np.round(np.asarray(r.site_residuals),5).tolist() if getattr(r,'site_residuals',None) is not None else None}", flush=True)
    return r
c2=np.cos(np.radians(92)); s2=np.sin(np.radians(92))
t=time.time(); s,ps=sysof(cons,"  1.868 0 0\n  0 1.868 0\n"); a=report("A held x,y (90)", run_scf(s,ps,**opt), t)
t=time.time(); s,ps=sysof(cons,f"  1.868 0 0\n  {1.868*c2} {1.868*s2} 0\n"); b=report("B held x,92deg", run_scf(s,ps,starting_from=a,**opt), t)
print("finite difference dE/dphi (Ry/rad):", (b.total_energy-a.total_energy)/np.radians(2.0), flush=True)
t=time.time(); s,ps=sysof(base,"  0 1.868 0\n  0 1.868 0\n"); fm=run_scf(s,ps,conv_thr=1e-9)
t=time.time(); s,ps=sysof(cons,"  1.868 0 0\n  0 0 0\n"); report("C atom 0 held x, atom 1 free, from FM along y", run_scf(s,ps,starting_from=fm,**opt), t)
