import sys, time, warnings; warnings.simplefilter("ignore")
import numpy as np
from pathlib import Path
F=Path(sys.argv[1])
from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.system import build_system
from defuqumat.workflows.sublattice import relax_sublattice_angle
cons=(F/"tests/data/qe/fe2-canted-nosoc.in").read_text().replace("    nosym = .true.\n","    nosym = .true.\n    constrained_magnetization = 'atomic fsm direction'\n    lambda = 0.02\n")
s=build_system(parse_pw_input(cons+"STARTING_MOMENTS\n  1.868 0 0\n  0 1.868 0\n")); ps=tuple(read_upf(F/"tests/data/pseudo"/x.pseudo_file) for x in s.structure.species)
t=time.time()
r=relax_sublattice_angle(s,ps,[1],axis=(0,0,1),step=np.radians(20),torque_tol=1e-4,max_steps=10,conv_thr=1e-9,mixing_mode="adaptive",mixing_beta=0.05,max_iterations=200)
print(f"converged={r.converged} angle={np.degrees(r.angle):.4f} deg torque={r.torque:.2e} E={r.energy:.10f} {time.time()-t:.0f}s")
for phi,E,g in r.history: print(f"  phi={np.degrees(phi):9.4f}  E={E:.10f}  dE/dphi={g:+.6f}")
m=np.asarray(r.result.site_moments); print("final moments", np.round(m,4).tolist())
