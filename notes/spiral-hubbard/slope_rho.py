import sys
from pathlib import Path
import numpy as np, jax.numpy as jnp
from defuqumat.forces.spiral import compute_spiral_gradient
from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.scf import Calculation, run_scf
from defuqumat.system import build_system
ROOT = Path("/u/40/ladovj1/data/Documents/programs/claude/defuqumat")
dataset, withU = sys.argv[1], sys.argv[2] == "U"
text = (ROOT/f"tests/data/qe/o-chain-spiral-{dataset}.in").read_text().replace("ecutrho = 200.0", f"ecutrho = {sys.argv[3]}")
if withU: text += "HUBBARD {atomic}\nU O-2p 4.0\n"
s = build_system(parse_pw_input(text))
p = tuple(read_upf(ROOT/"tests/data/pseudo"/x.pseudo_file) for x in s.structure.species)
SCF = dict(conv_thr=1e-12, mixing_beta=0.3, max_iterations=400)
c = Calculation(s, p)
r = run_scf(s, p, calculation=c, **SCF)
g = compute_spiral_gradient(c, r, k_batch=None).gradient[2]
print(dataset, "U" if withU else "noU", "dE/dq_z", g, flush=True)
for delta in (0.005, 0.0025):
    es = []
    for step in (+delta, -delta):
        q = np.asarray(s.spiral_q, float); q[2] += step
        m = c.at_spiral_q(jnp.asarray(q), rebuild_basis=False)
        rr = run_scf(m.system, p, calculation=m, **SCF); assert rr.converged
        es.append(rr.total_energy)
    d = (es[0]-es[1])/(2*delta)
    print(f"  delta={delta}: diff-grad {d-g:.4e}", flush=True)
