import sys
from pathlib import Path
from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.scf import run_scf
from defuqumat.system import build_system
ROOT = Path("/u/40/ladovj1/data/Documents/programs/claude/defuqumat")
for ds in ("us", "paw"):
    for kind in ("atomic", "ortho-atomic"):
        es = []
        for tau in ("0.0", "0.33333333333333"):
            t = (ROOT/f"tests/data/qe/o-chain-spiral-{ds}.in").read_text().replace(" O 0.0 0.0 0.0", f" O 0.0 0.0 {tau}")
            t += f"HUBBARD {{{kind}}}\nU O-2p 4.0\n"
            s = build_system(parse_pw_input(t))
            p = tuple(read_upf(ROOT/"tests/data/pseudo"/x.pseudo_file) for x in s.structure.species)
            r = run_scf(s, p, conv_thr=1e-11, mixing_beta=0.3, max_iterations=300)
            es.append((r.converged, r.total_energy, r.energy_terms["hubbard"]))
        print(ds, kind, es[0][0], es[1][0], f"dE={es[1][1]-es[0][1]:.3e}", f"dE_U={es[1][2]-es[0][2]:.3e}", flush=True)
