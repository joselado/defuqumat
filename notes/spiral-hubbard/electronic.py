import sys
MODE = sys.argv[1]
from defuqumat.scf.driver import Calculation, spinor_s_psi
if MODE != "right":
    def wrong(self, psi, ik):
        if self.qq_so is None:
            return psi
        if MODE == "identity":
            return psi
        nk = self.system.kpoints.nk
        other = ik + nk if ik < nk else ik - nk
        return spinor_s_psi(psi, self.projectors.at_k(other),
                            self.basis.planewaves.mask[ik], self.qq_so)
    Calculation._spinor_overlap = wrong
from pathlib import Path
from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.scf import run_scf
from defuqumat.system import build_system
ROOT = Path("/u/40/ladovj1/data/Documents/programs/claude/defuqumat")
text = (ROOT/"tests/data/qe/o-chain-spiral-paw.in").read_text() + "HUBBARD {atomic}\nU O-2p 4.0\n"
s = build_system(parse_pw_input(text))
p = tuple(read_upf(ROOT/"tests/data/pseudo"/x.pseudo_file) for x in s.structure.species)
r = run_scf(s, p, conv_thr=1e-11, mixing_beta=0.3, max_iterations=300)
print(MODE, r.converged, f"{r.total_energy - r.energy_terms['ewald']:.12f}", f"E_U={r.energy_terms['hubbard']:.6e}", flush=True)
