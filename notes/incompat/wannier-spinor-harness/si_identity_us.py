"""Identity, ultrasoft (Si.pz-n-rrkjus_psl.0.1, 30/240 Ry, 3x3x3 mesh): spinor = scalar twice.

usage: si_identity.py <wannier conv_thr> [shared|own]
shared: the spinor run takes the scalar SCF's density (same array), own: its own SCF.
"""
import sys
import time

import defuqumat

print("defuqumat from", defuqumat.__file__, flush=True)
import numpy as np

from defuqumat import Calculator
from defuqumat.units import RY_TO_EV
from defuqumat.workflows.wannier import run_wannier

PSEUDO = "/u/40/ladovj1/data/Documents/programs/claude/defuqumat/.claude/worktrees/agent-a3ff38f5f500f8b16/tests/data/pseudo"
conv = float(sys.argv[1])
mode = sys.argv[2] if len(sys.argv) > 2 else "shared"


def text(extra):
    return f"""&control
 calculation='scf'
/
&system
 ibrav=2, celldm(1)=10.2, nat=2, ntyp=1, ecutwfc=30.0, ecutrho=240.0 {extra}
/
&electrons
 conv_thr=1.0d-12
/
ATOMIC_SPECIES
 Si 28.086 Si.pz-n-rrkjus_psl.0.1.UPF
ATOMIC_POSITIONS {{crystal}}
Si -0.125 -0.125 -0.125
Si  0.125  0.125  0.125
K_POINTS {{automatic}}
 4 4 4 0 0 0
"""


BONDS = ["f=0,0,0:s", "f=0,0,0.5:s", "f=0,0.5,0:s", "f=0.5,0,0:s"]
engine = dict(num_iter=60)  # conv_window -1: every step runs, the same count in both
t0 = time.time()
scalar = Calculator.from_text(text(""), pseudo_dir=PSEUDO)
rs = scalar.get_scf()
spinor = Calculator.from_text(text(", noncolin=.true."), pseudo_dir=PSEUDO)
print("scalar density", np.shape(rs.density), f"{time.time() - t0:.1f} s", flush=True)
if mode == "own":
    rn = spinor.get_scf()
    density = rn.density
    print("spinor density", np.shape(density), "max |n_nc - n|",
          float(np.max(np.abs(np.asarray(density)[0] - np.asarray(rs.density)[0]))),
          f"E: {float(rs.total_energy):.12f} {float(rn.total_energy):.12f}")
else:
    density = rs.density
w1 = run_wannier(scalar.system, scalar.pseudos, rs.density, num_wann=4, projections=BONDS,
                 divisions=(3, 3, 3), symmetry=False, engine_options=engine, conv_thr=conv)
w2 = run_wannier(spinor.system, spinor.pseudos, density, num_wann=8, projections=BONDS,
                 divisions=(3, 3, 3), symmetry=False, engine_options=engine, conv_thr=conv)
print(f"runs done, {time.time() - t0:.1f} s; spinors flags {w1.spinors} {w2.spinors}")
a2 = w1.spread_terms_angstrom2(), w2.spread_terms_angstrom2()
print("scalar terms", {k: f"{v:.10f}" for k, v in a2[0].items()})
print("spinor terms", {k: f"{v:.10f}" for k, v in a2[1].items()})
print("spinor/2 - scalar:", {k: f"{a2[1][k] / 2 - a2[0][k]:.2e}" for k in a2[0]})
s1, s2 = w1.spreads_angstrom2, w2.spreads_angstrom2
print("spreads scalar", s1)
print("spreads spinor", s2)
print("max |spread(up) - scalar|, |spread(down) - scalar| (A^2):",
      f"{np.max(np.abs(s2[0::2] - s1)):.2e}", f"{np.max(np.abs(s2[1::2] - s1)):.2e}")
print("max |centre(up) - scalar| (A):",
      f"{np.max(np.abs(w2.centres_angstrom[0::2] - w1.centres_angstrom)):.2e}")
assert np.array_equal(w1.rvectors, w2.rvectors)
h1, h2 = w1.hoppings * RY_TO_EV, w2.hoppings * RY_TO_EV
print("hoppings shape", h1.shape, h2.shape, "max |H| (eV)", float(np.max(np.abs(h1))))
up, dn = slice(0, None, 2), slice(1, None, 2)
print("max |H_uu(R) - H(R)|, |H_dd(R) - H(R)| (eV):",
      f"{np.max(np.abs(h2[:, up, up] - h1)):.2e}", f"{np.max(np.abs(h2[:, dn, dn] - h1)):.2e}")
print("max |H_ud(R)|, |H_du(R)| (eV):",
      f"{np.max(np.abs(h2[:, up, dn])):.2e}", f"{np.max(np.abs(h2[:, dn, up])):.2e}")
print("max |e_spinor(2n) - e(n)|, (2n+1) (eV):",
      f"{np.max(np.abs(w2.eigenvalues[:, 0::2] - w1.eigenvalues)) * RY_TO_EV:.2e}",
      f"{np.max(np.abs(w2.eigenvalues[:, 1::2] - w1.eigenvalues)) * RY_TO_EV:.2e}")
print(f"total {time.time() - t0:.1f} s")
