"""Check 3: trigonal Se with SOC, spreads and interpolated bands against the direct bands
on G-M-K-G-A, beside the scalar-relativistic twin (Se.pbe-nc-sg15, no spinors) on the
same 4x4x4 mesh.

usage: check3.py <num_iter>
"""
import dataclasses
import sys
import time

import defuqumat

print("defuqumat from", defuqumat.__file__, flush=True)
import numpy as np

from defuqumat import Calculator
from defuqumat.units import RY_TO_EV
from defuqumat.workflows.topology import _source

PSEUDO = "/u/40/ladovj1/data/Documents/programs/claude/defuqumat/.claude/worktrees/agent-a3ff38f5f500f8b16/tests/data/pseudo"
niter = int(sys.argv[1])


def text(dataset, extra):
    return f"""&control
 calculation='scf'
/
&system
 ibrav=4, celldm(1)=8.2509, celldm(3)=1.1345, nat=3, ntyp=1, ecutwfc=20.0 {extra}
/
&electrons
 conv_thr=1.0d-12, mixing_beta=0.5
/
ATOMIC_SPECIES
 Se 78.97 {dataset}
ATOMIC_POSITIONS (crystal)
 Se  0.2254  0.0000  0.333333333333
 Se  0.0000  0.2254  0.666666666667
 Se -0.2254 -0.2254  0.000000000000
K_POINTS (automatic)
 4 4 4 0 0 0
"""


def path(n=15):
    corners = [(0, 0, 0), (0.5, 0, 0), (1 / 3, 1 / 3, 0), (0, 0, 0), (0, 0, 0.5)]
    pts = []
    for a, b in zip(corners[:-1], corners[1:]):
        for t in np.linspace(0, 1, n, endpoint=False):
            pts.append((1 - t) * np.array(a) + t * np.array(b))
    pts.append(np.array(corners[-1]))
    return np.array(pts)


SITES = ["f=0.2254,0.0,0.333333333333:p", "f=0.0,0.2254,0.666666666667:p",
         "f=-0.2254,-0.2254,0.0:p"]
k = path()
for label, dataset, extra, nw, lo, hi, nsolve in (
        ("SOC", "Se.rel-pbe-nc-sg15.UPF", ", noncolin=.true., lspinorb=.true.", 18, 6, 24, 36),
        ("scalar", "Se.pbe-nc-sg15.UPF", "", 9, 3, 12, 18)):
    t0 = time.time()
    calc = Calculator.from_text(text(dataset, extra), pseudo_dir=PSEUDO)
    res = calc.get_scf()
    excl = [b for b in range(1, nsolve + 1) if not lo < b <= hi]
    w = calc.get_wannier(nw, SITES, num_bands=nw, exclude_bands=excl, divisions=(4, 4, 4),
                         symmetry=False if label == "scalar" else None,
                         engine_options=dict(num_iter=niter, conv_tol=1e-10, conv_window=3))
    terms = w.spread_terms_angstrom2()
    src = dataclasses.replace(_source(calc.system, calc.pseudos, res.density, hi, hi + 4, 1e-12,
                                      None), gap_tol=0.0)
    direct = np.asarray(src.states(k).energies)[:, lo:hi] * RY_TO_EV
    interp = w.bands_ev(k)
    err = np.abs(interp - direct)
    on_mesh = np.max(np.abs(w.bands(w.kpoints) - w.eigenvalues)) * RY_TO_EV
    print(f"{label}: {time.time() - t0:.0f} s, converged {w.converged} after {w.iterations}, "
          f"fallback {w.symmetry_fallback!r}")
    print(f"  terms (A^2): " + ", ".join(f"{k_}={v:.6f}" for k_, v in terms.items()))
    print(f"  spreads (A^2): {np.array2string(w.spreads_angstrom2, precision=4)}")
    print(f"  on the mesh max |e_W - e| = {on_mesh:.2e} eV; path ({len(k)} points): max "
          f"{err.max():.4f} eV, mean {err.mean():.4f} eV; band width "
          f"{direct.max() - direct.min():.3f} eV")
    if label == "SOC":
        # The SOC splitting the model must carry: e(2n) - e(2n-1) on the path, both ways.
        split_d = direct[:, 1::2] - direct[:, 0::2]
        split_w = interp[:, 1::2] - interp[:, 0::2]
        print(f"  largest Kramers splitting on the path: direct {split_d.max():.4f} eV, "
              f"Wannier {split_w.max():.4f} eV, max |difference| "
              f"{np.max(np.abs(split_d - split_w)):.4f} eV")
