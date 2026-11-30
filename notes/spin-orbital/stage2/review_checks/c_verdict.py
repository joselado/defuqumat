"""Review check C: what the verdict 'held' admits. No SCF.

States fed to orbital_constraint_records for the target 30 degrees on Fe1 of FeO:
89 degrees off the target, |tau| just above THETA_THRESHOLD in a random direction, the
majority flipped after the channel was resolved, and the a1g state of the Stage 1 record.

    PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage2/review_checks/c_verdict.py
"""
import os
from types import SimpleNamespace

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__)

from defuqumat.hubbard.ftm import build_constraints, orbital_constraint_records
from defuqumat.hubbard.orbitals import THETA_THRESHOLD, OrbitalBasis
from defuqumat.io.pwin import parse_pw_input
from defuqumat.system.builder import build_system

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
W = 5
CUBIC = np.diag([1.0, 0, 0, 1.0, 0])
feo = build_system(parse_pw_input(open(os.path.join(ROOT, "docs/figures/dft-plus-u_feo/feo.in")).read()))
FE1, FE2 = 2, 3
basis = OrbitalBasis.build(feo, {FE1: 2, FE2: 2}, {FE1: CUBIC, FE2: CUBIC})
setup = SimpleNamespace(types=[1, 2], atoms=[FE1, FE2], noncolin=False, nslot=2, ldmx=W,
                        ldims=(W, W), species=[None, SimpleNamespace(l=2), SimpleNamespace(l=2)])
a, b = basis.doublet_vectors(FE1, 0).T
u = basis.vectors[FE1][2][:, 0]
theta0 = np.radians(30.0)
entry = ((FE1, 1, tuple(float(x) for x in a), tuple(float(x) for x in b), float(theta0), 1.0, None),)
constraint = build_constraints(setup, (), 1.0, [], orbital=entry, nspin=2)
print("THETA_THRESHOLD =", THETA_THRESHOLD)


def state(theta, beta_deg, majority_full=True):
    beta = np.radians(beta_deg)
    v = np.cos(beta) * u + np.sin(beta) * (np.cos(theta / 2) * a + np.sin(theta / 2) * b)
    ns = np.zeros((2, 2, W, W))
    ns[1, 0] = np.outer(v, v)
    ns[0, 0] = np.eye(W) if majority_full else 0.0 * np.eye(W)
    return ns


def show(label, ns):
    (r,) = orbital_constraint_records(ns, constraint)
    theta = None if r.theta is None else round(float(np.degrees(r.theta)), 2)
    print(f"  {label:58s}: |tau| {r.length:.2e}, theta {theta}, tau_par {r.tau_par:+.2e}, "
          f"tau_perp {r.tau_perp:+.2e}, is_minority {r.is_minority}, verdict {r.verdict!r}")


show("on the target", state(theta0, 64))
show("89 degrees off the target", state(theta0 + np.radians(89), 64))
show("91 degrees off the target", state(theta0 + np.radians(91), 64))
# |tau| = sin^2 beta: 2e-3 is beta = 2.56 degrees from a1g[111]
show("a1g with |tau| = 2e-3, 80 degrees off the target", state(theta0 + np.radians(80), np.degrees(np.arcsin(np.sqrt(2e-3)))))
show("a1g with |tau| = 0.9e-3", state(theta0, np.degrees(np.arcsin(np.sqrt(0.9e-3)))))
show("the held channel has become the majority", state(theta0, 64, majority_full=False))
for name in "bcd":
    ns = np.load(os.path.join(ROOT, "notes/spin-orbital/stage1", f"four_k2_{name}.npz"))["ns"]
    show(f"state ({name}) of the Stage 1 record", ns)
