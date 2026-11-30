"""D: the read-out on the recorded ns of the Stage 1.0 runs (no SCF)."""
import sys, os
from types import SimpleNamespace
import numpy as np
import defuqumat
print("defuqumat:", defuqumat.__file__)
from defuqumat.io.pwin import parse_pw_input
from defuqumat.system.builder import build_system
from defuqumat.hubbard.orbitals import OrbitalBasis, orbital_order, _reference_from_ns
WT = sys.argv[1]
W = 5
CUBIC = np.diag([1.0, 0, 0, 1.0, 0])
feo = build_system(parse_pw_input(open(os.path.join(WT, "docs/figures/dft-plus-u_feo/feo.in")).read()))
basis = OrbitalBasis.build(feo, {2: 2, 3: 2}, {2: CUBIC, 3: CUBIC})
setup = SimpleNamespace(types=[0, 1], atoms=[2, 3], noncolin=False,
                        species=[SimpleNamespace(l=2)] * 2, nslot=2, ldmx=W, ldims=[W, W])
t2g, eg = basis.doublets(2)
a1g = next(k for k, m in enumerate(basis.multiplets[2]) if m.dimension == 1)
print("multiplet indices: t2g", t2g, "eg", eg, "a1g", a1g)
for run in "abcd":
    f = os.path.join(WT, f"notes/spin-orbital/stage1/four_k2_{run}.npz")
    with np.load(f) as h:
        keys = h.files
        ns = h["ns"] if "ns" in keys else None
    if ns is None:
        print(run, "keys", keys); continue
    order = orbital_order(ns, setup, basis)
    for atom in (2, 3):
        m = order[atom]["minority"]
        key = (min(t2g, a1g), max(t2g, a1g))
        blk = m.blocks[key]
        print(f" run {run} atom {atom}: fillings {np.round(m.fillings, 3)}, tau t2g {np.round(m.tau[t2g], 3)},"
              f" theta {m.theta[t2g]}, between copies {np.round(list(m.between_copies.values()), 3)},"
              f" a1g-E block {np.round(blk.ravel(), 3)}")
    # the basis with this run's own ns as the reference
    try:
        own = OrbitalBasis.build(feo, {2: 2, 3: 2}, _reference_from_ns(ns, setup))
        d0, d1 = own.doublets(2)
        print(f"   own reference: residual removed {own.reference_residual:.3f}, copy eigenvalues",
              [round(own.multiplets[2][k].reference, 3) for k in (d0, d1)],
              " overlap of own a (copy 0) with cubic t2g a / eg a:",
              round(float(own.vectors[2][d0][:, 0] @ basis.vectors[2][t2g][:, 0]), 3),
              round(float(own.vectors[2][d0][:, 0] @ basis.vectors[2][eg][:, 0]), 3))
        o2 = orbital_order(ns, setup, own)[2]["minority"]
        print("   own basis: tau", {k: tuple(np.round(v, 3)) for k, v in o2.tau.items()},
              "between", np.round(list(o2.between_copies.values()), 3))
    except ValueError as e:
        print("   own reference refused:", str(e)[:120])
