"""E: with_seed_group end to end on hcp Co with a U; the order of the operation list."""
import sys, os, warnings
import numpy as np
import defuqumat
print("defuqumat:", defuqumat.__file__)
from defuqumat import Calculator
from defuqumat.io.pwin import parse_pw_input
from defuqumat.system.builder import build_system
from defuqumat.system.symmetry import Symmetries
from defuqumat.hubbard.orbitals import OrbitalBasis, seed_operations, seed_residual
WT = sys.argv[1]
PSEUDO = os.path.join(WT, "tests/data/pseudo")
HCP = open(os.path.join(WT, "tests/data/qe/co-hcp-anisotropy-sr.in")).read() + "HUBBARD atomic\nU Co-3d 3.0\n"
calc = Calculator.from_text(HCP, PSEUDO, announce=False)
cal = calc.calculation
ns = np.asarray(cal.starting_ns())
print("hcp Co + U: nsym in force", cal.symmetries.nsym, " residual of starting_ns under it:", seed_residual(cal, ns))
for what, fn in (("seed_operations", lambda: seed_operations(cal, ns)),
                 ("with_seed_group", lambda: calc.with_seed_group(ns))):
    try:
        out = fn()
        print(what, "->", len(out) if isinstance(out, tuple) else out.calculation.symmetries.nsym)
    except ValueError as e:
        print(what, "raises:", str(e)[:160])

# the order of the operation list: FeO group shuffled
W = 5
CUBIC = np.diag([1.0, 0, 0, 1.0, 0])
feo = build_system(parse_pw_input(open(os.path.join(WT, "docs/figures/dft-plus-u_feo/feo.in")).read()))
g = feo.symmetry_group(parent=True)
ref = OrbitalBasis.build(feo, {2: 2, 3: 2}, {2: CUBIC, 3: CUBIC})
def describe(b):
    return [(m.dimension, m.copy, round(m.reference, 3)) for m in b.multiplets[2]]
print("list order as built:", describe(ref))
rng = np.random.default_rng(0)
seen = set()
for trial in range(12):
    order = rng.permutation(g.nsym)
    sh = Symmetries(rotations=tuple(g.rotations[s] for s in order),
                    translations=tuple(g.translations[s] for s in order))
    b = OrbitalBasis.build(feo, {2: 2, 3: 2}, {2: CUBIC, 3: CUBIC}, group=sh)
    d = tuple(describe(b))
    # the vectors, matched by (dimension, reference)
    worst = 0.0
    for k, m in enumerate(b.multiplets[2]):
        k0 = next(j for j, m0 in enumerate(ref.multiplets[2])
                  if m0.dimension == m.dimension and abs(m0.reference - m.reference) < 1e-6)
        worst = max(worst, float(np.abs(b.vectors[2][k] - ref.vectors[2][k0]).max()))
    if d not in seen:
        seen.add(d)
        print("  shuffled:", d, " vectors equal to", worst,
              " axes", np.round(b.frames[2].reflection_axis, 3), np.round(b.frames[2].turn_axis, 3))
print("distinct multiplet orders over 12 shuffles of the list:", len(seen))
