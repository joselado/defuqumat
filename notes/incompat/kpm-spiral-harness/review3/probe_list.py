"""Third read: the equal-weight list of P2 against the whole shifted grid, on one Chebyshev interval.

The traces are sum_k w_k sum_i T_n(e_i') of the dense matrices on each k-set, as kpm_setup builds
them for kpoints= on a spiral (a fresh Calculation on for_spin(kpoints)), so the two are comparable.
"""
import sys
import warnings
from pathlib import Path

import equinox as eqx
import numpy as np

import defuqumat

print("defuqumat:", defuqumat.__file__, flush=True)
ROOT = Path(defuqumat.__file__).resolve().parents[1] / "tests"
sys.path.insert(0, str(ROOT / "unit"))
import test_kpm_spiral as fast  # noqa: E402

from defuqumat.scf.driver import Calculation  # noqa: E402
from defuqumat.system.kpoints import KPoints, covers_a_whole_grid, for_spin, is_reduced  # noqa: E402
from defuqumat.workflows.nscf import fixed_density_hamiltonians  # noqa: E402

calc, density, h, _ = fast._cell("c2")
cell = calc.system.cell


def on(kset):
    system = eqx.tree_at(lambda s: s.kpoints, calc.system, for_spin(kset, calc.system.nspin))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = Calculation(system, calc.pseudos)
    (hk,) = fixed_density_hamiltonians(c, density)
    return np.asarray(c.system.kpoints.weights), fast._dense(c, hk)


whole = KPoints.automatic((1, 1, 4), (0, 0, 1), cell)
crystal = np.asarray(whole.crystal(cell))
keep = crystal[:, 2] % 1.0 < 0.5
part = KPoints.from_crystal(crystal[keep], np.ones(int(keep.sum())), cell)
other = KPoints.from_crystal(crystal[~keep], np.ones(int((~keep).sum())), cell)
print("list z", crystal[keep][:, 2].tolist(), "is_reduced", is_reduced(part), "covers_a_whole_grid",
      covers_a_whole_grid(part, cell), flush=True)
sets = {"whole": on(whole), "list": on(part), "the other half": on(other)}
low = min(e[0] for _, s in sets.values() for e, _ in s)
high = max(e[-1] for _, s in sets.values() for e, _ in s)
centre, half, n = 0.5 * (low + high), 0.51 * (high - low), 16
traces = {name: fast._trace_reference(s, w, centre, half, n) for name, (w, s) in sets.items()}
for name, (w, _) in sets.items():
    print(f"{name}: weights {w.tolist()}, mu_0 {traces[name][0]:.4f}")
a, b, c = traces["whole"], traces["list"], traces["the other half"]
print(f"max |whole - list| over {n} moments: {np.max(np.abs(a - b)):.3e} of mu_0 {a[0]:.1f}")
print(f"max |whole - (list + other half)/2|: {np.max(np.abs(a - 0.5 * (b + c))):.3e}")
# the route on the list, in the route's own interval, against the list's dense trace there
got = fast._exact_dos(calc, density, kpoints=part)
w, s = sets["list"]
ref = fast._trace_reference(s, w, got.centre, got.half_width, got.n_moments)
print(f"route(kpoints=list) - dense trace of the list: {np.max(np.abs(got.samples[0, 0] - ref)):.3e}")
