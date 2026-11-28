"""Third read: the named fix of (b) as an in-process mutant of kpm_setup, five reads.

The early refusal is disabled and the test moves after the fresh Calculation: refuse where the
constructor's own wedge check does not run (not use_symmetry), on is_reduced or, for a list with
no grid recorded, on not covers_a_whole_grid.
"""
import inspect
import sys
import textwrap
import warnings
from pathlib import Path

import numpy as np
import pytest

import defuqumat

print("defuqumat:", defuqumat.__file__, flush=True)
ROOT = Path(defuqumat.__file__).resolve().parents[1] / "tests"
sys.path.insert(0, str(ROOT / "unit"))
import test_kpm_spiral as fast  # noqa: E402
from test_spiral_symmetry import ZIGZAG  # noqa: E402

import defuqumat.kpm.bounds as bounds  # noqa: E402
from defuqumat.kpm import dos  # noqa: E402
from defuqumat.system.kpoints import KPoints  # noqa: E402

source = textwrap.dedent(inspect.getsource(dos.kpm_setup))
OLD1 = "        if is_reduced(kpoints):"
OLD2 = "        calculation = Calculation(system, pseudos, k_batch=k_batch)\n"
NEW2 = OLD2 + (
    "        if kpoints is not None and calculation.spiral and not calculation.use_symmetry:\n"
    "            from defuqumat.system.kpoints import covers_a_whole_grid, is_reduced\n"
    "            if is_reduced(kpoints) or (kpoints.grid is None and not covers_a_whole_grid(\n"
    "                    kpoints, system.cell)):\n"
    "                raise NotImplementedError(SPIRAL_REDUCED_KPOINTS_REFUSED)\n")
assert source.count(OLD1) == 1 and source.count(OLD2) == 1
exec(compile(source.replace(OLD1, "        if False:").replace(OLD2, NEW2), "<named fix>", "exec"),
     dos.__dict__)


def attempt(label, call):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            call()
        print(f"{label}: RAN", flush=True)
    except Exception as error:  # noqa: BLE001
        print(f"{label}: [{type(error).__name__}] {str(error)[:110]}", flush=True)


def setup(calc, density, kpoints):
    return dos.kpm_setup(calc.system, calc.pseudos, density, kpoints=kpoints, calculation=calc,
                         trace="dos")


zz = fast._from_text(ZIGZAG.replace("ecutwfc = 25.0", "ecutwfc = 4.0"))
zd = zz.starting_density()
attempt("1 zigzag, its own wedge", lambda: setup(zz, zd, zz.system.kpoints))
calc, density, _, _ = fast._cell("c2")
cell = calc.system.cell
halved = KPoints.automatic((1, 1, 4), (0, 0, 0), cell, rotations=np.eye(3, dtype=int)[None])
attempt("2 c2, halved by time reversal", lambda: setup(calc, density, halved))
whole = KPoints.automatic((1, 1, 4), (0, 0, 1), cell)
crystal = np.asarray(whole.crystal(cell))
keep = crystal[:, 2] % 1.0 < 0.5
part = KPoints.from_crystal(crystal[keep], np.ones(int(keep.sum())), cell)
attempt("3 c2, the equal-weight list", lambda: setup(calc, density, part))
attempt("4 c2, its own whole grid", lambda: setup(calc, density, calc.system.kpoints))
attempt("5 c2, the shifted whole grid", lambda: setup(calc, density, whole))
single = KPoints.from_crystal([[0.0, 0.0, 0.2]], [1.0], cell)
attempt("6 c2, one point off Gamma (the cost)", lambda: setup(calc, density, single))
# the commit's own fast tests on the fixed route
patch = pytest.MonkeyPatch()


def forbidden(*args, **kwargs):
    raise AssertionError("a refused call reached the recursion")


patch.setattr(bounds, "spectral_interval", forbidden)
patch.setattr(dos, "spectral_interval", forbidden)
attempt("test_what_a_spiral_kpm_trace_still_refuses",
        lambda: fast.test_what_a_spiral_kpm_trace_still_refuses(patch, None))
patch.undo()
attempt("test_the_kpoints_route_of_a_spiral", fast.test_the_kpoints_route_of_a_spiral)
