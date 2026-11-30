"""What tests/unit/test_exchange.py measures against its bounds (the review, 2026-11-30).

For every case and vertex of ``test_the_formula_is_the_curvature_of_the_supercell``: the
module's J, the distance of the Richardson value (bound 1e-7 absolute), and the two ratios.
A bound is a test only where it is small against |J|.

    PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage5/review_checks/bounds_of_the_unit_file.py
"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
spec = importlib.util.spec_from_file_location("test_exchange", ROOT / "tests/unit/test_exchange.py")
t = importlib.util.module_from_spec(spec)
sys.modules["test_exchange"] = t
spec.loader.exec_module(t)
import defuqumat
print("defuqumat from", defuqumat.__file__)

for vertex in ("onsite", "bond"):
    for case in sorted(t._CASES):
        h, cells, slices, nelec, sigma, ngauss = t._CASES[case]
        pairs = t._PAIRS if h is t._MODEL else [(0, 1, (0, 0, 0)), (0, 0, (1, 0, 0)), (0, 1, (1, 1, 0))]
        rows = t._check(h, cells, slices, nelec, sigma, ngauss, pairs, vertex=vertex)
        for pair, (j, rich, errors, sign, _) in zip(pairs, rows):
            ratios = (errors[0] / errors[1], errors[1] / errors[2])
            skipped = abs(errors[2]) <= 2e-5 * abs(j)
            print(f"{vertex:6s} {case:28s} {str(pair):22s} J {j:+.6e}  |Rich - J| {abs(rich - j):.1e} "
                  f"({abs(rich - j) / abs(j):.1e} rel)  s_a s_b {sign:+.0f}  ratios {ratios[0]:.3f} {ratios[1]:.3f}"
                  f"{'  (ratios not asserted)' if skipped else ''}")
