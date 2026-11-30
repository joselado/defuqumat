"""A fast pin for the place where the library applies s_a s_b (the review, 2026-11-30).

``exchange_result`` multiplies ``X_ab`` by ``s_a s_b`` (``workflows/exchange.py``, ``j_r`` and
``jq``). The fast file applies the signs itself on the raw ``X`` (``_check``, the two-site
model, the ring), and its result-object tests are on parallel moments or check consistency
only, so the mutation "no s_a s_b in exchange_result" survives it (``mutations_signs.log``).
This script is the missing assertion: on the equal-channel model of the unit file (antiparallel
sites) ``ExchangeResult.couplings`` against the supercell's Richardson value, whose signs come
from the supercell. It prints what the assertion reads now and what it would read without the
factor.

    PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage5/review_checks/sign_pin.py
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
spec = importlib.util.spec_from_file_location("test_exchange", ROOT / "tests/unit/test_exchange.py")
t = importlib.util.module_from_spec(spec)
sys.modules["test_exchange"] = t
spec.loader.exec_module(t)
import defuqumat
from defuqumat.wannier.exchange import real_space
from defuqumat.workflows.exchange import exchange_result

print("defuqumat from", defuqumat.__file__)
pairs = [(0, 1, (0, 0, 0)), (0, 1, (1, 1, 0)), (0, 0, (1, 0, 0))]
for vertex in ("onsite", "bond"):
    rows = t._check(t._AF_MODEL, t._AF_CELLS, t._AF_SLICES, 2.5, 0.2, 0, pairs, vertex=vertex)
    model = rows[0][4]
    result = exchange_result(model, (0, 1), np.array([[0.0, 0.0, 0.0], [0.3, 0.2, 0.45]]),
                             np.array([[1.0, 0.1, 0.0], [0.0, 1.3, 0.2], [0.1, 0.0, 1.7]]))
    x = real_space(model.x, model.qgrid, model.divisions).real
    grid = [tuple(g) for g in result.grid]
    for (a, b, r), (_, richardson, _, sign, _) in zip(pairs, rows):
        ir = grid.index(r)
        print(f"{vertex:6s} {str((a, b, r)):20s} supercell {richardson:+.9f} (s_a s_b {sign:+.0f})  "
              f"result.couplings {result.couplings[ir, a, b]:+.9f}  without the factor {x[ir, a, b]:+.9f}  "
              f"mean over q of jq_mesh (it is J_ab(R = 0)) {'-' if a == b else format(result.jq_mesh[:, a, b].mean().real, '+.9f')}")
