"""Stage 2, the runs after the second read (REVIEW.md F2, F3, F6, F8), one per call.

    python -u notes/spin-orbital/stage2/after_review.py MODE

MODE is ``named`` (F6), ``card`` (F3), ``length_group`` and ``length_nosym`` (F2), or
``lam1_tight`` and ``lam4_tight`` (F8). Each writes ``runs/after_MODE.json`` and prints
what it is compared with. The runners are ``tests/regression/held_orbital_checks.py``,
which the slow file calls.
"""
import json
import os
import sys
import time

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
from tests.regression import held_orbital_checks as checks  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")
L = lambda n: json.load(open(os.path.join(RUNS, n + ".json")))  # noqa: E731

mode = sys.argv[1]
start = time.time()
if mode == "named":
    rec = checks.run_named_start()
    ref = L("k2_held30_l1")
    print("warned:", rec["warned"])
    print("against k2_held30_l1 (dE, remainder after g.dtau):", checks.check_same_state(ref, rec))
elif mode == "card":
    reference = np.load(os.path.join(RUNS, "k2_free30.npz"))["ns"]
    rec = checks.run_card(reference=reference)
    print("free", rec["free_value"], "target", rec["target"], "held", rec["held_value"],
          "moved", (rec["held_value"] - rec["free_value"]) / (rec["target"] - rec["free_value"]),
          "E - E(free)", rec["energy_Ry"] - L("k2_free30")["energy_Ry"])
elif mode.startswith("length_"):
    rec = checks.run((0.0, 0.0), 1.0, group=mode.endswith("group"), frozen=True, length=0.8)
elif mode.startswith("lam"):
    lam = {"lam1_tight": 1.0, "lam4_tight": 4.0}[mode]
    rec = checks.run((30.0, 30.0), lam, conv_thr=1e-13)
else:
    raise SystemExit(f"unknown mode {mode}")
rec["wall_s"] = time.time() - start
print(json.dumps({k: v for k, v in rec.items() if k not in ("sheet",)}, indent=1, default=str))
with open(os.path.join(RUNS, f"after_{mode}.json"), "w") as fh:
    json.dump(rec, fh, indent=1, default=str)
print("DONE", flush=True)
