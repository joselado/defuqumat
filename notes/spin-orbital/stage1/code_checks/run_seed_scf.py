"""The SCF-level checks of Stage 1 on D22, one run per call, or the comparison.

    python -u run_seed_scf.py run c      # writes seed_scf_c.npz beside this file
    python -u run_seed_scf.py run c3
    python -u run_seed_scf.py run kept
    python -u run_seed_scf.py run full
    python -u run_seed_scf.py run warm <seed_scf_c.npz>
    python -u run_seed_scf.py run warm-newton <seed_scf_c.npz>
    python -u run_seed_scf.py compare    # reads c, c3, kept and full, prints the numbers

The functions are ``tests/regression/orbital_seed_checks.py``, which the slow
test ``tests/regression/test_orbital_seed_scf.py`` also calls.
"""
import sys
from pathlib import Path

import defuqumat

print("defuqumat from", defuqumat.__file__, flush=True)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))

from tests.regression import orbital_seed_checks as checks  # noqa: E402

if sys.argv[1] == "run":
    kind = sys.argv[2]
    start = checks.load(sys.argv[3])["ns"] if len(sys.argv) > 3 else None
    data = checks.run(kind, HERE / f"seed_scf_{kind}.npz", start_ns=start)
    print(kind, {k: v for k, v in data.items() if k not in ("ns", "seed")}, flush=True)
    print("order (tau of t2g, a1g-eg' element) per iron:", checks.order_summary(data), flush=True)
else:
    runs = {k: checks.load(HERE / f"seed_scf_{k}.npz") for k in ("c", "c3", "kept", "full")}
    for key, value in checks.compare(runs["c"], runs["c3"], runs["kept"], runs["full"]).items():
        print(f"{key}: {value}", flush=True)
