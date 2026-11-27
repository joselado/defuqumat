"""The lock cell of OPEN.md Part XXXIII item 1, under each startingwfc.

Bismuthene of ``tests/data/qe/bismuthene-epsilon-us-soc.in`` rewritten by the I3
harness (``input_text``): the scalar ultrasoft dataset, ``nspin = 1``, fixed
occupations, 4x4x1, ``conv_thr = 1e-14``, ``memory_mode = 'speed'``, at the
cutoffs asked (12/96 Ry is the cell of the record). Each arm runs the default
``nbnd`` (= nocc = 15, below the 18 atomic orbitals) under the values asked.

Usage: lock.py ARMS [ECUT] [STARTINGWFC,...] [NBND]
       lock.py scalar,scalar-lda 12,96 atomic+random,atomic
"""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "notes" / "incompat" / "I3-debug"))

import numpy as np  # noqa: E402

import defuqumat  # noqa: E402
import harness as H  # noqa: E402

print(f"defuqumat from {defuqumat.__file__}", flush=True)

arms = sys.argv[1].split(",")
ecut = [float(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [12.0, 96.0]
starts = sys.argv[3].split(",") if len(sys.argv) > 3 else ["atomic+random", "atomic"]
nbnd = int(sys.argv[4]) if len(sys.argv) > 4 else None
for arm in arms:
    text = H.input_text(arm, ecut, None)
    for start in starts:
        t0 = time.time()
        extra = {} if nbnd is None else {"nbnd": nbnd}
        c = H.calculator(text, 1e-14, 300, startingwfc=start, **extra)
        r = c.get_scf()
        e = np.asarray(r.eigenvalues)
        print(f"{arm} {ecut} nbnd {e.shape[-1]} startingwfc {start}: "
              f"E = {r.total_energy:.10f} Ry, {r.iterations} it, "
              f"accuracy {r.accuracy:.2e}, converged {r.converged}, "
              f"{time.time() - t0:.0f} s, peak {H.peak_gb():.2f} GB", flush=True)
        del c, r
