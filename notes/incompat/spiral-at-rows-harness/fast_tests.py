"""The fast tests of the files this change touches, one pytest process per group, under one py1.sh lock.

    PYTHONPATH=$PWD DEFUQUMAT_QE_ROOT=... py1.sh notes/incompat/spiral-at-rows-harness/fast_tests.py

Each group's tail goes to ``fast-tests.log`` beside this file. Never ``-m slow``.
"""

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
GROUPS = [
    ["tests/unit/test_row_subset.py", "tests/unit/test_spinor_refusals.py"],
    ["tests/unit/test_stress_machinery.py", "tests/unit/test_moved_cell_routes.py"],
    ["tests/unit/test_parallel.py"],
    ["tests/unit/test_chunked_gradient.py", "tests/unit/test_fft_layout.py",
     "tests/unit/test_stream_chunk_views.py"],
    ["tests/unit/test_magnetic_fields.py", "tests/unit/test_response_route.py"],
    ["tests/unit/test_walked_third_order.py", "tests/unit/test_berryfield.py"],
]
groups = GROUPS if len(sys.argv) < 2 else [GROUPS[int(i)] for i in sys.argv[1:]]

with open(HERE / "fast-tests.log", "a") as log:
    for files in groups:
        t0 = time.time()
        run = subprocess.run(
            [sys.executable, "-m", "pytest", "-m", "not slow", "-rfEs", "-q",
             "-p", "no:cacheprovider", *files],
            capture_output=True, text=True)
        tail = "\n".join((run.stdout + run.stderr).strip().splitlines()[-25:])
        log.write(f"=== {' '.join(files)} (exit {run.returncode}, "
                  f"{time.time() - t0:.0f} s)\n{tail}\n\n")
        log.flush()
        print(f"{' '.join(files)}: exit {run.returncode}, {time.time() - t0:.0f} s",
              flush=True)
