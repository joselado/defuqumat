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
    # 6, 7, 8: after the advisor's review
    ["tests/unit/test_row_subset.py"],
    ["tests/regression/test_berryfield.py", "tests/regression/test_streamed_response.py",
     "tests/regression/test_streamed_strain.py"],
    # imports the slow file and runs nothing
    ["--collect-only", "tests/regression/test_spiral_walk.py",
     "tests/unit/test_parallel.py::test_pooled_spiral_forces_and_stress_reproduce_one_process"],
]
groups = GROUPS if len(sys.argv) < 2 else [GROUPS[int(i)] for i in sys.argv[1:]]

if "8" in sys.argv[1:]:
    # The scripts the slow pooled test and pools.py hand to child processes are
    # strings, which collection does not compile; compile them here.
    sys.path.insert(0, str(HERE.parents[2]))
    from tests.unit.test_parallel import SPIRAL_FORCE_SCRIPT

    compile(SPIRAL_FORCE_SCRIPT, "SPIRAL_FORCE_SCRIPT", "exec")
    sys.path.insert(0, str(HERE))
    from pools import SCRIPT

    compile(SCRIPT, "pools.SCRIPT", "exec")
    print("the child scripts compile", flush=True)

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
