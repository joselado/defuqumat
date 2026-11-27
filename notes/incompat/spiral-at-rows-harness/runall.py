"""Run identity.py (and pools.py) for a list of jobs, one child process each, under one py1.sh lock.

    PYTHONPATH=$PWD py1.sh notes/incompat/spiral-at-rows-harness/runall.py <script>:<cell>[:control] ...

Each child's output goes to ``<cell>[-<control>][-pools].log`` beside this file.
"""

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

for job in sys.argv[1:]:
    script, *args = job.split(":")
    stem = "-".join(args) + ("-pools" if script == "pools" else "")
    log = HERE / f"{stem}.log"
    t0 = time.time()
    with open(log, "w") as out:
        code = subprocess.call([sys.executable, str(HERE / f"{script}.py"), *args],
                               stdout=out, stderr=subprocess.STDOUT)
    print(f"{job}: exit {code}, {time.time() - t0:.0f} s -> {log.name}", flush=True)
