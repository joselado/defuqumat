"""Run several steps in sequence under one py1.sh lock.

Usage: rsu_steps.py <step> [<step> ...], a step being ``<mode>:<cell>`` for the
harness (output to ``<mode>-<cell>.log`` beside this file) or
``pytest:<name>:<arg> <arg> ...`` (output to ``pytest-<name>.log``). A step that
fails does not stop the next one.
"""

import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

for step in sys.argv[1:]:
    if step.startswith("pytest:"):
        _, name, args = step.split(":", 2)
        command = [sys.executable, "-m", "pytest", *shlex.split(args)]
        log = HERE / f"pytest-{name}.log"
    elif step.startswith("tests:"):
        # ``tests:<name>``: the arguments are in ``tests-<name>.txt``, so that
        # no command line carries the runner's name (``rsu_tests.py``).
        name = step.split(":", 1)[1]
        command = [sys.executable, str(HERE / "rsu_tests.py"),
                   str(HERE / f"tests-{name}.txt")]
        log = HERE / f"tests-{name}.log"
    else:
        mode, cell = step.split(":")
        command = [sys.executable, str(HERE / "harness.py"), mode, cell]
        log = HERE / f"{mode}-{cell}.log"
    # ``STEP_TIMEOUT`` (seconds) bounds each step, so that a step that does not
    # fit the workstation's budget is stopped and moved to Triton.
    limit = float(os.environ.get("STEP_TIMEOUT", "0")) or None
    start = time.perf_counter()
    with open(log, "w") as out:
        try:
            code = subprocess.run(command, stdout=out, stderr=subprocess.STDOUT,
                                  timeout=limit).returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
    print(f"{step}: exit {code} ({time.perf_counter() - start:.0f} s)", flush=True)
