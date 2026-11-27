"""Run several steps in sequence under one py1.sh lock.

Usage: chain.py <step> [<step> ...], a step being ``<mode>:<cell>`` for the
harness (output to ``<mode>-<cell>.log`` beside this file) or
``pytest:<name>:<arg> <arg> ...`` (output to ``pytest-<name>.log``). A step that
fails does not stop the next one.
"""

import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

for step in sys.argv[1:]:
    if step.startswith("pytest:"):
        _, name, args = step.split(":", 2)
        command = [sys.executable, "-m", "pytest", *shlex.split(args)]
        log = HERE / f"pytest-{name}.log"
    else:
        mode, cell = step.split(":")
        command = [sys.executable, str(HERE / "harness.py"), mode, cell]
        log = HERE / f"{mode}-{cell}.log"
    with open(log, "w") as out:
        code = subprocess.run(command, stdout=out, stderr=subprocess.STDOUT).returncode
    print(f"{step}: exit {code}", flush=True)
