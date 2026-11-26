"""Verifier: several harnesses one after the other in one process under py1.sh (one lock).

usage: py1.sh chain.py <log> <script> [args] ; <log> <script> [args] ; ...
(the separator is a lone ';' argument). Each harness runs as a child process, so each
imports defuqumat afresh; they inherit the lock and the 4 GB scope of the parent.
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
groups, current = [], []
for arg in sys.argv[1:]:
    if arg == ";":
        groups.append(current)
        current = []
    else:
        current.append(arg)
if current:
    groups.append(current)
for log, script, *args in groups:
    start = time.time()
    with open(HERE / log, "w") as out:
        run = subprocess.run([sys.executable, str(HERE / script), *args], stdout=out,
                             stderr=subprocess.STDOUT, cwd=HERE.parents[2])
        out.write(f"exit {run.returncode} in {time.time() - start:.0f} s\n")
    print(log, run.returncode, f"{time.time() - start:.0f} s", flush=True)
