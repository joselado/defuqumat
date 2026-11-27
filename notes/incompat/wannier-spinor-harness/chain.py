"""Run several python steps one after the other under one py1.sh lock.

usage: chain.py <steps file>; each line: <log file> <script> <args...> (shell-split).
"""
import shlex
import subprocess
import sys
import time

for line in open(sys.argv[1]):
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    parts = shlex.split(line)
    log, cmd = parts[0], parts[1:]
    t0 = time.time()
    with open(log, "w") as f:
        rc = subprocess.call([sys.executable] + cmd, stdout=f, stderr=subprocess.STDOUT)
    print(f"{log}: exit {rc}, {time.time() - t0:.0f} s", flush=True)
