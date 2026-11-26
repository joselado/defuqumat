"""Verifier: every mutation of mutate.py against the fast tests, in one process under py1.sh.

usage: py1.sh mutdriver.py <log> <mutation> [...]
Each mutation is applied, pytest runs in a child process (inside the same lock and the same
4 GB scope), and the source is restored with `git checkout -- defuqumat/` before the next.
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from mutate import MUTATIONS  # noqa: E402

import os  # noqa: E402

FILES = os.environ.get("MUT_FILES", "").split() or [
    "tests/unit/test_wedge_refusals.py", "tests/unit/test_conductivity_machinery.py",
    "tests/unit/test_shg_machinery.py", "tests/unit/test_stm_machinery.py",
    "tests/unit/test_photocurrent_machinery.py", "tests/unit/test_quantum_metric.py"]
log = Path(sys.argv[1])


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout


for name in sys.argv[2:]:
    if name.startswith("files="):
        # the test files for the runs that follow, colon-separated
        FILES = name.removeprefix("files=").split(":")
        continue
    assert not git("status", "--short", "--", "defuqumat/"), "dirty source"
    for part in ([] if name == "none" else name.split(",")):
        path, old, new = MUTATIONS[part]
        file = ROOT / path
        text = file.read_text()
        assert text.count(old) == 1, (part, text.count(old))
        file.write_text(text.replace(old, new))
    start = time.time()
    run = subprocess.run([sys.executable, "-m", "pytest", "-m", "not slow", "-q", "-rs",
                          "-p", "no:cacheprovider", "--tb=line", *FILES],
                         cwd=ROOT, capture_output=True, text=True)
    git("checkout", "--", "defuqumat/")
    lines = [line for line in run.stdout.splitlines()
             if line.startswith(("FAILED", "ERROR", "E ")) or " passed" in line
             or " failed" in line or line.startswith("/")]
    with log.open("a") as out:
        out.write(f"=== {name}: exit {run.returncode} in {time.time() - start:.0f} s\n")
        out.write("\n".join(lines[:14]) + "\n")
    print(name, run.returncode, flush=True)
with log.open("a") as out:
    out.write(f"source after the runs: {git('status', '--short', '--', 'defuqumat/') or 'clean'}\n")
