"""Fix round: every mutation of the verifier's mutate.py against the fast tests, one process.

usage: py1.sh mutdriver.py <log> [files=<a.py>:<b.py>] <mutation|none> [...]

The verifier's driver (``../magwedge-ver/mutdriver.py``) with the failing tests named:
each mutation is applied, pytest runs in a child process (inside the same lock and
the same 4 GB scope) with ``-rf --durations=0``, the source is restored with
``git checkout -- defuqumat/``, and the log gets the failing test ids with the time
of each. The source under ``defuqumat/`` must be committed before the run.
"""
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "magwedge-ver"))
from mutate import MUTATIONS  # noqa: E402

# The verifier's sts-orbit changes _tip_orbit alone, and _turned_back then fails on the
# shape; this one makes _turned_back take the unitary half too, so that the pair
# "sts-orbit,sts-turn-unitary" is the old completion, self-consistent, with no crash.
MUTATIONS = dict(MUTATIONS, **{
    "sts-turn-unitary": (
        "defuqumat/workflows/stm.py",
        "keep = _spatial_operations(group)\n    rotations = np.asarray(group.rotations, dtype=float)[keep]",
        "keep = np.flatnonzero(~np.asarray(group.antiunitary))\n"
        "    rotations = np.asarray(group.rotations, dtype=float)[keep]"),
})

FILES = os.environ.get("MUT_FILES", "").split() or [
    "tests/unit/test_magnetic_wedge_wiring.py", "tests/unit/test_wedge_refusals.py",
    "tests/unit/test_conductivity_machinery.py", "tests/unit/test_shg_machinery.py",
    "tests/unit/test_stm_machinery.py", "tests/unit/test_photocurrent_machinery.py",
    "tests/unit/test_quantum_metric.py"]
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
    run = subprocess.run([sys.executable, "-m", "pytest", "-m", "not slow", "-q", "-rfs",
                          "-p", "no:cacheprovider", "--tb=line", "--durations=0", *FILES],
                         cwd=ROOT, capture_output=True, text=True)
    git("checkout", "--", "defuqumat/")
    out = run.stdout.splitlines()
    failed = [line.split(" ", 1)[1].split(" - ")[0].strip() for line in out
              if line.startswith(("FAILED", "ERROR"))]
    times = {}
    for line in out:
        match = re.match(r"\s*([\d.]+)s (call|setup)\s+(.+?)\s*$", line)
        if match:
            times[match.group(3)] = times.get(match.group(3), 0.0) + float(match.group(1))
    summary = [line for line in out if re.search(r"\d+ (passed|failed)", line)]
    with log.open("a") as handle:
        handle.write(f"=== {name}: exit {run.returncode} in {time.time() - start:.0f} s; "
                     f"{summary[-1] if summary else 'no summary'}\n")
        for test in failed:
            handle.write(f"  caught by {test} ({times.get(test, float('nan')):.1f} s "
                         "setup + call)\n")
        for line in out:
            if line.startswith("E ") or "Error" in line[:60]:
                handle.write(f"    {line[:200]}\n")
                break
    print(name, run.returncode, len(failed), flush=True)
with log.open("a") as handle:
    handle.write(f"source after the runs: {git('status', '--short', '--', 'defuqumat/') or 'clean'}\n")
