"""Run ``profile_setup.py`` as a series of processes on one core.

Launched once inside a ``slot.sh`` slot, so that every sample of a series, and
both arms of an A/B, run on the same CPU (``taskset`` is inherited). Each
sample is its own process: the kernel cache on disk is warm after the first,
and the in-memory caches start empty, as in a user's second run.

    python series.py <outdir> <tag> <pythonpath> <runs> [profile_setup args...]

The first process of each series is the warm-up and is written as ``-w``; the
counted samples are ``-1`` to ``-<runs>``. A ``--profile`` in the passthrough
arguments is given to the last sample only.
"""

import json
import os
import statistics
import subprocess
import sys
import time

outdir, tag, pythonpath, runs = sys.argv[1:5]
rest = sys.argv[5:]
runs = int(runs)
os.makedirs(outdir, exist_ok=True)
here = os.path.dirname(os.path.abspath(__file__))
env = dict(os.environ, PYTHONPATH=pythonpath)
profile = None
if "--profile" in rest:
    i = rest.index("--profile")
    profile = rest[i + 1]
    rest = rest[:i] + rest[i + 2:]

print(f"# series {tag}: cpu {sorted(os.sched_getaffinity(0))}, PYTHONPATH {pythonpath}", flush=True)
totals = []
for n in ["w"] + [str(i) for i in range(1, runs + 1)]:
    out = os.path.join(outdir, f"{tag}-{n}.json")
    extra = ["--out", out]
    if profile and n == str(runs):
        extra += ["--profile", os.path.join(outdir, f"{tag}.prof")]
    start = time.perf_counter()
    with open(os.path.join(outdir, f"{tag}-{n}.log"), "w") as log:
        status = subprocess.call([sys.executable, "-u", os.path.join(here, "profile_setup.py"),
                                  *rest, *extra], env=env, stdout=log, stderr=subprocess.STDOUT)
    wall = time.perf_counter() - start
    info = json.load(open(out)) if status == 0 and os.path.exists(out) else {}
    first = info.get("to_first_iteration_s")
    print(f"{tag}-{n}: exit {status}, process {wall:.1f} s, to first iteration "
          f"{first}, iterations {info.get('iterations_s')}, E {info.get('energy')}", flush=True)
    if n != "w" and first is not None:
        totals.append(first)
if totals:
    print(f"# {tag}: to first iteration median {statistics.median(totals):.2f} s over "
          f"{len(totals)} samples ({', '.join(f'{t:.2f}' for t in totals)})", flush=True)
