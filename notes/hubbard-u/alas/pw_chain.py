"""Run the pw.x inputs that write_pw_inputs wrote: gs.in, then every p*_a*.in from a copy of its outdir.

python pw_chain.py <dir> [pseudo_dir]
"""
import glob
import os
import shutil
import subprocess
import sys
import time

directory = os.path.abspath(sys.argv[1])
pseudo = sys.argv[2] if len(sys.argv) > 2 else "/l/ladovj1/w-hubu2/tests/data/pseudo"
os.chdir(directory)
total = time.time()


def run(name, tmp):
    env = dict(os.environ, OMP_NUM_THREADS="1", ESPRESSO_TMPDIR=tmp, ESPRESSO_PSEUDO=pseudo)
    t = time.time()
    with open(name + ".in") as fin, open(name + ".out", "w") as fout:
        status = subprocess.call(["/l/ladovj1/qe-7.5/bin/pw.x"], stdin=fin, stdout=fout, env=env)
    print(name, "status", status, "wall", round(time.time() - t, 2), "s", flush=True)


if not os.path.exists("gs.out") or "JOB DONE" not in open("gs.out").read():
    run("gs", "tmp-gs")
for path in sorted(glob.glob("p*_a*.in")):
    name = path[:-3]
    shutil.rmtree(f"tmp-{name}", ignore_errors=True)
    shutil.copytree("tmp-gs", f"tmp-{name}")
    run(name, f"tmp-{name}")
    shutil.rmtree(f"tmp-{name}", ignore_errors=True)
print("total wall", round(time.time() - total, 1), "s")
