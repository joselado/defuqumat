"""The survivors of ``mutate.py`` run against ``wiring.py`` instead of the fast tests.

A mutation is killed when ``wiring.py`` prints ``FAIL`` or ``False``, or raises.

    PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage6/review_turn/mutate_wiring.py MIRROR
"""
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.argv = [sys.argv[0], sys.argv[1]]
source = (HERE / "mutate.py").read_text().split("def run(")[0]
scope = {"__file__": str(HERE / "mutate.py"), "__name__": "mutate_wiring"}
exec(source, scope)
ROOT, MIRROR, MUTATIONS, mirror = scope["ROOT"], scope["MIRROR"], scope["MUTATIONS"], scope["mirror"]

SURVIVORS = {
    "projection removed from the turn", "PAW share off", "Hubbard share off",
    "ligand share given to nobody (at_atoms -> eye)", "omega at atoms read off the wrong axis",
    "history not turned (driver)", "history refit=None, so dropped (driver)",
    "history: becsum blocks left unturned (driver)",
}


def run():
    out = subprocess.run([sys.executable, str(HERE / "wiring.py")], cwd=MIRROR,
                         capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": str(MIRROR)})
    text = out.stdout + out.stderr
    failed = [line.strip() for line in text.splitlines()
              if "FAIL" in line or line.rstrip().endswith("False")]
    if out.returncode != 0:
        failed.append(text.strip().splitlines()[-1])
    return failed


mirror()
assert not run(), "baseline wiring.py fails"
print("baseline: wiring.py passes in the mirror", flush=True)
for name, path, old, new in MUTATIONS:
    if name not in SURVIVORS:
        continue
    text = (ROOT / path).read_text()
    (MIRROR / path).write_text(text.replace(old, new))
    failed = run()
    (MIRROR / path).write_text(text)
    print(f"{name:55s} {'KILLED' if failed else 'SURVIVED':8s} {failed[:1]}", flush=True)
