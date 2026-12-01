"""The off path against the base commit: a plain run is bit-identical (second read).

Five iterations of the iron pair from atoms, with Anderson (the file's 0.3) and
with Elk's mixer (whose class gained a ``rotate_history`` override), printed at
full precision. Run once with the package of ``b6bfec66`` and once with the
branch, both pinned to the same cores, and compare the two outputs with ``==``:

    git archive b6bfec66 defuqumat | tar -x -C BASE
    cd BASE && PYTHONPATH=BASE taskset -c 0-3 py1.sh WORKTREE/.../offpath.py > base.txt
    cd WORKTREE && PYTHONPATH=WORKTREE taskset -c 0-3 py1.sh .../offpath.py > branch.txt
"""
import sys
import warnings
from pathlib import Path

warnings.simplefilter("ignore")

import defuqumat  # noqa: E402
from defuqumat.io.pwin import parse_pw_input  # noqa: E402
from defuqumat.pseudo import read_upf  # noqa: E402
from defuqumat.scf.driver import run_scf  # noqa: E402
from defuqumat.system import build_system  # noqa: E402

DATA = Path(__file__).resolve().parents[4] / "tests" / "data"
print("# defuqumat from", defuqumat.__file__, file=sys.stderr, flush=True)
text = ((DATA / "qe" / "fe2-canted-nosoc.in").read_text()
        + "STARTING_MOMENTS\n  1.868 0 0\n  0 1.868 0\n")
system = build_system(parse_pw_input(text))
pseudos = tuple(read_upf(DATA / "pseudo" / s.pseudo_file) for s in system.structure.species)
for label, options in (("anderson", {}),
                       ("adaptive", dict(mixing_mode="adaptive", mixing_beta=0.05))):
    result = run_scf(system, pseudos, max_iterations=5, conv_thr=1e-13, **options)
    for h in result.history:
        print(label, h["iteration"], repr(float(h["total_energy"])), repr(float(h["accuracy"])),
              flush=True)
