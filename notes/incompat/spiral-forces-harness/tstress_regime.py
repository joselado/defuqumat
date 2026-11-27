"""The refused regime of ``test_stress.py``'s tstress test, run for two iterations.

The slow test uses the ultrasoft oxygen spiral with ``norm-atomic`` projectors as
the regime the stress still refuses. This checks, without the slow test, that
the run reaches the stress and that ``tstress`` from the input warns while an
explicit ``tstress=True`` raises.
"""
import dataclasses
import warnings
from pathlib import Path

import defuqumat

print("defuqumat from", defuqumat.__file__, flush=True)

from defuqumat.io.pwin import parse_pw_input  # noqa: E402
from defuqumat.pseudo import read_upf  # noqa: E402
from defuqumat.scf import run_scf  # noqa: E402
from defuqumat.system import build_system  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
text = (ROOT / "tests/data/qe/o-chain-spiral-us.in").read_text() + "HUBBARD {norm-atomic}\nU O-2p 4.0\n"
system = dataclasses.replace(build_system(parse_pw_input(text)), tstress=True)
pseudos = tuple(read_upf(ROOT / "tests/data/pseudo" / s.pseudo_file)
                for s in system.structure.species)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    result = run_scf(system, pseudos, conv_thr=1e-6, max_iterations=2)
tstress = [str(w.message) for w in caught if "tstress" in str(w.message)]
print("warned:", bool(tstress), "|", tstress[0][:200] if tstress else "", flush=True)
print("stress is None:", result.stress is None, flush=True)
try:
    run_scf(system, pseudos, conv_thr=1e-6, max_iterations=2, tstress=True)
    print("explicit tstress: did not raise", flush=True)
except NotImplementedError as error:
    print("explicit tstress raised:", str(error)[:160], flush=True)
