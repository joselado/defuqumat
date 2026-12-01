"""I131 second read: Hubbard regimes that reach the force theorem's guard.

Builds the test input of ``tests/unit/test_anisotropy_hubbard.py`` with one
change at a time and asks ``_refuse_system`` (the force theorem's own guard,
``carries_ns=True``) whether it refuses. No SCF.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

import defuqumat
from defuqumat.hubbard.manifold import build_hubbard_setup  # noqa: F401  (import check)
from defuqumat.io.pwin import read_pw_input
from defuqumat.pseudo.upf import read_upf
from defuqumat.system.builder import build_system
from defuqumat.workflows import anisotropy as A

print("defuqumat from", defuqumat.__file__)
ROOT = Path(defuqumat.__file__).resolve().parents[1]
NI = ROOT / "tests" / "data" / "qe" / "ni-bct-u-soc.in"
PSEUDO = ROOT / "tests" / "data" / "pseudo"


def system_of(text):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "x.in"
        path.write_text(text)
        system = build_system(read_pw_input(path))
    pseudos = (read_upf(PSEUDO / "Ni.rel-pbe-nc-dojo.UPF"),)
    return system, pseudos


base = NI.read_text()
cases = {
    "as measured": base,
    "hubbard_slater = 'yukawa'": base.replace(
        "nosym = .true.,", "nosym = .true., hubbard_slater = 'yukawa',"),
}
for label, text in cases.items():
    try:
        system, pseudos = system_of(text)
    except Exception as exc:  # the input itself refused
        print(f"{label:30s} input refused: {type(exc).__name__}: {str(exc)[:120]}")
        continue
    hub = system.hubbard
    try:
        A._refuse_system(system, pseudos, ns=np.zeros((4, 1, 5, 5), complex),
                         carries_ns=True)
        verdict = "PASSES the guard"
    except NotImplementedError as exc:
        verdict = "refused: " + str(exc)[:90]
    print(f"{label:30s} slater={hub.slater!r} full={hub.full!r} -> {verdict}")

# Which functional does the yukawa input select?
from defuqumat.hubbard import manifold as M
import inspect
print("kind rule:", [l.strip() for l in inspect.getsource(M).splitlines()
                     if "kind = 1 if" in l])

# Does anything after the guard refuse the yukawa input? Build the Calculation
# (no SCF) and read the functional it resolved to.
if "--build" in sys.argv:
    from defuqumat.scf.driver import Calculation
    system, pseudos = system_of(cases["hubbard_slater = 'yukawa'"])
    try:
        calc = Calculation(system, pseudos)
        setup = getattr(calc, "hubbard_setup", None) or getattr(calc, "_hubbard_setup", None)
        kind = getattr(setup, "kind", None)
        print("yukawa Calculation built; hubbard kind:", kind,
              "attrs:", [a for a in dir(calc) if "hubbard" in a.lower()][:8])
    except Exception as exc:
        print("yukawa Calculation refused:", type(exc).__name__, str(exc)[:200])
