"""Where does each third-derivative entry point fail on a spinor? (P202, step 1)

Usage: probe.py <case> <quantities> <routes> <regimes> [--bypass] [--k=N] [--soc0]

    quantities: raman, es (elastic=False), esel (elastic=True), piezo, piezoz
    routes:     whole (memory_mode='speed'), walk (memory mode, k_batch=1)
    regimes:    one (nspin=1), spinor (noncolin=.true.)

``--bypass`` hands ``noncollinear=True`` to the bare Sternheimer guard of the
three modules, which is the state of the code before the lift. Each failure is
printed with the last frames inside the package. Results go to an ``.npz`` beside
the log so that two arms can be compared afterwards.
"""
import re
import sys
import tempfile
import time
import traceback
import warnings
from pathlib import Path

import numpy as np

import defuqumat

print("defuqumat from", defuqumat.__file__, flush=True)

from defuqumat.io.pwin import read_pw_input  # noqa: E402
from defuqumat.pseudo import read_upf  # noqa: E402
import importlib  # noqa: E402

# The package exports the function under the module's name, so by path.
es = importlib.import_module("defuqumat.response.electrostriction")
nl = importlib.import_module("defuqumat.response.nonlinear")
pz = importlib.import_module("defuqumat.response.piezo")
st = importlib.import_module("defuqumat.response.sternheimer")
from defuqumat.response.efield import _streams  # noqa: E402
from defuqumat.scf import Calculation, run_scf  # noqa: E402
from defuqumat.system import build_system  # noqa: E402

ROOT = Path(defuqumat.__file__).resolve().parents[1]
CASES, PSEUDO = ROOT / "tests/data/qe", ROOT / "tests/data/pseudo"
IDENTITY = {"tr2": 1.0e-24, "threshold": 1.0e-12}
ROUTES = {"whole": {"memory_mode": "speed"},
          "walk": {"memory_mode": "memory", "k_batch": 1}}

case, what, routes, regimes = (sys.argv[1], sys.argv[2].split(","),
                               sys.argv[3].split(","), sys.argv[4].split(","))
flags = sys.argv[5:]
kmesh = next((f[4:] for f in flags if f.startswith("--k=")), None)
tag = next((f[6:] for f in flags if f.startswith("--tag=")), case)

if "--bypass" in flags:
    real = st.require_a_sternheimer_regime

    def lifted(calculation, **keywords):
        keywords["noncollinear"] = True
        return real(calculation, **keywords)

    for module in (es, nl, pz):
        module.require_a_sternheimer_regime = lifted


def build(regime, route):
    text = (CASES / f"{case}.in").read_text()
    if kmesh:
        text = re.sub(r"(K_POINTS[^\n]*\n)[^\n]*\n",
                      rf"\g<1> {kmesh} {kmesh} {kmesh} 0 0 0\n", text)
    with tempfile.NamedTemporaryFile("w", suffix=".in", delete=False) as handle:
        handle.write(text)
    parsed = read_pw_input(handle.name)
    parsed.namelists["system"].update({"nosym": True, "noinv": True})
    if regime == "spinor":
        parsed.namelists["system"].update({"noncolin": True})
    system = build_system(parsed)
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file)
                    for s in system.structure.species)
    calculation = Calculation(system, pseudos, **ROUTES[route])
    result = run_scf(system, pseudos, calculation=calculation, conv_thr=1e-12,
                     max_iterations=100)
    print(f"[{regime}/{route}] scf converged={result.converged} "
          f"E={float(result.total_energy):.10f} nk={system.kpoints.nk} "
          f"streams={_streams(calculation, result.wavefunctions, False)}",
          flush=True)
    return calculation, result


def run(quantity, calculation, result):
    if quantity == "raman":
        return np.asarray(nl.raman_tensors(calculation, result, **IDENTITY).raman)
    if quantity == "es":
        return np.asarray(es.electrostriction(
            calculation, result, elastic=False, **IDENTITY).depsilon_dstrain)
    if quantity == "esel":
        out = es.electrostriction(calculation, result, elastic=True, **IDENTITY)
        return np.concatenate([np.asarray(out.depsilon_dstrain).ravel(),
                               np.asarray(out.M).ravel()])
    method = "zstar_eu" if quantity == "piezoz" else "autodiff"
    return np.asarray(pz.piezoelectric_tensor(
        calculation, result, kmesh_warning=False, method=method, **IDENTITY).e)


out = {}
for regime in regimes:
    for route in routes:
        calculation, result = build(regime, route)
        for quantity in what:
            started = time.time()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    value = run(quantity, calculation, result)
            except Exception as error:  # noqa: BLE001 -- the probe reports all
                frames = traceback.extract_tb(error.__traceback__)
                where = [f"{Path(f.filename).name}:{f.lineno}:{f.name}"
                         for f in frames if "defuqumat" in f.filename][-5:]
                print(f"[{regime}/{route}] {quantity}: FAIL "
                      f"{type(error).__name__}: {str(error)[:240]}\n    at {where}",
                      flush=True)
                continue
            out[(regime, route, quantity)] = value
            print(f"[{regime}/{route}] {quantity}: OK max = "
                  f"{np.abs(value).max():.12e} in {time.time() - started:.1f} s",
                  flush=True)

for key, value in out.items():
    base = out.get(("one", "whole", key[2]))
    if base is not None and key[:2] != ("one", "whole"):
        gap = np.abs(value - base).max() / np.abs(base).max()
        print(f"{key}: against one/whole {gap:.3e}")
np.savez(Path(__file__).with_name(f"probe-{tag}.npz"),
         **{"|".join(key): value for key, value in out.items()})
