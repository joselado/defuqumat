"""The exact identity of P202: a spinor without spin-orbit coupling is ``nspin = 1``.

    identity.py <case> <quantities> <routes> [--k=N] [--bypass] [--control]
                [--own] [--wedge] [--tag=NAME] [--set key=value ...]

``--wedge`` keeps the crystal's point group, so both regimes run on the
symmetry-reduced k-set and the averages of the assembled tensors are live.

    quantities: raman, es (elastic=False), esel (elastic=True: d(eps)/dx, C_ijkl
                and M), piezo, piezoz (method='zstar_eu'), spectrum
    routes:     whole (memory_mode='speed'), walk (memory mode, k_batch=1)

**One ground state.** The ``nspin = 1`` SCF is run once, and the spinor arms
take it written as a spinor (:func:`common.as_spinor`), plain and with each
Kramers pair turned by its own random U(2): two SCFs of the two regimes stop at densities 2.6e-7 apart at
``conv_thr = 1e-12``, and a third derivative is first order in that. ``--own``
adds the arm on the spinor's own SCF, which is that number.

``--control`` adds the arm that must read differently: the embedded state with
the spinor occupations halved (a factor of two in the spin sum), through
``Calculation.occupations`` patched for that one arm.
"""
import os
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np

from common import (IDENTITY, ROUTES, as_spinor, bypass_the_bare_guard,
                    converged, es, inputs, nl, pz, relative)

from defuqumat.response.efield import _streams  # noqa: E402
from defuqumat.scf import Calculation  # noqa: E402

warnings.simplefilter("ignore")
case, what, routes = sys.argv[1], sys.argv[2].split(","), sys.argv[3].split(",")
flags = sys.argv[4:]
kmesh = next((f[4:] for f in flags if f.startswith("--k=")), None)
tag = next((f[6:] for f in flags if f.startswith("--tag=")), case)
overrides = {}
if "--set" in flags:
    for item in flags[flags.index("--set") + 1:]:
        if item.startswith("--"):
            break
        key, value = item.split("=")
        overrides[key] = float(value)
if "--bypass" in flags:
    bypass_the_bare_guard()
TURN = (0.6 * np.exp(0.7j), 0.8 * np.exp(-1.9j))


def run(quantity, calculation, result):
    if quantity == "raman":
        return np.asarray(nl.raman_tensors(calculation, result, **IDENTITY).raman)
    if quantity == "spectrum":
        from defuqumat.response.spectra import vibrational_spectrum
        spectrum = vibrational_spectrum(calculation, result, **IDENTITY)
        return np.concatenate([np.sort(np.asarray(spectrum.frequencies).ravel()),
                               np.sort(np.asarray(spectrum.raman_activity).ravel())])
    if quantity == "es":
        return np.asarray(es.electrostriction(
            calculation, result, elastic=False, **IDENTITY).depsilon_dstrain)
    if quantity == "esel":
        out = es.electrostriction(calculation, result, elastic=True, **IDENTITY)
        return np.concatenate([np.asarray(out.depsilon_dstrain).ravel(),
                               np.asarray(out.elastic.tensor).ravel(),
                               np.asarray(out.M).ravel()])
    method = "zstar_eu" if quantity == "piezoz" else "autodiff"
    return np.asarray(pz.piezoelectric_tensor(
        calculation, result, kmesh_warning=False, method=method, **IDENTITY).e)


def attempt(label, quantity, calculation, result):
    started = time.time()
    try:
        value = run(quantity, calculation, result)
    except Exception as error:  # noqa: BLE001 -- the harness reports all
        frames = traceback.extract_tb(error.__traceback__)
        where = [f"{Path(f.filename).name}:{f.lineno}:{f.name}"
                 for f in frames if "defuqumat" in f.filename][-4:]
        print(f"[{label}] {quantity}: FAIL {type(error).__name__}: "
              f"{str(error)[:260]}\n    at {where}", flush=True)
        return None
    print(f"[{label}] {quantity}: max = {np.abs(value).max():.12e} "
          f"in {time.time() - started:.0f} s", flush=True)
    return value


results = {}
wedge = "--wedge" in flags
one_system, pseudos = inputs(case, kmesh=kmesh, wedge=wedge, **overrides)
spin_system, _ = inputs(case, kmesh=kmesh, wedge=wedge, noncolin=True, **overrides)
print(f"nk = {one_system.kpoints.nk} (scalar), {spin_system.kpoints.nk} (spinor), "
      f"wedge = {wedge}", flush=True)
for route in routes:
    calc_one, res_one = converged(one_system, pseudos, route, conv_thr=float(os.environ.get("S3_CONV", "1e-12")))
    calc_spin, res_spin = converged(spin_system, pseudos, route)
    print(f"[{route}] streams: one {_streams(calc_one, res_one.wavefunctions, False)}"
          f", spinor {_streams(calc_spin, res_spin.wavefunctions, False)}; "
          f"density of the two SCFs {relative(res_spin.density, res_one.density):.2e}",
          flush=True)
    if res_one.becsum:
        gaps = [relative(a, b) for a, b in zip(res_spin.becsum, res_one.becsum)
                if a is not None]
        print(f"[{route}] becsum of the two SCFs {max(gaps):.2e}, shapes "
              f"{[np.shape(b) for b in res_spin.becsum]} against "
              f"{[np.shape(b) for b in res_one.becsum]}", flush=True)
    embedded = as_spinor(res_one, res_spin)
    turned = as_spinor(res_one, res_spin, rotation="random")
    for quantity in what:
        base = attempt(f"one/{route}", quantity, calc_one, res_one)
        results[("one", route, quantity)] = base
        arms = [("embedded", embedded), ("turned", turned)]
        if "--own" in flags:
            arms.append(("own", res_spin))
        for name, state in arms:
            value = attempt(f"spinor-{name}/{route}", quantity, calc_spin, state)
            results[(name, route, quantity)] = value
            if value is not None and base is not None:
                print(f"    {quantity} spinor-{name}/{route} against one/{route}: "
                      f"{relative(value, base):.3e}", flush=True)
        if "--control" in flags:
            real = Calculation.occupations

            def halved(self, eigenvalues, *args, **keywords):
                weights, levels = real(self, eigenvalues, *args, **keywords)
                return (weights * 0.5 if self.noncolin else weights), levels

            Calculation.occupations = halved
            try:
                value = attempt(f"spinor-halved/{route}", quantity, calc_spin,
                                embedded)
            finally:
                Calculation.occupations = real
            if value is not None and base is not None:
                print(f"    CONTROL {quantity} spinor with halved occupations "
                      f"against one/{route}: {relative(value, base):.3e}",
                      flush=True)

for quantity in what:
    first = results.get(("one", routes[0], quantity))
    for route in routes[1:]:
        for name in ("one", "embedded", "turned"):
            other = results.get((name, route, quantity))
            same = results.get((name, routes[0], quantity))
            if other is not None and same is not None:
                print(f"{quantity} {name}: {route} against {routes[0]} "
                      f"{relative(other, same):.3e}")
import os  # noqa: E402

out = Path(os.environ.get("S3_OUT", Path(__file__).resolve().parent / "out"))
out.mkdir(parents=True, exist_ok=True)
np.savez(out / f"identity-{tag}.npz",
         **{"|".join(key): value for key, value in results.items()
            if value is not None})
