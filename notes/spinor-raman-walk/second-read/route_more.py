"""Second read: which route the device-store ("whole") arm takes in more route tests, no SCF."""
import importlib.util
import sys
import warnings

import jax.numpy as jnp

import defuqumat
from defuqumat import Calculator
from defuqumat.response.efield import _streams

print("defuqumat from", defuqumat.__file__)


def load(path):
    spec = importlib.util.spec_from_file_location(path.replace("/", "_"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def route(label, calculation):
    nk = calculation.system.kpoints.nk
    states = jnp.zeros((calculation.nspin if calculation.nspin != 4 else 1, nk, 2, 4))
    print(f"{label}: memory_mode = {calculation.memory_mode}, k_batch = "
          f"{calculation.k_batch}, nk = {nk}; the device store walks: "
          f"{_streams(calculation, states, False)}", flush=True)


with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    response = load("tests/regression/test_streamed_response.py")
    for case, k_batch in response.CASES:
        route(f"test_streamed_response {case}", Calculator.from_file(
            f"tests/data/qe/{case}.in", pseudo_dir="tests/data/pseudo",
            k_batch=k_batch, announce=False).calculation)
    phonons = load("tests/regression/test_streamed_phonons.py")
    for k_batch in (1, 3):
        route(f"test_streamed_phonons SMALL at q, k_batch {k_batch}",
              Calculator.from_text(phonons.SMALL, "tests/data/pseudo",
                                   k_batch=k_batch, announce=False).calculation)
    for name in ("test_streamed_strain", "test_streamed_piezo"):
        module = load(f"tests/regression/{name}.py")
        cases = getattr(module, "CASES", None)
        print(name, "CASES =", cases)
        for entry in cases or []:
            case, k_batch = entry[0], entry[1]
            if not isinstance(case, str) or not isinstance(k_batch, int):
                continue
            route(f"{name} {case}", Calculator.from_file(
                f"tests/data/qe/{case}.in", pseudo_dir="tests/data/pseudo",
                k_batch=k_batch, announce=False).calculation)
