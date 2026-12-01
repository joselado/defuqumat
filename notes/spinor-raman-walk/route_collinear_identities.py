"""Which route the "whole" arm of the collinear route identities takes, with no SCF.

``tests/regression/test_streamed_third.py`` and ``test_streamed_phonons.py`` build
one calculation with ``Calculator.from_file(..., k_batch=...)`` and hand the SCF's
device store to the whole arm and a numpy copy to the walked arm. Since memory mode
became the CPU default (2026-10-21) a device store walks too, wherever the chunk is
smaller than the mesh (``forces.chunked.walks_chunks``). This prints, for each
collinear case of the two files, the route the device store takes.
"""
import warnings

import jax.numpy as jnp

import defuqumat
from defuqumat import Calculator
from defuqumat.response.efield import _streams

print("defuqumat from", defuqumat.__file__)
CASES = [("si-electrostriction", 3), ("si-us-nosym", 3), ("si-paw-nosym", 3),
         ("si-epsilon", 4), ("al2-metal", 3), ("alas-epsilon-us-unshifted-nosym", 3),
         ("si-epsilon-paw", 3), ("si-epsilon-paw-unshifted-nosym", 3),
         ("si-epsilon-unshifted-nosym", 3)]
for case, k_batch in CASES:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calculation = Calculator.from_file(
            f"tests/data/qe/{case}.in", pseudo_dir="tests/data/pseudo",
            k_batch=k_batch, announce=False).calculation
    nk = calculation.system.kpoints.nk
    states = jnp.zeros((calculation.nspin, nk, 2, 4))
    print(f"{case}: memory_mode = {calculation.memory_mode}, k_batch = "
          f"{calculation.k_batch}, nk = {nk}; the device store walks: "
          f"{_streams(calculation, states, False)}")
