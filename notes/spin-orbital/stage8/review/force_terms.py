"""Review of Stage 8a: which terms of the energy carry the force of the orbital order?

State m of FeO (as ``fd_force.py``). The derivative of each term of the frozen
energy (``forces.energy.energy_at(terms=True)``) along the pattern of the check,
O1 by +h n and O2 by -h n, n = [11-2]/sqrt6, at frozen states. Their sum is the
pattern force ``-(F_O1 - F_O2).n`` of ``get_forces``. It says how large the
Hubbard term and the overlap term are in the number that the finite difference
of the energy checks, so what size of error in one of them the check excludes.
"""
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from stage8_common import AXES, feo, load_orbitals, seed_per_iron  # noqa: E402
from defuqumat.forces.energy import energy_at, state_from_result  # noqa: E402

orb = load_orbitals()
n = AXES["[11-2]"]
calc = feo()
t = time.time()
centre = calc.get_scf(starting_ns=seed_per_iron(calc, [orb["egp"], orb["a1g"]]),
                      conv_thr=1e-12, max_iterations=300)
forces = np.asarray(calc.get_forces().forces)
print(f"centre: E {centre.total_energy:.10f}, {centre.iterations} it, {time.time() - t:.0f} s; "
      f"pattern force from get_forces {-float((forces[0] - forces[1]) @ n):+.9e}", flush=True)
calculation = calc.calculation
state = state_from_result(centre)
positions = jnp.asarray(calculation.system.structure.positions)
direction = np.zeros(positions.shape)
direction[0], direction[1] = n, -n
direction = jnp.asarray(direction)


def terms(h):
    return energy_at(calculation.at_positions(positions + h * direction), state,
                     terms=True, spinors=True)


values, slopes = jax.jvp(terms, (jnp.asarray(0.0),), (jnp.asarray(1.0),))
total = 0.0
for key in values:
    slope = float(np.real(slopes[key]))
    total += slope
    print(f"   {key:12s} E {float(np.real(values[key])):+18.10f} Ry   dE/dh {slope:+.9e} Ry/bohr",
          flush=True)
print(f"   sum of the terms: dE/dh {total:+.9e} Ry/bohr", flush=True)
