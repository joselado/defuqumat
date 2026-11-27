"""Is the 1e-6 between a spinor run and ``nspin = 1`` the ground state's? (P202)

Two SCFs of NC AlAs (2x2x2), one at ``nspin = 1`` and one as a spinor, then the
walked piezoelectric tensor (the cheapest of the three) on three states of the
spinor calculation: its own SCF's, the scalar ground state embedded, and the
embedded one turned by a global SU(2).
"""
import sys
import warnings

import numpy as np

from common import (IDENTITY, as_spinor, bypass_the_bare_guard, converged,
                    inputs, pz, relative)

if "--bypass" in sys.argv:
    bypass_the_bare_guard()
route = "walk" if "--walk" in sys.argv else "whole"
warnings.simplefilter("ignore")

one_system, pseudos = inputs("alas-raman", kmesh=2)
calc_one, res_one = converged(one_system, pseudos, route)
spin_system, _ = inputs("alas-raman", kmesh=2, noncolin=True)
calc_spin, res_spin = converged(spin_system, pseudos, route)
print("density, spinor SCF against nspin = 1:",
      relative(res_spin.density, res_one.density), flush=True)
print("energy difference:",
      float(res_spin.total_energy) - float(res_one.total_energy), flush=True)


def piezo(calculation, result):
    return np.asarray(pz.piezoelectric_tensor(
        calculation, result, kmesh_warning=False, **IDENTITY).e)


base = piezo(calc_one, res_one)
own = piezo(calc_spin, res_spin)
embedded = piezo(calc_spin, as_spinor(res_one, res_spin))
turned = piezo(calc_spin, as_spinor(
    res_one, res_spin, rotation=(0.6 * np.exp(0.7j), 0.8 * np.exp(-1.9j))))
print(f"e_14 nspin = 1: {base[0, 1, 2]:.12e}")
print("spinor, own SCF        :", relative(own, base))
print("spinor, embedded state :", relative(embedded, base))
print("spinor, embedded turned:", relative(turned, base))
