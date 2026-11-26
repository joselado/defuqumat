"""pdos_nc_check.py with the chi weights of the merge exchanged: a control for the orbitals.

The converged energy does not see chi, so only the projection can tell the
right weights ((l+1) on j = l + 1/2) from the exchanged ones.
"""
import runpy
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

import defuqumat.pseudo.average as average
from defuqumat.pseudo.upf import AtomicOrbital

_good = average._average_orbitals


def swapped(pseudo):
    good = list(_good(pseudo))
    orbitals = pseudo.orbitals
    nbe, nb = 0, 0
    while nbe < len(orbitals):
        o = orbitals[nbe]
        if o.l == 0:
            nbe += 1
            nb += 1
            continue
        p = orbitals[nbe + 1]
        up, down = (o, p) if o.j > o.l else (p, o)
        l = o.l
        chi = (l * np.asarray(up.chi) + (l + 1.0) * np.asarray(down.chi)) / (2.0 * l + 1.0)
        good[nb] = replace(good[nb], chi=chi)
        nbe += 2
        nb += 1
    return tuple(good)


average._average_orbitals = swapped
sys.argv = [str(Path(__file__).with_name("pdos_nc_check.py"))]
runpy.run_path(sys.argv[0], run_name="__main__")
