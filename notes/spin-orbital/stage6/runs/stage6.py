"""Shared pieces of the Stage 6a and 6b runs (notes/spin-orbital/stage6/RECORD.md).

Every script prints ``defuqumat.__file__`` first: the package is installed
editable from the main checkout, so a run from a worktree needs
``PYTHONPATH=<worktree>``.

The cells, each a text of ``tests/data/qe`` with the changes named:

* ``h_u``: ``h-chain-spiral-offset.in`` plus ``HUBBARD {ortho-atomic} / U H-1s
  3.0`` (one atom at crystal (0.1, 0.05, 0.3), norm-conserving, an ``ns``);
* ``h_plain``: the same file without the U (a moment only for q >= 0.28);
* ``o2_paw``: ``o2-chain-spiral-us.in`` with ``O.pz-kjpaw.UPF`` (two atoms,
  ``becsum`` with one-centre terms);
* ``o2_paw_u``: the cell of Stage 0, ``O.pbe-kjpaw.UPF`` and ``U O-2p 4.0``;
* ``h_box``: one hydrogen atom in a cubic box of side ``L`` bohr, the cell of
  "one magnetic atom in a large cell".
"""
from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np

import defuqumat

print("defuqumat:", defuqumat.__file__, flush=True)

from defuqumat.io.pwin import parse_pw_input  # noqa: E402
from defuqumat.pseudo import read_upf  # noqa: E402
from defuqumat.scf import run_scf  # noqa: E402
from defuqumat.system import build_system  # noqa: E402

ROOT = Path(defuqumat.__file__).resolve().parents[1]
QE = ROOT / "tests" / "data" / "qe"
PSEUDO = ROOT / "tests" / "data" / "pseudo"
TWO_PI = 2.0 * np.pi

H_OFFSET = (QE / "h-chain-spiral-offset.in").read_text()
O2_US = (QE / "o2-chain-spiral-us.in").read_text()
assert "spiral_q(3) = 0.25" in H_OFFSET and "spiral_q(3) = 0.25" in O2_US


def _at(text, q3):
    return text.replace("spiral_q(3) = 0.25", f"spiral_q(3) = {float(q3)!r}")


#: ``ecutwfc`` of the hydrogen cells, Ry; ``frozen.py`` sets it from the command line to
#: see the steps of the plane-wave basis move (12 Ry is the value of the files).
H_ECUT = [12.0]


def _ecut(text):
    return text.replace("ecutwfc = 12.0", f"ecutwfc = {float(H_ECUT[0])!r}")


def h_u(q3, magnetization=0.6):
    text = _ecut(_at(H_OFFSET, q3)) + "HUBBARD {ortho-atomic}\nU H-1s 3.0\n"
    return text.replace("starting_magnetization(1) = 0.6",
                        f"starting_magnetization(1) = {magnetization!r}")


def h_plain(q3):
    return _ecut(_at(H_OFFSET, q3))


def o2_paw(q3):
    return _at(O2_US, q3).replace("O.pz-rrkjus.UPF", "O.pz-kjpaw.UPF")


def o2_paw_u(q3):
    return (_at(O2_US, q3).replace("O.pz-rrkjus.UPF", "O.pbe-kjpaw.UPF")
            + "HUBBARD {ortho-atomic}\nU O-2p 4.0\n")


def h_box(q3, side=12.0):
    """One H atom at crystal (0.1, 0.05, 0.3) of a cube of ``side`` bohr, 1 k-point."""
    return _ecut(f""" &control
    calculation = 'scf'
 /
 &system
    ibrav = 1, celldm(1) = {side!r},
    nat = 1, ntyp = 1,
    ecutwfc = 12.0,
    occupations = 'smearing', smearing = 'gaussian', degauss = 0.01
    noncolin = .true.
    nosym = .true.
    starting_magnetization(1) = 0.6
    angle1(1) = 90.0
    spiral_q(1) = 0.0, spiral_q(2) = 0.0, spiral_q(3) = {float(q3)!r}
    nbnd = 4
 /
 &electrons
    mixing_beta = 0.3
    conv_thr = 1.0d-11
 /
ATOMIC_SPECIES
 H  1.008  H.pz-vbc.UPF
ATOMIC_POSITIONS (crystal)
 H 0.1 0.05 0.3
K_POINTS {{automatic}}
 1 1 1 0 0 0
""")


def build(text):
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    return system, pseudos


def scf(text, **options):
    """One SCF of an input text; returns ``(system, pseudos, result, seconds)``."""
    system, pseudos = build(text)
    start = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_scf(system, pseudos, **options)
    return system, pseudos, result, time.time() - start


def one_iteration(text, density=None, becsum=None, ns=None, diago_thr_init=1e-10,
                  starting_from=None):
    """One Harris iteration from a given start, the control arms of 6b."""
    system, pseudos = build(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = run_scf(system, pseudos, conv_thr=1e-300, mixing_beta=0.3, max_iterations=1,
                    starting_density=density, starting_becsum=becsum, starting_ns=ns,
                    starting_from=starting_from, diago_thr_init=diago_thr_init)
    assert "harris_correction" in r.energy_terms
    return r


def copied(result):
    """The start of the copy arm: density, ``becsum`` and ``ns`` as converged at q."""
    becsum = tuple(None if b is None else np.asarray(b) for b in (result.becsum or ()))
    return dict(density=np.asarray(result.density), becsum=becsum or None,
                ns=None if result.ns is None else np.asarray(result.ns))
