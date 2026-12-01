"""The transport of a spiral state on an augmented dataset: ``becsum`` through ``continued_state``.

The fast file ``tests/unit/test_spiral_transport.py`` checks ``becsum``'s rule on
synthetic arrays only, since an SCF of an ultrasoft or PAW spiral costs about 40 s.
This file runs it on the two-oxygen PAW chain (``o2-chain-spiral-us.in`` with
``O.pz-kjpaw.UPF``, both atoms off the origin, 2 pi q.x_a = 12.1 and 50.2
degrees at q = b3/4), where ``becsum`` enters the first Hamiltonian through the
one-centre terms.

Measured on D22 (``notes/spin-orbital/stage6/RECORD.md``, ``frozen.py translate
o2_paw``): the frozen energy at q' = 0.31 from the state of q = 0.25 is the same in
the home cell and in the cell moved by the grid vector t = (3/45, 0, 10/24) to
1.1e-13 Ry, and 2.5e-4 Ry apart when ``becsum`` and the density are copied. The
starting ``dr2`` of the transported state at q' was 6.8e-6 (TRANSPORT.md, part B).

Slow: one SCF of about 40 s and four single iterations, about 1.2 GB.
"""
from __future__ import annotations

import dataclasses
import functools
import warnings
from pathlib import Path

import jax
import numpy as np
import pytest

from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.scf import run_scf
from defuqumat.scf.driver import Calculation
from defuqumat.scf.spiral_transport import SpiralTransport, transport_becsum
from defuqumat.system import build_system
from defuqumat.workflows.spiral import frozen_spiral_landscape

pytestmark = [pytest.mark.regression, pytest.mark.slow]

DATA = Path(__file__).resolve().parents[1] / "data"
Q, QP = 0.25, 0.31
STEP = np.array([3, 0, 10])
POSITIONS = np.array([[0.0, 0.0, 0.7], [3.0, 1.0, 2.9]])


@pytest.fixture(autouse=True)
def _clear_compiled():
    yield
    jax.clear_caches()


def _text(q3, shift=np.zeros(3)):
    text = (DATA / "qe" / "o2-chain-spiral-us.in").read_text()
    text = text.replace("O.pz-rrkjus.UPF", "O.pz-kjpaw.UPF")
    text = text.replace("spiral_q(3) = 0.25", f"spiral_q(3) = {q3!r}")
    for old in POSITIONS:
        before = " O {:.10f} {:.10f} {:.10f}".format(*old)
        assert before in text
        text = text.replace(before, " O {:.10f} {:.10f} {:.10f}".format(*(old + shift)))
    return text


def _build(text):
    system = build_system(parse_pw_input(text))
    return system, tuple(read_upf(DATA / "pseudo" / s.pseudo_file)
                         for s in system.structure.species)


@functools.lru_cache(maxsize=1)
def _converged():
    system, pseudos = _build(_text(Q))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_scf(system, pseudos, conv_thr=1e-10, mixing_beta=0.3, max_iterations=300)
    assert result.converged
    return system, result


def _one(text, density, becsum):
    system, pseudos = _build(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_scf(system, pseudos, conv_thr=1e-300, mixing_beta=0.3, max_iterations=1,
                       starting_density=density, starting_becsum=becsum,
                       diago_thr_init=1e-10).total_energy


def test_the_frozen_energy_of_a_paw_spiral_does_not_move_with_the_atoms():
    system, a = _converged()
    at = np.asarray(system.cell.at, dtype=float)
    density = np.asarray(a.density)
    t = STEP / np.array(density.shape[1:])
    moved_text = _text(Q, t @ at)
    moved_system, pseudos = _build(moved_text)
    calc = Calculation(moved_system, pseudos)
    by_t = SpiralTransport(dq=(0.0, 0.0, Q), positions=np.tile(t, (2, 1)), lattice=at)
    moved = dataclasses.replace(
        a, system=moved_system, density=np.roll(density, tuple(STEP), axis=(1, 2, 3)),
        becsum=transport_becsum(a.becsum, calc.augmentation.species_atoms, by_t))

    frozen = {}
    for name, (text, source) in {"home": (_text(Q), a), "moved": (moved_text, moved)}.items():
        built, pseudos = _build(text)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            frozen[name] = frozen_spiral_landscape(built, pseudos, source, [(0.0, 0.0, QP)])
    assert abs(frozen["moved"].energies[0] - frozen["home"].energies[0]) < 1e-9
    assert frozen["home"].accuracies[0] < 3e-5

    # The control: density and becsum copied, the energies of the two cells part.
    copied = [_one(_text(QP, shift), np.asarray(r.density), r.becsum)
              for shift, r in ((np.zeros(3), a), (t @ at, moved))]
    assert abs(copied[1] - copied[0]) > 1e-5
