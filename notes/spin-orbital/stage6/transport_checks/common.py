"""Shared pieces of the transport checks of Stage 6 (notes/spin-orbital/stage6/TRANSPORT.md).

Every script here prints ``defuqumat.__file__`` first: the package is installed
editable from the main checkout, so a script run from a worktree needs
``PYTHONPATH=<worktree>``.

Conventions used below, derived in TRANSPORT.md from the code:

* the density of a spiral is in the turning frame, ``m'_+ = rho[1] + i rho[2] =
  2 conj(U_up) U_dn`` (scf/density.py), and the laboratory pair is
  ``m_+ = m'_+ exp(-i q.r)``;
* ``becsum`` and ``ns`` are laboratory values of the atom at its stored position,
  ``M_+ = becsum[1] + i becsum[2]`` and ``ns[1]`` (packed index ``2*0 + 1``,
  ``conj(p_up) p_dn``) both carry ``exp(-i q.tau_a)`` against the turning frame.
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


def build(text):
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    return system, pseudos


def scf(text, **options):
    """One SCF of an input text; returns ``(system, result, seconds)``."""
    system, pseudos = build(text)
    start = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_scf(system, pseudos, **options)
    return system, result, time.time() - start


def lattice(system):
    """``(3, 3)`` lattice vectors in bohr, rows (``Cell.at`` is already in bohr)."""
    at = np.asarray(system.cell.at, dtype=float)
    assert abs(abs(np.linalg.det(at)) - float(system.cell.volume)) < 1e-8 * float(system.cell.volume)
    return at


def crystal_grid(shape):
    """``(n1, n2, n3, 3)`` crystal coordinates of the FFT points, in [0, 1)."""
    axes = [np.arange(n) / n for n in shape]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)


def transverse(density):
    """``m'_+ = m'_x + i m'_y`` of a ``(4, n1, n2, n3)`` turning-frame density."""
    density = np.asarray(density)
    return density[1] + 1j * density[2]


def with_transverse(density, pair):
    density = np.array(density, dtype=float)
    density[1], density[2] = pair.real, pair.imag
    return density


def atomic_factor(shape, at, tau_crystal, dq_crystal, sigma, images=2, sign=+1.0,
                  reference="atom", combine="factor"):
    """The periodic factor ``F(r)`` that carries ``m'_+`` from q to q' with rigid moments.

    ``F(r) = sum_{a,R} w_{aR}(r) exp(i s dq.(r - tau_a - R))`` with Gaussian
    weights of width ``sigma`` (bohr) centred on every atom and every image,
    normalised to one at each point, so ``F`` is lattice periodic for any ``dq``.

    ``sign = -1`` is the conjugate arm. ``reference = "origin"`` measures the
    phase from the lattice point ``R`` and not from the atom ``tau_a + R``, the
    arm that forgets the atomic position. ``combine = "phase"`` returns
    ``F / |F|``, the arm that averages the factor and then restores its modulus.

    ``at`` is ``(3, 3)`` lattice vectors in bohr, rows; positions and ``dq`` are
    in crystal coordinates (``dq`` of the reciprocal basis, as ``spiral_q``).
    """
    x = crystal_grid(shape)                               # (n1, n2, n3, 3)
    tau = np.atleast_2d(np.asarray(tau_crystal, dtype=float))
    dq = np.asarray(dq_crystal, dtype=float)
    shifts = np.array([[i, j, k] for i in range(-images, images + 1)
                       for j in range(-images, images + 1)
                       for k in range(-images, images + 1)], dtype=float)
    numerator = np.zeros(shape, dtype=complex)
    denominator = np.zeros(shape)
    for a in range(len(tau)):
        for shift in shifts:
            d = x - tau[a] - shift                        # crystal displacement
            cart = d @ at
            weight = np.exp(-np.sum(cart**2, axis=-1) / sigma**2) + 1.0e-300
            arm = d if reference == "atom" else x - shift
            numerator += weight * np.exp(sign * 1j * TWO_PI * (arm @ dq))
            denominator += weight
    factor = numerator / denominator
    if combine == "phase":
        factor = factor / np.abs(factor)
    return factor


def minimum_image(shape, tau_crystal):
    """Crystal displacement of each FFT point from the nearest image of one atom."""
    d = crystal_grid(shape) - np.asarray(tau_crystal, dtype=float)
    return d - np.round(d)


def distance(a, b, volume):
    """L2 distance of two real-space fields, ``sqrt(int |a - b|^2 d^3r)``."""
    a, b = np.asarray(a), np.asarray(b)
    return float(np.sqrt(np.sum(np.abs(a - b) ** 2) * volume / np.prod(a.shape[-3:])))
