"""Second read of Stage 6b: the excess of the frozen curvature, directions against lengths.

``python stiffness2.py <cell> <q0> <dq>`` with ``cell`` one of ``h_u``, ``h_plain``.

``stiffness.py`` showed that one common factor on the transverse pair is not the
mode that separates (the pair is saturated near the nucleus and changes in the
tails). Here the split is point by point, between C, the converged state of q',
and T, the state of q0 carried there (Q(X - C) = E_HF[X] - E[C], one iteration):

* directions  the charge, m_z, |m'_+(r)|, ``ns[0]``, ``ns[3]`` and |ns[1]| of C,
              with the phase of the pair and of ``ns[1]`` of T at every point:
              what the directions of the carried state cost;
* lengths     the charge, m_z, |m'_+(r)|, the diagonal ``ns`` and |ns[1]| of T,
              with the phases of C: what the frozen lengths and charge cost.

Both keep |m| <= n at every point, since each takes n, m_z and |m'_+| from one
physical state. Then the same total for F over its modulus (no drop of |m|
between the atoms) and for the widths 0.5, 0.7 and 1.4 bohr.
"""
import dataclasses
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runs"))
import stage6  # noqa: E402

from defuqumat.scf.continuation import continued_state  # noqa: E402
from defuqumat.scf.driver import Calculation  # noqa: E402
from defuqumat.scf.spiral_transport import (  # noqa: E402
    SpiralTransport, transport_density, transport_factor, transport_ns)

CELL, Q0, DQ = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
TEXT = getattr(stage6, CELL)
OPTIONS = dict(conv_thr=1e-12, mixing_beta=0.3, max_iterations=400)


def pair(density):
    density = np.asarray(density)
    return density[1] + 1j * density[2]


def mixed(lengths, phases, lengths_ns, phases_ns):
    """n, m_z and the moduli of one state with the phases of the other."""
    lengths = np.asarray(lengths)
    unit = pair(phases) / np.maximum(np.abs(pair(phases)), 1e-300)
    value = np.abs(pair(lengths)) * unit
    out = np.array(lengths, copy=True)
    out[1], out[2] = value.real, value.imag
    if lengths_ns is None:
        return out, None
    ns = np.array(np.asarray(lengths_ns), copy=True)
    unit = np.asarray(phases_ns)[1] / np.maximum(np.abs(np.asarray(phases_ns)[1]), 1e-300)
    ns[1] = np.abs(ns[1]) * unit
    ns[2] = np.conj(np.swapaxes(ns[1], -1, -2))
    return out, ns


def energy(q, density, ns):
    return float(stage6.one_iteration(TEXT(q), density=density, ns=ns).total_energy)


_, _, a, _ = stage6.scf(TEXT(Q0), **OPTIONS)
print(f"{CELL}: q0 = {Q0}, dq = {DQ}: |m| = {np.linalg.norm(a.magnetization_vector):.5f}", flush=True)
for sign in (-1.0, +1.0):
    q = round(Q0 + sign * DQ, 12)
    system, pseudos, c, _ = stage6.scf(TEXT(q), starting_from=a, **OPTIONS)
    assert c.converged
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calc = Calculation(system, pseudos)
    state = continued_state(a, calc, magnetization="carry", wavefunctions=False)
    t_density = np.asarray(state.density)
    t_ns = None if state.ns is None else np.asarray(state.ns)
    c_density = np.asarray(c.density)
    c_ns = None if c.ns is None else np.asarray(c.ns)
    e_c = float(c.total_energy)
    total = energy(q, t_density, t_ns) - e_c
    print(f"--- q' = {q}: |m| = {np.linalg.norm(c.magnetization_vector):.5f}; "
          f"total Q(T - C) = {total:+.4e} Ry, D = {total / DQ**2:+.5f}", flush=True)
    directions = energy(q, *mixed(c_density, t_density, c_ns, t_ns)) - e_c
    lengths = energy(q, *mixed(t_density, c_density, t_ns, c_ns)) - e_c
    print(f"  directions of T, lengths of C: Q = {directions:+.4e} Ry, {directions / total:.3f} of the total",
          flush=True)
    print(f"  lengths of T, directions of C: Q = {lengths:+.4e} Ry, {lengths / total:.3f} of the total; "
          f"sum {(directions + lengths) / total:.3f}", flush=True)
    base = SpiralTransport.between(a.system, a.system.spiral_q, system.spiral_q)
    ns = None if a.ns is None else np.asarray(transport_ns(np.asarray(a.ns), calc.hubbard.atoms, base))
    factor = transport_factor(c_density.shape[1:], base)
    print(f"  |F| between {np.min(np.abs(factor)):.5f} and {np.max(np.abs(factor)):.5f}", flush=True)
    unit = transport_density(np.asarray(a.density), base, factor=factor / np.abs(factor))
    value = energy(q, unit, ns) - e_c
    print(f"  F over its modulus: Q = {value:+.4e} Ry, D = {value / DQ**2:+.5f}", flush=True)
    for width in (0.5, 0.7, 1.4):
        factor = transport_factor(c_density.shape[1:], dataclasses.replace(base, width=width))
        density = transport_density(np.asarray(a.density), base, factor=factor)
        value = energy(q, density, ns) - e_c
        print(f"  width {width}: Q = {value:+.4e} Ry, D = {value / DQ**2:+.5f}", flush=True)
