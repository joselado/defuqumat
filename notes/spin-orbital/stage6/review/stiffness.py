"""Second read of Stage 6b: what the excess of the frozen curvature is made of.

``python stiffness.py <cell> <q0> <dq> [ecutwfc]`` with ``cell`` one of ``h_u``, ``h_plain``
(the stand-in cells of ``runs/stage6.py``).

The one-iteration total E_HF of an input X near the converged state C of q' is
E_HF[X] = E[C] + Q(X - C), a quadratic form. With T the transported state of q0,
D = Q(T - C) / dq^2 is the excess of the frozen curvature on one side. This
script takes it apart with states that keep |m| <= n at every point (a state is
only ever shrunk, never stretched):

* total      Q(T - C), and the same after a global rotation of T (a symmetry: must not move);
* length     c is the real projection of the transverse pair of T on that of C
             (after the global rotation). Where c < 1, Q(c C - C) is measured
             directly; where c > 1, A = Q((1 - e) C - C) / e^2 is measured with
             e = 0.02 and 0.04 and the length part is A (c - 1)^2;
* the rest   where c > 1, Q(T / c - C): the transported state shrunk to the
             converged length, so only its shape and its charge differ;
* width      the same total with Gaussian weights of 2 bohr;
* twist      the same total with F built from lam * dq, lam = 0.8 and 1.2 (the
             site angle of ns as in the code): where the minimum in lam is;
* sphere     T with its density cut to the density sphere, against T.

It also prints the slope d|m|/dq from the three converged states.
"""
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
if len(sys.argv) > 4:
    stage6.H_ECUT[0] = float(sys.argv[4])
TEXT = getattr(stage6, CELL)
OPTIONS = dict(conv_thr=1e-12, mixing_beta=0.3, max_iterations=400)
HAS_U = CELL.endswith("_u")


def pair(density):
    density = np.asarray(density)
    return density[1] + 1j * density[2]


def with_pair(density, value):
    out = np.array(np.asarray(density), copy=True)
    out[1], out[2] = value.real, value.imag
    return out


def scaled(density, ns, factor):
    """The transverse pair and ``ns[1]``, ``ns[2]`` times a real ``factor``."""
    out = with_pair(density, factor * pair(density))
    if ns is None:
        return out, None
    turned = np.array(np.asarray(ns), copy=True)
    turned[1] *= factor
    turned[2] *= factor
    return out, turned


def rotated(density, ns, alpha):
    """A global rotation by ``alpha`` about the spiral axis: a symmetry."""
    out = with_pair(density, np.exp(1j * alpha) * pair(density))
    if ns is None:
        return out, None
    turned = np.array(np.asarray(ns), copy=True)
    turned[1] *= np.exp(1j * alpha)
    turned[2] *= np.exp(-1j * alpha)
    return out, turned


def overshoot(density):
    """max(|m| - n) over the grid, in units of max(n): above zero the state is not physical."""
    density = np.asarray(density)
    m = np.sqrt(density[1] ** 2 + density[2] ** 2 + density[3] ** 2)
    return float(np.max(m - density[0]) / np.max(density[0]))


def energy(q, density, ns):
    r = stage6.one_iteration(TEXT(q), density=density, ns=ns)
    return float(r.total_energy), r.history[-1].get("davidson_unconverged")


def moment(result):
    return float(np.linalg.norm(result.magnetization_vector))


def gradient(q, result):
    from defuqumat.forces.spiral import compute_spiral_gradient

    system, pseudos = stage6.build(TEXT(q))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(np.asarray(compute_spiral_gradient(Calculation(system, pseudos),
                                                        result).gradient)[2])


_, _, a, _ = stage6.scf(TEXT(Q0), **OPTIONS)
print(f"{CELL}: q0 = {Q0}, dq = {DQ}, ecutwfc = {stage6.H_ECUT[0]}: it={a.iterations} "
      f"|m|={moment(a):.5f} E={a.total_energy:.12f}", flush=True)
sides = {}
for sign in (-1.0, +1.0):
    q = round(Q0 + sign * DQ, 12)
    system, pseudos, c, _ = stage6.scf(TEXT(q), starting_from=a, **OPTIONS)
    assert c.converged
    sides[sign] = (q, system, pseudos, c)
m_minus, m_plus = moment(sides[-1.0][3]), moment(sides[+1.0][3])
slope = (m_plus - m_minus) / (2.0 * DQ)
print(f"|m| at q0 -+ dq: {m_minus:.5f} {m_plus:.5f}; d|m|/dq = {slope:+.4f} mu_B per r.l.u., "
      f"second difference {(m_plus + m_minus - 2 * moment(a)) / DQ**2:+.3f}", flush=True)
g = [gradient(sides[s][0], sides[s][3]) for s in (-1.0, +1.0)]
k_conv = (g[1] - g[0]) / (2.0 * DQ)
print(f"dE/dq at q0 -+ dq: {g[0]:+.6f} {g[1]:+.6f}; K_conv = {k_conv:+.5f} Ry per r.l.u.^2", flush=True)

total_d = 0.0
for sign in (-1.0, +1.0):
    q, system, pseudos, c = sides[sign]
    print(f"--- q' = {q}", flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calc = Calculation(system, pseudos)
    state = continued_state(a, calc, magnetization="carry", wavefunctions=False)
    t_density = np.asarray(state.density)
    t_ns = None if state.ns is None else np.asarray(state.ns)
    c_density = np.asarray(c.density)
    c_ns = None if c.ns is None else np.asarray(c.ns)
    e_c = float(c.total_energy)
    e_cc, unconverged = energy(q, c_density, c_ns)
    print(f"  E_HF[C] - E[C] = {e_cc - e_c:+.2e} Ry (the fixed point; Davidson rows not "
          f"settled: {unconverged})", flush=True)
    e_t, unconverged = energy(q, t_density, t_ns)
    q_total = e_t - e_c
    total_d += q_total / DQ**2
    print(f"  total     Q(T - C) = {q_total:+.4e} Ry, D = {q_total / DQ**2:+.5f}  "
          f"(Davidson rows not settled: {unconverged})", flush=True)

    # The global rotation that brings T closest to C, then the real projection.
    overlap = np.sum(np.conj(pair(c_density)) * pair(t_density))
    alpha = -np.angle(overlap)
    r_density, r_ns = rotated(t_density, t_ns, alpha)
    e_r, _ = energy(q, r_density, r_ns)
    proj = float(np.real(np.sum(np.conj(pair(c_density)) * pair(r_density)))
                 / np.sum(np.abs(pair(c_density)) ** 2))
    rest = pair(r_density) - proj * pair(c_density)
    shape = float(np.sqrt(np.sum(np.abs(rest) ** 2) / np.sum(np.abs(pair(c_density)) ** 2)))
    charge = float(np.sqrt(np.sum((r_density[[0, 3]] - c_density[[0, 3]]) ** 2)
                           / np.sum(c_density[0] ** 2)))
    print(f"  rotation  alpha = {np.degrees(alpha):+.4f} deg, E moves by {e_r - e_t:+.2e} Ry", flush=True)
    print(f"  c = {proj:.6f} (c - 1 = {proj - 1:+.5f}); the rest of the pair {shape:.3e} of |m'_+|; "
          f"the charge and m_z {charge:.3e} of |n|", flush=True)
    if c_ns is not None:
        c_ns_proj = float(np.real(np.sum(np.conj(c_ns[1]) * r_ns[1])) / np.sum(np.abs(c_ns[1]) ** 2))
        print(f"  ns[1]: projection {c_ns_proj:.6f}, the rest "
              f"{float(np.max(np.abs(r_ns[1] - c_ns_proj * c_ns[1]))):.2e}; "
              f"ns[0], ns[3] differ by {float(np.max(np.abs(r_ns[[0, 3]] - c_ns[[0, 3]]))):.2e}",
              flush=True)

    # The length part.
    if proj < 1.0:
        d_len, n_len = scaled(c_density, c_ns, proj)
        q_len = energy(q, d_len, n_len)[0] - e_c
        print(f"  length    Q(c C - C) = {q_len:+.4e} Ry measured, {q_len / q_total:.3f} of the total",
              flush=True)
    else:
        coefficient = []
        for e in (0.02, 0.04):
            d_len, n_len = scaled(c_density, c_ns, 1.0 - e)
            coefficient.append((energy(q, d_len, n_len)[0] - e_c) / e**2)
        q_len = coefficient[0] * (proj - 1.0) ** 2
        print(f"  length    A = {coefficient[0]:.5f}, {coefficient[1]:.5f} Ry (e = 0.02, 0.04); "
              f"A (c - 1)^2 = {q_len:+.4e} Ry, {q_len / q_total:.3f} of the total", flush=True)
        d_rest, n_rest = scaled(r_density, r_ns, 1.0 / proj)
        q_rest = energy(q, d_rest, n_rest)[0] - e_c
        print(f"  the rest  Q(T / c - C) = {q_rest:+.4e} Ry, {q_rest / q_total:.3f} of the total; "
              f"length + rest = {(q_len + q_rest) / q_total:.3f}", flush=True)

    # The width and the twist of F.
    base = SpiralTransport.between(a.system, a.system.spiral_q, system.spiral_q)
    for label, width, lam in (("width 2 ", 2.0, 1.0), ("lam 0.8 ", 1.0, 0.8), ("lam 1.2 ", 1.0, 1.2)):
        import dataclasses

        twist = dataclasses.replace(base, width=width, dq=tuple(lam * x for x in base.dq))
        factor = transport_factor(c_density.shape[1:], twist)
        density = transport_density(np.asarray(a.density), base, factor=factor)
        ns = None if a.ns is None else np.asarray(transport_ns(np.asarray(a.ns), calc.hubbard.atoms, base))
        value = energy(q, density, ns)[0] - e_c
        print(f"  {label}  Q = {value:+.4e} Ry, D = {value / DQ**2:+.5f}  "
              f"(|m| - n overshoot {overshoot(density):+.1e})", flush=True)

    # The cut to the density sphere.
    dense = calc.basis.dense
    mask = np.zeros(int(np.prod(dense.grid)), dtype=bool)
    mask[np.asarray(dense.fft_index).ravel()] = True
    mask = mask.reshape(tuple(dense.grid))

    def cut(field):
        return np.fft.ifftn(np.where(mask, np.fft.fftn(field), 0.0))

    check = float(np.max(np.abs(cut(pair(c_density)) - pair(c_density))))
    cut_pair = cut(pair(t_density))
    outside = float(np.sqrt(np.sum(np.abs(cut_pair - pair(t_density)) ** 2)
                            / np.sum(np.abs(pair(t_density)) ** 2)))
    value = energy(q, with_pair(t_density, cut_pair), t_ns)[0] - e_t
    print(f"  sphere    the converged pair moves by {check:.1e} under the cut (the mask is right if "
          f"zero); T has {outside:.2e} of its pair outside; E_HF moves by {value:+.2e} Ry "
          f"against the total {q_total:+.2e}", flush=True)

print(f"R = 1 + [D(-) + D(+)] / K_conv = {1.0 + total_d / k_conv:.3f}", flush=True)
