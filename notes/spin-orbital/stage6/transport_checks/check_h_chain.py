"""The transport of a spiral state on the offset hydrogen chain, with and without a U.

``tests/data/qe/h-chain-spiral-offset.in`` (one atom at crystal (0.1, 0.05, 0.3),
norm-conserving, so there is no ``becsum``). Two variants:

* ``plain``: the file as it is, at q = 0.40 -> 0.46, where it has a moment
  (``probe_moment.log``: at q = 0.25, the value in the file, it converges to a
  nonmagnetic state);
* ``U``: the file plus ``HUBBARD {ortho-atomic} / U H-1s 3.0``, at q = 0.25 ->
  0.31, which adds ``ns``.

What is measured (TRANSPORT.md, "The numerical check"), each one able to fail:

1. the site identity, one SCF: ``arg ns[1] - arg <m'_+>_atom`` against
   ``-2 pi q.tau`` (the other sign and zero are the arms);
2. the phase slope inside the atom: ``arg[m'_+(q') conj(m'_+(q))]`` against
   ``2 pi dq.(r - tau)``; +1 is the rigid moment, 0 the copy, -1 the conjugate;
3. the distance of each arm of the density from the converged density at q',
   with the global spin rotation about z minimised out (it is a symmetry, and
   the SCF's own choice of it is not controlled, see 5);
4. the relative angle between ``ns`` and the density after the transport,
   against the converged one at q';
5. the start: where the default start leaves the global angle, and where a start
   with ``ns`` turned to the laboratory frame leaves it.
"""
import sys

import numpy as np

import common
from common import TWO_PI, atomic_factor, minimum_image, transverse

BASE = (common.QE / "h-chain-spiral-offset.in").read_text()
assert "spiral_q(3) = 0.25" in BASE and " H 0.1 0.05 0.3" in BASE
HUBBARD = "HUBBARD {ortho-atomic}\nU H-1s 3.0\n"
TAU = np.array([0.1, 0.05, 0.3])
OPTIONS = dict(conv_thr=1e-12, mixing_beta=0.3, max_iterations=400)


def text_at(q3, tail="", tau=TAU):
    text = BASE.replace("spiral_q(3) = 0.25", f"spiral_q(3) = {q3!r}")
    text = text.replace(" H 0.1 0.05 0.3", " H {:.12f} {:.12f} {:.12f}".format(*tau))
    return text + tail


def degrees(z):
    return float(np.degrees(np.angle(z)))


def wrap(angle_deg):
    return (angle_deg + 180.0) % 360.0 - 180.0


def atom_average(pair, at, tau, sigma=1.0):
    """``<m'_+>`` around the atom: a Gaussian of width ``sigma`` bohr, nearest image."""
    d = minimum_image(pair.shape, tau) @ at
    return np.sum(np.exp(-np.sum(d**2, axis=-1) / sigma**2) * pair)


def slope(numerator, denominator, at, tau, wavevector, radius=1.5):
    """Weighted fit of ``arg(numerator conj(denominator))`` to ``s 2 pi wavevector.d + c``."""
    d = minimum_image(numerator.shape, tau)
    inside = np.sum((d @ at) ** 2, axis=-1) < radius**2
    x = TWO_PI * (d @ wavevector)[inside]
    ratio = (numerator * np.conj(denominator))[inside]
    ratio = ratio * np.exp(-1j * np.angle(np.sum(ratio)))
    theta = np.angle(ratio)
    w = np.abs(denominator[inside]) ** 2
    xm = x - np.sum(w * x) / np.sum(w)
    tm = theta - np.sum(w * theta) / np.sum(w)
    return float(np.sum(w * xm * tm) / np.sum(w * xm * xm))


def gauge_distance(x, y, volume):
    """``min_alpha ||x - e^{i alpha} y||``, ``alpha`` in degrees, and ``min_c ||x - c y||``.

    The second lets one complex number ``c`` scale ``y`` as well, which takes
    out a change of the length of the moment between the two wavevectors.
    """
    overlap = np.sum(np.conj(y) * x)
    xx, yy = np.sum(np.abs(x) ** 2), np.sum(np.abs(y) ** 2)
    d2 = xx + yy - 2.0 * np.abs(overlap)
    shape2 = xx - np.abs(overlap) ** 2 / yy
    scale = np.sqrt(volume / x.size)
    return (float(np.sqrt(max(d2, 0.0)) * scale), degrees(overlap),
            float(np.sqrt(max(shape2, 0.0)) * scale))


def run_pair(label, tail, q, qp):
    print(f"\n===== {label}: q = {q} -> q' = {qp} =====", flush=True)
    dq = np.array([0.0, 0.0, qp - q])
    qv, qpv = np.array([0.0, 0.0, q]), np.array([0.0, 0.0, qp])
    system, a, sa = common.scf(text_at(q, tail), **OPTIONS)
    _, b, sb = common.scf(text_at(qp, tail), **OPTIONS)
    at = common.lattice(system)
    volume = abs(np.linalg.det(at))
    for name, r, s in (("q", a, sa), ("q'", b, sb)):
        print(f"SCF at {name}: converged={r.converged} it={r.iterations} "
              f"|m|={r.absolute_magnetization:.4f} E={r.total_energy:.10f} {s:.0f}s")
    ma, mb = transverse(a.density), transverse(b.density)
    phi_a, phi_b = degrees(atom_average(ma, at, TAU)), degrees(atom_average(mb, at, TAU))
    print(f"turning-frame angle at the atom: {phi_a:+.3f} deg at q, {phi_b:+.3f} deg at q'")

    # 1. the site identity
    if a.ns is not None:
        print("1. site identity, arg ns[1] - arg <m'_+>_atom (degrees):")
        for name, r, m, w in (("q", a, ma, qv), ("q'", b, mb, qpv)):
            ns = np.asarray(r.ns)
            got = wrap(degrees(ns[1, 0, 0, 0]) - degrees(atom_average(m, at, TAU)))
            lab = wrap(-360.0 * float(w @ TAU))
            print(f"   {name}: measured {got:+.4f}; -2 pi q.tau = {lab:+.4f} "
                  f"(residual {wrap(got - lab):+.4f}); +2 pi q.tau = {-lab:+.4f} "
                  f"(residual {wrap(got + lab):+.4f}); zero (residual {got:+.4f})")
            print(f"       ns[2] = conj(ns[1]): {abs(ns[2, 0, 0, 0] - np.conj(ns[1, 0, 0, 0])):.1e}")

    # 2. the phase slope inside the atom
    print("2. phase slope inside the atom (1.5 bohr):")
    print(f"   arg m'_+(q)  against 2 pi q.d : {slope(ma, np.abs(ma) + 0j, at, TAU, qv):+.4f}")
    print(f"   arg m'_+(q') against 2 pi q'.d: {slope(mb, np.abs(mb) + 0j, at, TAU, qpv):+.4f}")
    print(f"   arg[m'_+(q') conj(m'_+(q))] against 2 pi dq.d: "
          f"{slope(mb, ma, at, TAU, dq):+.4f}   (+1 rigid, 0 copy, -1 conjugate)")

    # 3. the density arms against the converged density at q'
    print("3. distance of m'_+ from the converged one at q', global rotation minimised:")
    norm = float(np.sqrt(np.sum(np.abs(mb) ** 2) * volume / mb.size))
    arms = {"copy": ma}
    for sigma in (1.0, 2.0):
        for name, kw in (("transport", {}), ("phase-averaged", dict(combine="phase")),
                         ("conjugate", dict(sign=-1.0)), ("origin", dict(reference="origin"))):
            arms[f"{name} sigma={sigma}"] = ma * atomic_factor(
                ma.shape, at, TAU, dq, sigma, **kw)
    alphas = {}
    for name, field in arms.items():
        d, alpha, shape = gauge_distance(field, mb, volume)
        alphas[name] = alpha
        print(f"   {name:26s} {d:.4e}  ({d / norm:.3e} of ||m'_+||), alpha = {alpha:+.3f} deg; "
              f"length scaled out {shape / norm:.3e}")
    charge = common.distance(np.asarray(a.density)[[0, 3]], np.asarray(b.density)[[0, 3]], volume)
    print(f"   charge and m_z, the same in every arm: {charge:.4e}")
    f = atomic_factor(ma.shape, at, TAU, dq, 1.0)
    print(f"   min |F| at sigma=1: {np.abs(f).min():.4f}; cos(pi dq.a3) = "
          f"{np.cos(np.pi * dq[2]):.4f}")

    # 4. ns after the transport, in the gauge of the density
    if a.ns is not None:
        print("4. ns[1] after the transport, against the converged one at q' "
              "(gauge alpha of the transported density):")
        na, nb = np.asarray(a.ns)[1, 0, 0, 0], np.asarray(b.ns)[1, 0, 0, 0]
        turn = np.exp(-1j * TWO_PI * float(dq @ TAU))
        density_name = "transport sigma=1.0"
        gauge = np.exp(1j * np.radians(alphas[density_name]))
        for name, value in (("ns[1] exp(-2 pi i dq.tau)", na * turn),
                            ("ns[1] copied", na),
                            ("ns[1] exp(+2 pi i dq.tau)", na * np.conj(turn))):
            print(f"   {name:28s} |ns_T - e^(i alpha) ns(q')| = {abs(value - gauge * nb):.3e}, "
                  f"angle {wrap(degrees(value) - degrees(gauge * nb)):+.4f} deg")
        gauge_o = np.exp(1j * np.radians(alphas["origin sigma=1.0"]))
        print(f"   with the density referred to the origin and ns copied: "
              f"{abs(na - gauge_o * nb):.3e}  (one atom: a global rotation of the transport)")
        print(f"   2 pi dq.tau = {360.0 * float(dq @ TAU):.4f} deg")
    return system, a


def start_check():
    print("\n===== 5. the start (U cell, q = 0.25) =====", flush=True)
    from defuqumat.scf.driver import Calculation
    q = np.array([0.0, 0.0, 0.25])
    text = text_at(0.25, HUBBARD)
    system, pseudos = common.build(text)
    at = common.lattice(system)
    ns0 = np.asarray(Calculation(system, pseudos).starting_ns())
    print(f"default starting ns[1] = {ns0[1, 0, 0, 0]:.4f} (angle {degrees(ns0[1, 0, 0, 0]):+.2f} deg); "
          f"the starting density has the moment at 0 deg in the turning frame, "
          f"whose laboratory angle at the atom is {wrap(-360.0 * float(q @ TAU)):+.2f} deg")
    turn = np.exp(-1j * TWO_PI * float(q @ TAU))
    turned = ns0.copy()
    turned[1] *= turn
    turned[2] *= np.conj(turn)
    wrong = ns0.copy()
    wrong[1] *= np.conj(turn)
    wrong[2] *= turn
    for name, start in (("default", None), ("ns turned by -2 pi q.tau", turned),
                        ("ns turned by +2 pi q.tau", wrong)):
        options = dict(OPTIONS) if start is None else dict(OPTIONS, starting_ns=start)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = common.run_scf(system, pseudos, **options)
        m = transverse(r.density)
        print(f"   {name:26s} it={r.iterations:3d} E={r.total_energy:.10f} "
              f"final turning-frame angle {degrees(atom_average(m, at, TAU)):+.3f} deg, "
              f"arg ns[1] {degrees(np.asarray(r.ns)[1, 0, 0, 0]):+.3f} deg")


def helper_check(system):
    print("\n===== the factor F: periodicity and translation =====")
    at = common.lattice(system)
    shape, dq = (27, 27, 12), np.array([0.0, 0.0, 0.06])
    f = atomic_factor(shape, at, TAU, dq, 1.0)
    moved = atomic_factor(shape, at, TAU + np.array([0.0, 0.0, 1.0]), dq, 1.0, images=3)
    print(f"atom moved by a lattice vector: max |dF| = {np.abs(f - moved).max():.1e} "
          "(image sum truncated at 2 against 3)")
    step = np.array([3, 0, 2])
    shifted = atomic_factor(shape, at, TAU + step / np.array(shape), dq, 1.0)
    rolled = np.roll(f, tuple(step), axis=(0, 1, 2))
    print(f"atom moved by a grid vector against np.roll: max |dF| = {np.abs(shifted - rolled).max():.1e}")
    naive = np.exp(1j * TWO_PI * ((common.crystal_grid(shape) - TAU) @ dq))
    jump = np.abs(naive[:, :, 0] - naive[:, :, -1]).max()
    smooth = np.abs(f[:, :, 0] - f[:, :, -1]).max()
    print(f"jump across the cell face z = 0: exp(i dq.(r - tau)) on [0,1): {jump:.3f}; F: {smooth:.3f}")


if __name__ == "__main__":
    which = sys.argv[1:] or ["plain", "U", "start", "helper"]
    system = None
    if "plain" in which:
        system, _ = run_pair("plain", "", 0.40, 0.46)
    if "U" in which:
        system, _ = run_pair("U H-1s 3 eV", HUBBARD, 0.25, 0.31)
    if "start" in which:
        start_check()
    if "helper" in which:
        if system is None:
            system, _ = common.build(text_at(0.25))
        helper_check(system)
