"""``ns`` and ``becsum`` of a spiral on the oxygen chain with a U. WRITTEN, NOT RUN.

The cell is the one of Stage 0, ``notes/spin-orbital/stage0/chain.py``:
``o2-chain-spiral-us.in`` with ``O.pbe-kjpaw.UPF`` and ``HUBBARD {ortho-atomic} /
U O-2p 4.0`` (PAW, PBE, two atoms, both off the origin: ``2 pi q.tau`` is 12.1 and
50.2 degrees at q = b3/4). Its free SCF took 122 iterations, 182 s and 2.1 GB on
D22 (``stage0/m1_freerow.log``), more than the two minutes a run may take on the
workstation, so this goes to D22. The chain has two DFT+U solutions (Stage 0
``RECORD.md``), so every comparison between two wavevectors follows one branch
with ``starting_from``, and the one-iteration parts do not depend on the branch.

1. The site identity, one SCF: per atom, ``arg tr ns[1] - phi'_a`` and
   ``arg tr M_+ - phi'_a`` against ``-2 pi q.tau_a``, with ``phi'_a`` the angle of
   ``<m'_+>`` around the atom. The arms are the other sign and zero.
2. The moved state at the same q, one iteration (``check_translation_paw.py`` A
   with ``ns``): density rolled, ``M_+`` and ``ns[1]`` times ``exp(-2 pi i q.t)``,
   ``ns[2]`` times the conjugate. The arms copy ``ns``, or turn it the other way,
   with ``becsum`` right, so that the U term is seen alone.
3. The frozen energy at q', home cell against moved cell, with the arms of
   ``check_translation_paw.py`` B plus "ns copied".
4. With ``held`` on the command line (12 to 31 minutes per constrained SCF in
   Stage 0): the state held along the same turning-frame rows at q and at q',
   and the distance of the transported ``ns`` and ``becsum`` from the held ones
   at q'. This is the reference the two-atom cell needs, since a free SCF
   relaxes the turning-frame angle between A and B.
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np

import common
from common import TWO_PI, atomic_factor, transverse, with_transverse
from check_h_chain import atom_average, degrees, wrap
from check_translation_paw import turned

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "stage0"))
import chain  # noqa: E402

Q, QP = 0.25, 0.31
STEP = np.array([3, 0, 10])
SIGMA = 1.0
FREE = dict(conv_thr=1e-10, max_iterations=300)


def turned_ns(ns, angles, slots):
    """``ns[1] -> ns[1] exp(i angle_a)``, ``ns[2]`` the conjugate factor, per slot."""
    ns = np.array(ns, dtype=complex)
    factor = np.exp(1j * np.asarray(angles))[np.asarray(slots)][:, None, None]
    ns[1] *= factor
    ns[2] *= np.conj(factor)
    return ns


def moved_text(q3, shift):
    text = chain.spiral_text(q3)
    for old, new in zip((chain.TAU_A, chain.TAU_B), (chain.TAU_A + shift, chain.TAU_B + shift)):
        before = " O {:.10f} {:.10f} {:.10f}".format(*old)
        assert before in text
        text = text.replace(before, " O {:.10f} {:.10f} {:.10f}".format(*new))
    return text


def one_iteration(text, density, becsum, ns):
    system, pseudos = common.build(text)
    start = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = common.run_scf(system, pseudos, conv_thr=1e-10, max_iterations=1,
                           starting_density=density, starting_becsum=becsum,
                           starting_ns=ns, diago_thr_init=1e-11)
    return r, time.time() - start


if __name__ == "__main__":
    system, a, seconds = common.scf(chain.spiral_text(Q), **FREE)
    print(f"SCF at q = {Q}: converged={a.converged} it={a.iterations} "
          f"E={a.total_energy:.10f} {seconds:.0f}s", flush=True)
    at = common.lattice(system)
    tau = np.asarray(system.structure.positions_crystal(system.cell), dtype=float)
    density = np.asarray(a.density)
    shape = density.shape[1:]
    m = transverse(density)
    becsum = tuple(None if b is None else np.asarray(b) for b in a.becsum)
    ns = np.asarray(a.ns)
    slots = list(range(ns.shape[1]))          # one slot per oxygen, in atom order
    q, dq = np.array([0.0, 0.0, Q]), np.array([0.0, 0.0, QP - Q])

    print("\n===== 1. the site identity =====")
    (b,) = [x for x in becsum if x is not None]
    for atom in range(len(tau)):
        phi = degrees(atom_average(m, at, tau[atom], SIGMA))
        lab = wrap(-360.0 * float(q @ tau[atom]))
        for name, value in (("ns[1]", np.trace(ns[1, atom])),
                            ("M_+", np.trace(b[1, atom] + 1j * b[2, atom]))):
            got = wrap(degrees(value) - phi)
            print(f"   atom {atom} {name:5s}: arg tr - phi' = {got:+.3f}; -2 pi q.tau = {lab:+.3f} "
                  f"(residual {wrap(got - lab):+.3f}); +2 pi q.tau (residual {wrap(got + lab):+.3f}); "
                  f"zero (residual {got:+.3f})")
        print(f"       ns[2] - ns[1]^dagger: {np.abs(ns[2, atom] - ns[1, atom].conj().T).max():.1e}")

    print("\n===== 2. the moved state at the same q, one iteration =====", flush=True)
    t = STEP / np.array(shape)
    qt = TWO_PI * float(q @ t)
    rolled = np.roll(density, tuple(STEP), axis=(1, 2, 3))
    both = [-qt, -qt]
    r, s = one_iteration(chain.spiral_text(Q), density, becsum, ns)
    print(f"   home cell, the converged state itself: E - E_scf = {r.total_energy - a.total_energy:+.3e} "
          f"dr2 = {r.accuracy:.2e} {s:.0f}s", flush=True)
    for name, angle in (("ns exp(-2 pi i q.t)", -qt), ("ns copied", 0.0), ("ns exp(+2 pi i q.t)", +qt)):
        r, s = one_iteration(moved_text(Q, t @ at), rolled, turned(becsum, both),
                             turned_ns(ns, [angle, angle], slots))
        print(f"   moved cell, {name:20s} E - E_scf = {r.total_energy - a.total_energy:+.3e} "
              f"dr2 = {r.accuracy:.2e} {s:.0f}s", flush=True)

    print("\n===== 3. the frozen energy at q', home cell against moved cell =====", flush=True)
    home_tau, moved_tau = tau, tau + t
    site = lambda positions: -TWO_PI * (positions @ dq)          # noqa: E731
    f_home = atomic_factor(shape, at, home_tau, dq, SIGMA)
    f_moved = atomic_factor(shape, at, moved_tau, dq, SIGMA)
    d_home = with_transverse(density, m * f_home)
    d_moved = with_transverse(rolled, transverse(rolled) * f_moved)
    b_moved, n_moved = turned(becsum, both), turned_ns(ns, both, slots)
    arms = {
        "transported": ((d_home, turned(becsum, site(home_tau)), turned_ns(ns, site(home_tau), slots)),
                        (d_moved, turned(b_moved, site(moved_tau)), turned_ns(n_moved, site(moved_tau), slots))),
        "copied": ((density, becsum, ns), (rolled, b_moved, n_moved)),
        "ns copied": ((d_home, turned(becsum, site(home_tau)), ns),
                      (d_moved, turned(b_moved, site(moved_tau)), n_moved)),
        "ns other sign": ((d_home, turned(becsum, site(home_tau)), turned_ns(ns, -site(home_tau), slots)),
                          (d_moved, turned(b_moved, site(moved_tau)), turned_ns(n_moved, -site(moved_tau), slots))),
    }
    for name, (home, moved) in arms.items():
        rh, sh = one_iteration(chain.spiral_text(QP), *home)
        rm, sm = one_iteration(moved_text(QP, t @ at), *moved)
        print(f"   {name:14s} E_home = {rh.total_energy:.10f} (dr2 {rh.accuracy:.2e}) "
              f"E_moved - E_home = {rm.total_energy - rh.total_energy:+.3e} "
              f"(dr2 {rm.accuracy:.2e}) {sh + sm:.0f}s", flush=True)

    if "held" not in sys.argv[1:]:
        raise SystemExit

    print("\n===== 4. held references at q and q' =====", flush=True)
    angles, lengths, _ = chain.angles(a)
    rows = [chain.in_plane(float(np.mean(lengths)), float(angle)) for angle in angles]
    held = {}
    previous = a
    for q3 in (Q, QP):
        system_h, pseudos_h = chain.spiral(q3, rows=rows)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            previous = common.run_scf(system_h, pseudos_h, starting_from=previous, **chain.HELD)
        held[q3] = previous
        print(f"held at q = {q3}: converged={previous.converged} it={previous.iterations} "
              f"E={previous.total_energy:.10f} angles={chain.angles(previous)[0]}", flush=True)
    ns_q, ns_qp = np.asarray(held[Q].ns), np.asarray(held[QP].ns)
    alpha = np.angle(np.sum(np.conj(transverse(held[QP].density))
                            * transverse(held[Q].density) * f_home))
    gauge = np.exp(1j * alpha)
    for name, angles_ in (("transported", site(home_tau)), ("copied", 0.0 * site(home_tau)),
                          ("other sign", -site(home_tau))):
        value = turned_ns(ns_q, angles_, slots)
        print(f"   ns[1] {name:11s} against exp(i alpha) of the held one at q': "
              f"{np.abs(value[1] - gauge * ns_qp[1]).max():.3e}")
