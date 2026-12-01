"""The common translation on the two-oxygen PAW chain: one iteration from a moved state.

``o2-chain-spiral-us.in`` with ``O.pz-kjpaw.UPF`` (the swap its header names), so
that ``becsum`` enters the first Hamiltonian through the one-centre terms. The
state converged at q is moved by a grid vector t and handed to the cell whose
atoms are moved by t, for ONE iteration at a tight diagonalization threshold.

A. At the same q. If ``becsum`` is the laboratory value of the atom at its stored
   position, the moved state is (density rolled, ``M_+ exp(-2 pi i q.t)``) and it
   is already self-consistent: the energy is the converged one and the first
   ``dr2`` is at the floor. The arms copy ``M_+`` or turn it the other way.

A2. One atom moved by a lattice vector, at the same q (``A2`` on the command
   line runs this part alone; its log is ``check_translation_paw_A2.log``). Atom
   B is stored at ``tau_B + a3``. The density does not change, and if the site
   phase uses the stored position, ``M_+`` of atom B is the old one times
   ``exp(-2 pi i q.a3)``, 90 degrees at q = b3/4. The arm copies ``M_+``, which
   is what a folded position would give.

B. At q' = q + dq, the frozen energy of Stage 6b in small. The state is carried
   to q' in the home cell (density times F, ``M_+ exp(-2 pi i dq.tau_a)``) and
   in the moved cell (from the moved state, with ``tau_a + t``). The one-iteration
   energy must be the same in the two cells. The arms: nothing transported, the
   density only, ``M_+`` with the other sign.

``starting_wavefunctions`` are not moved; the first diagonalization starts from
the atomic orbitals and is converged to ``diago_thr_init``.
"""
import sys
import time
import warnings

import numpy as np

import common
from common import TWO_PI, atomic_factor, transverse, with_transverse

BASE = (common.QE / "o2-chain-spiral-us.in").read_text().replace(
    "O.pz-rrkjus.UPF", "O.pz-kjpaw.UPF")
assert "O.pz-kjpaw.UPF" in BASE and "spiral_q(3) = 0.25" in BASE
POSITIONS = np.array([[0.0, 0.0, 0.7], [3.0, 1.0, 2.9]])
STEP = np.array([3, 0, 10])
Q, QP = 0.25, 0.31
SIGMA = 1.0


def text_at(q3, shift=None, atoms=(0, 1)):
    text = BASE.replace("spiral_q(3) = 0.25", f"spiral_q(3) = {q3!r}")
    if shift is not None:
        moved = POSITIONS.copy()
        moved[list(atoms)] += shift
        for old, new in zip(POSITIONS, moved):
            before = " O {:.10f} {:.10f} {:.10f}".format(*old)
            assert before in text
            text = text.replace(before, " O {:.10f} {:.10f} {:.10f}".format(*new))
    return text


def one_iteration(text, density, becsum):
    system, pseudos = common.build(text)
    start = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = common.run_scf(system, pseudos, conv_thr=1e-10, mixing_beta=0.3, max_iterations=1,
                           starting_density=density, starting_becsum=becsum,
                           diago_thr_init=1e-11)
    return r, time.time() - start


def turned(becsum, angles):
    """``M_+ -> M_+ exp(i angle_a)`` per atom, on the stored real components."""
    out = []
    for block in becsum:
        if block is None:
            out.append(None)
            continue
        block = np.array(block, dtype=float)
        plus = (block[1] + 1j * block[2]) * np.exp(1j * np.asarray(angles))[:, None, None]
        block[1], block[2] = plus.real, plus.imag
        out.append(block)
    return tuple(out)


if __name__ == "__main__":
    system, a, seconds = common.scf(text_at(Q), conv_thr=1e-10, mixing_beta=0.3,
                                    max_iterations=300)
    print(f"SCF at q = {Q}: converged={a.converged} it={a.iterations} "
          f"|m|={a.absolute_magnetization:.4f} E={a.total_energy:.10f} {seconds:.0f}s", flush=True)
    at = common.lattice(system)
    tau = np.asarray(system.structure.positions_crystal(system.cell), dtype=float)
    density = np.asarray(a.density)
    shape = density.shape[1:]
    t = STEP / np.array(shape)
    becsum = tuple(None if b is None else np.asarray(b) for b in a.becsum)
    rolled = np.roll(density, tuple(STEP), axis=(1, 2, 3))
    q, dq = np.array([0.0, 0.0, Q]), np.array([0.0, 0.0, QP - Q])
    qt = TWO_PI * float(q @ t)
    print(f"t = {t} crystal, 2 pi q.t = {np.degrees(qt):.3f} deg, "
          f"2 pi dq.t = {np.degrees(TWO_PI * float(dq @ t)):.3f} deg")

    parts = [p for p in sys.argv[1:] if p in ("A", "A2", "B")] or ["A", "A2", "B"]
    if "A2" in parts:
        print("\n===== A2. atom B stored one lattice vector away, same q, one iteration =====",
              flush=True)
        a3 = np.array([0.0, 0.0, 1.0])
        qr = TWO_PI * float(q @ a3)
        print(f"2 pi q.a3 = {np.degrees(qr):.3f} deg")
        for name, angle in (("M_+ of B exp(-2 pi i q.a3)", -qr), ("M_+ of B copied", 0.0),
                            ("M_+ of B exp(+2 pi i q.a3)", +qr)):
            r, s = one_iteration(text_at(Q, a3 @ at, atoms=(1,)), density,
                                 turned(becsum, [0.0, angle]))
            print(f"   {name:28s} E - E_scf = {r.total_energy - a.total_energy:+.3e} "
                  f"dr2 = {r.accuracy:.2e} {s:.0f}s", flush=True)
    if "A" not in parts and "B" not in parts:
        raise SystemExit

    print("\n===== A. the moved state at the same q, one iteration =====", flush=True)
    r, s = one_iteration(text_at(Q), density, becsum)
    print(f"   home cell, the converged state itself:   E - E_scf = {r.total_energy - a.total_energy:+.3e} "
          f"dr2 = {r.accuracy:.2e} {s:.0f}s", flush=True)
    for name, angle in (("M_+ exp(-2 pi i q.t)", -qt), ("M_+ copied", 0.0),
                        ("M_+ exp(+2 pi i q.t)", +qt)):
        r, s = one_iteration(text_at(Q, t @ at), rolled, turned(becsum, [angle, angle]))
        print(f"   moved cell, {name:22s} E - E_scf = {r.total_energy - a.total_energy:+.3e} "
              f"dr2 = {r.accuracy:.2e} {s:.0f}s", flush=True)

    if "B" not in parts:
        raise SystemExit

    print("\n===== B. the frozen energy at q', home cell against moved cell =====", flush=True)
    m = transverse(density)
    home_tau, moved_tau = tau, tau + t
    site = lambda positions: -TWO_PI * (positions @ dq)          # noqa: E731
    moved_becsum = turned(becsum, [-qt, -qt])                    # the moved state at q
    arms = {
        "transported": (
            (with_transverse(density, m * atomic_factor(shape, at, home_tau, dq, SIGMA)),
             turned(becsum, site(home_tau))),
            (with_transverse(rolled, transverse(rolled) * atomic_factor(shape, at, moved_tau, dq, SIGMA)),
             turned(moved_becsum, site(moved_tau)))),
        "copied": ((density, becsum), (rolled, moved_becsum)),
        "density only": (
            (with_transverse(density, m * atomic_factor(shape, at, home_tau, dq, SIGMA)), becsum),
            (with_transverse(rolled, transverse(rolled) * atomic_factor(shape, at, moved_tau, dq, SIGMA)),
             moved_becsum)),
        "M_+ other sign": (
            (with_transverse(density, m * atomic_factor(shape, at, home_tau, dq, SIGMA)),
             turned(becsum, -site(home_tau))),
            (with_transverse(rolled, transverse(rolled) * atomic_factor(shape, at, moved_tau, dq, SIGMA)),
             turned(moved_becsum, -site(moved_tau)))),
    }
    for name, (home, moved) in arms.items():
        rh, sh = one_iteration(text_at(QP), *home)
        rm, sm = one_iteration(text_at(QP, t @ at), *moved)
        print(f"   {name:15s} E_home = {rh.total_energy:.10f} (dr2 {rh.accuracy:.2e}) "
              f"E_moved - E_home = {rm.total_energy - rh.total_energy:+.3e} "
              f"(dr2 {rm.accuracy:.2e}) {sh + sm:.0f}s", flush=True)
    _, b, seconds = common.scf(text_at(QP), conv_thr=1e-10, mixing_beta=0.3, max_iterations=300,
                               starting_from=a)
    print(f"converged at q' from the state at q: E = {b.total_energy:.10f} it={b.iterations} {seconds:.0f}s")
