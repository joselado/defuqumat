"""``becsum`` of a spiral on the two-oxygen ultrasoft chain, ``o2-chain-spiral-us.in``.

Two atoms, both off the origin: ``2 pi q.tau`` is 12.1 degrees for atom A and
50.2 degrees for atom B at q = b3/4, so the two atoms give different angles.

1. The site identity, one SCF: with ``M_+ = becsum[1] + i becsum[2]`` of atom a,
   ``arg tr M_+ - arg <m'_+>_a`` against ``-2 pi q.tau_a``. The arms are the other
   sign and zero.
2. q -> q', the SCF at q' started from the state at q (``starting_from``, the
   copy) so that it stays on the same branch: how far the turning-frame angle
   between A and B relaxes (it is free, so this is not a test of the transport),
   the phase slope inside each atom, and ``becsum`` in the frame of each atom,
   ``M_+ exp(+2 pi i q.tau_a) exp(-i phi'_a)``, which a rigid moment leaves
   alone. The copy of ``becsum`` is off by ``2 pi dq.tau_a`` in that frame, the
   conjugate by twice that. A free SCF at q' from the atomic start lands on
   another branch (B - A = -95 degrees against +53), which the first run of
   this script showed; it is printed as a control.
3. A branch control, NOT a test of the translation. The same cell with both
   atoms moved by a grid vector t, converged from the atomic start. If the SCF
   found the same state, the density would be the rolled one and every ``M_+``
   the old one times ``exp(-2 pi i q.t)``. It does not: this chain has two
   solutions 3.1 mRy apart at q = b3/4 and the moved cell lands on the other
   one (E lower by 3.1e-3 Ry, residual 78 degrees). So a translation check
   must start from the moved state, which is ``check_translation_paw.py``.

The SCF is about 30 s and 1.2 GB here (``probe_cost.py o2us``).
"""
import numpy as np

import common
from common import TWO_PI, minimum_image, transverse
from check_h_chain import atom_average, degrees, slope, wrap

BASE = (common.QE / "o2-chain-spiral-us.in").read_text()
assert "spiral_q(3) = 0.25" in BASE
OPTIONS = dict(conv_thr=1e-10, mixing_beta=0.3, max_iterations=300)


POSITIONS = np.array([[0.0, 0.0, 0.7], [3.0, 1.0, 2.9]])


def run(q3, shift=None, **more):
    text = BASE.replace("spiral_q(3) = 0.25", f"spiral_q(3) = {q3!r}")
    if shift is not None:
        for old, new in zip(POSITIONS, POSITIONS + shift):
            before = " O {:.10f} {:.10f} {:.10f}".format(*old)
            assert before in text
            text = text.replace(before, " O {:.10f} {:.10f} {:.10f}".format(*new))
    system, result, seconds = common.scf(text, **OPTIONS, **more)
    print(f"SCF at q3 = {q3}: converged={result.converged} it={result.iterations} "
          f"|m|={result.absolute_magnetization:.4f} E={result.total_energy:.10f} {seconds:.0f}s",
          flush=True)
    return system, result


def site_pair(result):
    """``M_+`` per atom, ``(nat, nh, nh)`` complex, from the stored real components."""
    (b,) = [np.asarray(x) for x in result.becsum if x is not None]
    return b[1] + 1j * b[2]


def analyse(system, result, q3):
    at = common.lattice(system)
    tau = np.asarray(system.structure.positions_crystal(system.cell), dtype=float)
    q = np.array([0.0, 0.0, q3])
    m = transverse(result.density)
    plus = site_pair(result)
    rows = []
    print(f"   site identity at q3 = {q3} (degrees); tau crystal z = {tau[:, 2]}")
    for a in range(len(tau)):
        lab = wrap(-360.0 * float(q @ tau[a]))
        for sigma in (0.5, 1.0):
            phi = degrees(atom_average(m, at, tau[a], sigma))
            got = wrap(degrees(np.trace(plus[a])) - phi)
            print(f"   atom {a}, sigma {sigma}: phi' = {phi:+.3f}; arg tr M_+ - phi' = {got:+.3f}; "
                  f"-2 pi q.tau = {lab:+.3f} (residual {wrap(got - lab):+.3f}); "
                  f"+2 pi q.tau (residual {wrap(got + lab):+.3f}); zero (residual {got:+.3f})")
        big = np.abs(plus[a]) > 0.05 * np.abs(plus[a]).max()
        spread = np.degrees(np.angle(plus[a][big] * np.exp(-1j * np.angle(np.trace(plus[a])))))
        spread = np.minimum(np.abs(spread), 180.0 - np.abs(spread))
        print(f"       phase of the elements of M_+ above 5% of the largest, modulo 180, "
              f"about the trace: max {spread.max():.2f} deg ({big.sum()} elements)")
        print(f"       slope of arg m'_+ against 2 pi q.d inside 1 bohr: "
              f"{slope(m, np.abs(m) + 0j, at, tau[a], q, radius=1.0):+.4f}")
        phi = degrees(atom_average(m, at, tau[a], 1.0))
        rows.append((phi, plus[a] * np.exp(1j * TWO_PI * float(q @ tau[a]) - 1j * np.radians(phi))))
    return tau, m, rows


if __name__ == "__main__":
    q, qp = 0.25, 0.31
    print("===== 1. the site identity =====")
    system, a = run(q)
    tau, ma, rows_a = analyse(system, a, q)
    at = common.lattice(system)
    dq = np.array([0.0, 0.0, qp - q])

    print("\n===== 2. q -> q', the SCF at q' started from the state at q =====")
    _, b = run(qp, starting_from=a)
    _, mb, rows_b = analyse(system, b, qp)
    print(f"turning-frame angle B - A: {wrap(rows_a[1][0] - rows_a[0][0]):+.3f} deg at q, "
          f"{wrap(rows_b[1][0] - rows_b[0][0]):+.3f} deg at q' (free: it relaxes); "
          f"2 pi dq.(tau_B - tau_A) = {360.0 * float(dq @ (tau[1] - tau[0])):+.3f} deg")
    for atom in range(2):
        print(f"   atom {atom}: slope of arg[m'_+(q') conj(m'_+(q))] against 2 pi dq.d inside 1 bohr: "
              f"{slope(mb, ma, at, tau[atom], dq, radius=1.0):+.4f}")
        ref = rows_b[atom][1]
        norm = np.linalg.norm(ref)
        turn = np.exp(1j * TWO_PI * float(dq @ tau[atom]))
        # in the atom's own frame the transported becsum is the one of q unchanged
        for name, value in (("transported", rows_a[atom][1]),
                            ("copied", rows_a[atom][1] * turn),
                            ("conjugate", rows_a[atom][1] * turn * turn)):
            print(f"   atom {atom}: M_+ {name:11s} against the converged one at q', in the atom's frame: "
                  f"{np.linalg.norm(value - ref) / norm:.3e} of |M_+|")
        print(f"       2 pi dq.tau = {360.0 * float(dq @ tau[atom]):.3f} deg")
    print("control, a free SCF at q' from the atomic start:")
    _, free = run(qp)
    _, _, rows_f = analyse(system, free, qp)
    print(f"turning-frame angle B - A of the free run: {wrap(rows_f[1][0] - rows_f[0][0]):+.3f} deg")

    print("\n===== 3. branch control: the moved cell from the atomic start =====")
    shape = ma.shape
    step = np.array([3, 0, 2])
    t_crystal = step / np.array(shape)
    shifted_system, c = run(q, shift=t_crystal @ at)
    mc = transverse(c.density)
    rolled = np.roll(np.asarray(a.density), tuple(step), axis=(1, 2, 3))
    overlap = np.sum(np.conj(transverse(rolled)) * mc)
    alpha = np.angle(overlap)
    volume = abs(np.linalg.det(at))
    plain = common.distance(np.asarray(c.density)[[0, 3]], rolled[[0, 3]], volume)
    pair = common.distance(mc, np.exp(1j * alpha) * transverse(rolled), volume)
    print(f"E moved - E = {c.total_energy - a.total_energy:+.2e} Ry; "
          f"charge and m_z against the rolled ones: {plain:.2e}; "
          f"m'_+ against exp(i alpha) rolled: {pair:.2e}, alpha = {np.degrees(alpha):+.4f} deg")
    qt = 360.0 * q * t_crystal[2]
    pa, pc = site_pair(a), site_pair(c)
    for atom in range(2):
        ratio = np.sum(np.conj(pa[atom]) * pc[atom]) * np.exp(-1j * alpha)
        got = degrees(ratio)
        print(f"   atom {atom}: arg[M_+(moved) / M_+] - alpha = {got:+.4f} deg; "
              f"-2 pi q.t = {-qt:+.4f} (residual {wrap(got + qt):+.4f}); "
              f"zero (residual {got:+.4f}); +2 pi q.t (residual {wrap(got - qt):+.4f}); "
              f"|M_+(moved)| / |M_+| - 1 = {np.linalg.norm(pc[atom]) / np.linalg.norm(pa[atom]) - 1:+.1e}")
