"""6b, the frozen landscape: the three checks of the plan.

``python frozen.py box | translate <cell> | curvature <cell>``

* ``box``: one H atom in a cube of 12 bohr (``stage6.h_box``), where the converged
  E(q) is flat. The frozen E(q') from the state of q = 0.25 must be flat to a
  bound; the copy arm (density copied, the frozen-U state) is the control, whose
  curvature is the spurious one.
* ``translate <cell>`` (``o2_paw``, ``o2_paw_u``): the frozen energy at q' from
  the state of q, in the home cell and in the cell with all atoms moved by a grid
  vector t (the moved state handed in as the result: density rolled, ``M_+`` and
  ``ns[1]`` times exp(-2 pi i q.t)). Through ``frozen_spiral_landscape``; the copy
  arm by hand.
* ``curvature <cell>`` (``h_u``, ``h_plain``, ``o2_paw``): at the centre q0 and
  dq = 0.02, 0.04, the ratio R of the frozen second difference to the converged
  one (RECORD.md has the acceptance, fixed before these runs), the same for the
  copy arm, and [E_frozen - E_conv](q0 +- dq) / dq^2. The converged points are
  warm-started from q0 so that they follow its branch.
"""
import dataclasses
import sys
import warnings

import numpy as np

import stage6
from defuqumat.scf.spiral_transport import SpiralTransport, transport_becsum, transport_ns
from defuqumat.workflows.spiral import frozen_spiral_landscape

MODE = sys.argv[1]
CELL = sys.argv[2] if len(sys.argv) > 2 else "h_box"
# Optional: ``ecutwfc`` of a hydrogen cell, and the list of dq of the curvature.
if len(sys.argv) > 3:
    stage6.H_ECUT[0] = float(sys.argv[3])
    print(f"ecutwfc = {stage6.H_ECUT[0]} Ry", flush=True)
STEPS = tuple(float(x) for x in sys.argv[4].split(",")) if len(sys.argv) > 4 else (0.02, 0.04)
TEXT = getattr(stage6, CELL)
CONV = {"h_box": 1e-12, "h_u": 1e-12, "h_plain": 1e-12}.get(CELL, 1e-11)
OPTIONS = dict(conv_thr=CONV, mixing_beta=0.3, max_iterations=400)
# The oxygen chain with a U at mixing_beta = 0.3 did not converge in 400 iterations from either
# start (10 mRy above the converged state); the default mixing converged it in 122 (Stage 0).
if CELL == "o2_paw_u":
    OPTIONS.pop("mixing_beta")


def frozen(text, result, qs):
    system, pseudos = stage6.build(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return frozen_spiral_landscape(system, pseudos, result,
                                       [(0.0, 0.0, q) for q in qs])


def copy_arm(text_of, result, qs):
    return np.array([stage6.one_iteration(text_of(q), **stage6.copied(result)).total_energy
                     for q in qs])


def converged_from(text_of, result, q):
    _, _, r, _ = stage6.scf(text_of(q), starting_from=result, **OPTIONS)
    assert r.converged
    return r


def box():
    q0 = 0.25
    _, _, a, s = stage6.scf(TEXT(q0), **OPTIONS)
    print(f"SCF at q = {q0}: it={a.iterations} |m|={np.linalg.norm(a.magnetization_vector):.4f} "
          f"E={a.total_energy:.12f} {s:.0f}s", flush=True)
    qs = [0.15, 0.21, 0.29, 0.35, 0.5]
    f = frozen(TEXT(q0), a, qs)
    c = copy_arm(TEXT, a, qs)
    print(" q'     E_conv - E(q)   E_frozen - E(q)  E_copy - E(q)   (Ry)   dr2 frozen")
    for q, ef, ec, acc in zip(qs, f.energies, c, f.accuracies):
        r = converged_from(TEXT, a, q)
        print(f" {q:.2f}  {r.total_energy - a.total_energy:+.3e}      {ef - a.total_energy:+.3e}"
              f"       {ec - a.total_energy:+.3e}     {acc:.1e}", flush=True)


def moved_text(text, shift_bohr):
    out = text
    lines = out.split("\n")
    start = next(i for i, l in enumerate(lines) if l.startswith("ATOMIC_POSITIONS"))
    assert "bohr" in lines[start]
    for i in range(start + 1, len(lines)):
        parts = lines[i].split()
        if len(parts) != 4:
            break
        xyz = np.array([float(x) for x in parts[1:]]) + shift_bohr
        lines[i] = " {} {:.10f} {:.10f} {:.10f}".format(parts[0], *xyz)
    return "\n".join(lines)


def translate():
    q, qp = 0.25, 0.31
    system, _, a, s = stage6.scf(TEXT(q), **OPTIONS)
    print(f"{CELL}: SCF at q = {q}: it={a.iterations} E={a.total_energy:.10f} {s:.0f}s", flush=True)
    density = np.asarray(a.density)
    shape = density.shape[1:]
    step = np.array([3, 0, 10])
    t = step / np.array(shape)
    at = np.asarray(system.cell.at, dtype=float)
    print(f"t = {t} crystal, 2 pi q.t = {np.degrees(stage6.TWO_PI * q * t[2]):.2f} deg, "
          f"2 pi dq.t = {np.degrees(stage6.TWO_PI * (qp - q) * t[2]):.2f} deg")
    moved_system, _ = stage6.build(moved_text(TEXT(q), t @ at))
    # The moved state at q: every site object takes the phase at tau + t.
    by_t = SpiralTransport(dq=(0.0, 0.0, q), positions=np.array([t]), lattice=at)
    from defuqumat.scf.driver import Calculation
    calc = Calculation(moved_system, stage6.build(TEXT(q))[1])
    species_atoms = calc.augmentation.species_atoms if calc.is_ultrasoft else ()
    nat = len(system.structure.types)
    by_t_all = dataclasses.replace(by_t, positions=np.tile(t, (nat, 1)))
    moved = dataclasses.replace(
        a, system=moved_system,
        density=np.roll(density, tuple(step), axis=(1, 2, 3)),
        becsum=transport_becsum(a.becsum, species_atoms, by_t_all),
        ns=None if a.ns is None else transport_ns(a.ns, calc.hubbard.atoms, by_t_all))
    home_f = frozen(TEXT(q), a, [qp]).energies[0]
    moved_f = frozen(moved_text(TEXT(q), t @ at), moved, [qp]).energies[0]
    home_c = copy_arm(TEXT, a, [qp])[0]
    moved_c = copy_arm(lambda x: moved_text(TEXT(x), t @ at), moved, [qp])[0]
    print(f"   transported  E_home = {home_f:.10f}  E_moved - E_home = {moved_f - home_f:+.3e}")
    print(f"   copied       E_home = {home_c:.10f}  E_moved - E_home = {moved_c - home_c:+.3e}")


def gradient(text, result):
    """``dE/dq_3`` (Ry, lattice units) at a converged state: a frozen sphere, no basis steps."""
    from defuqumat.forces.spiral import compute_spiral_gradient
    from defuqumat.scf.driver import Calculation

    system, pseudos = stage6.build(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(np.asarray(compute_spiral_gradient(Calculation(system, pseudos),
                                                        result).gradient)[2])


def curvature():
    """The ratio, two ways.

    The second differences of the energies carry the steps of the plane-wave
    basis, which is built again at each q, and on the oxygen chain at 25 Ry these
    steps are larger than the curvature (measured: E(q0 + 0.02) - E(q0) = 1.69
    mRy and E(q0 + 0.04) - E(q0) = 0.77 mRy). The frozen energy at q' is taken in
    the basis of q', so the steps cancel in D(q') = [E_frozen - E_conv](q') / dq^2,
    and with E = E0 + g dq + K dq^2 / 2 on both sides, K_frozen = K_conv + D(+) +
    D(-). K_conv is taken from the gradients dE/dq at the converged states of q0 +- dq,
    which are evaluated at a frozen sphere and have no steps. So
    R = 1 + [D(+) + D(-)] / K_conv is the ratio free of the basis steps.
    """
    q0 = {"h_u": 0.31, "h_plain": 0.43, "o2_paw": 0.31}[CELL]
    _, _, a, s = stage6.scf(TEXT(q0), **OPTIONS)
    print(f"{CELL}: SCF at q0 = {q0}: it={a.iterations} "
          f"|m|={np.linalg.norm(a.magnetization_vector):.4f} E={a.total_energy:.12f} {s:.0f}s",
          flush=True)
    for dq in STEPS:
        qs = [q0 - dq, q0 + dq]
        states = [converged_from(TEXT, a, q) for q in qs]
        conv = [r.total_energy for r in states]
        g = [gradient(TEXT(q), r) for q, r in zip(qs, states)]
        k_grad = (g[1] - g[0]) / (2.0 * dq)
        f = frozen(TEXT(q0), a, qs)
        c = copy_arm(TEXT, a, qs)
        second = lambda e: (e[0] + e[1] - 2.0 * a.total_energy) / dq**2   # noqa: E731
        first = lambda e: (e[1] - e[0]) / (2.0 * dq)                      # noqa: E731
        kc, kf, kk = second(conv), second(f.energies), second(c)
        print(f" dq = {dq}: converged E(q0 -+ dq) - E(q0) = {conv[0] - a.total_energy:+.4e} "
              f"{conv[1] - a.total_energy:+.4e}", flush=True)
        print(f"   frozen    {f.energies[0] - a.total_energy:+.4e} {f.energies[1] - a.total_energy:+.4e}"
              f"   dr2 {f.accuracies[0]:.1e} {f.accuracies[1]:.1e}")
        print(f"   copy      {c[0] - a.total_energy:+.4e} {c[1] - a.total_energy:+.4e}")
        print(f"   second difference / dq^2 (Ry): converged {kc:+.5f}  frozen {kf:+.5f}  copy {kk:+.5f}")
        print(f"   R frozen = {kf / kc:.3f}   R copy = {kk / kc:.3f}")
        print(f"   first difference (Ry): converged {first(conv):+.5f} frozen {first(f.energies):+.5f} "
              f"copy {first(c):+.5f}")
        d = [(f.energies[i] - conv[i]) / dq**2 for i in (0, 1)]
        dc = [(c[i] - conv[i]) / dq**2 for i in (0, 1)]
        print(f"   gradients dE/dq3 at q0 -+ dq: {g[0]:+.6f} {g[1]:+.6f}  K_conv from them = {k_grad:+.5f}")
        print(f"   R without the basis steps: frozen {1.0 + sum(d) / k_grad:.3f}  copy {1.0 + sum(dc) / k_grad:.3f}")
        print(f"   [E_frozen - E_conv] / dq^2 at q0 -+ dq: "
              f"{(f.energies[0] - conv[0]) / dq**2:+.5f} {(f.energies[1] - conv[1]) / dq**2:+.5f}; "
              f"copy {(c[0] - conv[0]) / dq**2:+.5f} {(c[1] - conv[1]) / dq**2:+.5f}", flush=True)


if __name__ == "__main__":
    {"box": box, "translate": translate, "curvature": curvature}[MODE]()
