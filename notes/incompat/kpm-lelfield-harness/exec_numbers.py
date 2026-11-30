"""P207 executor harness: the numbers behind the stand-in tests, at the lifted commit.

Usage: exec_numbers.py <worktree> [row ...]     rows: f1 f2 f3 f4 f5 f14 f9 f10 f12 f11

Imports the cells and the references of ``tests/unit/test_kpm_lelfield.py`` (the hand-built
``H_E``, the dense states) and prints, for each identity, the route's gap and each arm's,
so the record has the numbers the tests' bounds are set against. The rows f9 and f12 are
the computations of the slow tests ``tests/regression/test_kpm_lelfield.py::
test_an_augmented_run_takes_h_e_inside_the_symmetrized_operator`` and
``::test_a_spinor_with_spin_orbit_coupling_carries_h_e``, run here once.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

root = common.setup(sys.argv[1])
rows = set(sys.argv[2:]) or {"f1", "f2", "f3", "f4", "f5", "f14", "f9", "f10", "f12"}
sys.path.insert(0, str(root / "tests" / "unit"))
import types  # noqa: E402

import jax.numpy as jnp  # noqa: E402
import test_kpm_lelfield as t  # noqa: E402


def say(*parts):
    print(common.stamp(), *parts, flush=True)


if "f1" in rows:
    calc, density, (h,), s = t._cell("h2c")
    out = t._exact_dos(calc, density, s)
    c, w = out.centre, out.half_width
    ref = t._dos_moments(calc, h, t._hand_terms(calc, s), c, w)
    dropped = t._dos_moments(calc, h, None, c, w)
    double = t._dos_moments(calc, h, t._hand_terms(calc, s, efield=0.02), c, w)
    sign = t._dos_moments(calc, h, [-x for x in t._hand_terms(calc, s)], c, w)
    phase = t._dos_moments(calc, h, t._hand_terms(calc, s, phase=1j), c, w)
    say(f"F1 h2c exact DOS N=40: {t._gap(out.samples[0, 0], ref):.3e} of {np.abs(ref).max():.4g};"
        f" dropped {t._gap(dropped, ref):.3e}, ratio at 2E {t._gap(dropped, double) / t._gap(dropped, ref):.3f};"
        f" other sign {t._gap(sign, ref):.3e}, a -> i a {t._gap(phase, ref):.3e} (blind)")
if "f2" in rows:
    from defuqumat.kpm.dos import kpm_setup
    for name in ("h2c", "h2c-nc"):
        calc, density, _, s = t._cell(name)
        _, (h,), _ = kpm_setup(calc.system, calc.pseudos, density, calculation=calc, trace="dos",
                               result=s)
        hand = t._hand_terms(calc, s)
        say(f"F2 {name}: berry.matrix vs hand {max(t._gap(h.berry.matrix(k), m) for k, m in enumerate(hand)):.3e}"
            f" of max |H_E| {max(np.abs(m).max() for m in hand):.3e}")
if "f3" in rows:
    from defuqumat.kpm.traces import run_kpm_ldos, run_kpm_pdos
    from defuqumat.projwfc.projections import atomic_orbitals
    calc, density, (h,), s = t._cell("h2c")
    common_args = dict(calculation=calc, result=s, n_moments=t.N, fermi_energy=0.0)
    pdos = run_kpm_pdos(calc.system, calc.pseudos, density, **common_args)
    ldos = run_kpm_ldos(calc.system, calc.pseudos, density, [t.POINT], **common_args)
    orb = np.asarray(atomic_orbitals(calc, "ortho-atomic"))
    terms = t._hand_terms(calc, s)
    arms = {"dropped": None, "other sign": [-x for x in terms],
            "a -> i a": t._hand_terms(calc, s, phase=1j)}
    for label, route, i in (("PDOS", pdos, 0), ("LDOS", ldos, 1)):
        ref = t._projected_moments(calc, h, terms, orb, route.centre, route.half_width)[i]
        line = f"F3 h2c {label}: {t._gap(route.moments[0], ref):.3e} of {np.abs(ref).max():.4g}"
        for name, wrong in arms.items():
            arm = t._projected_moments(calc, h, wrong, orb, route.centre, route.half_width)[i]
            line += f"; {name} {t._gap(arm, ref):.3e}"
        say(line)
if "f4" in rows:
    calc, density, (h,), s = t._cell("h2c-nc")
    n = 16
    out = t._exact_dos(calc, density, s, n=n, spin_resolved=True)
    npwx = int(calc.basis.planewaves.npwx)
    weights = np.asarray(calc.system.kpoints.weights)
    paulis = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]])]

    def spin(terms):
        total = np.zeros((3, n))
        for ik, wk in enumerate(weights):
            e, v = t._dense(calc, h, ik, None if terms is None else terms[ik])
            comps = (v[:npwx], v[npwx:])
            ch = t._cheb(e, out.centre, out.half_width, n)
            for i, p in enumerate(paulis):
                value = sum(p[a, b] * np.sum(comps[a].conj() * comps[b], 0)
                            for a in range(2) for b in range(2)).real
                total[i] += wk * value @ ch
        return total

    ref = spin(t._hand_terms(calc, s))
    say(f"F4 h2c-nc (6 Ry) spin DOS N=16: {t._gap(out.spin_moments, ref):.3e} of {np.abs(ref).max():.4g};"
        f" dropped {t._gap(spin(None), ref):.3e}")
if "f5" in rows:
    calc, density, hs, s = t._cell("h2c-s2")
    out = t._exact_dos(calc, density, s)
    terms = [t._hand_terms(calc, s, k) for k in range(2)]
    for k, h in enumerate(hs):
        ref = t._dos_moments(calc, h, terms[k], out.centre, out.half_width)
        exch = t._dos_moments(calc, h, terms[1 - k], out.centre, out.half_width)
        say(f"F5 h2c-s2 (6 Ry) channel {k}: {t._gap(out.samples[k, 0], ref):.3e} of {np.abs(ref).max():.4g};"
            f" terms exchanged {t._gap(exch, ref):.3e}")
if "f14" in rows:
    from defuqumat.kpm.traces import run_kpm_ldos, run_kpm_pdos
    from defuqumat.projwfc.projections import atomic_orbitals
    calc, density, (h,), s = t._cell("h2c-two")
    common_args = dict(calculation=calc, result=s, n_moments=t.N, fermi_energy=0.0)
    pdos = run_kpm_pdos(calc.system, calc.pseudos, density, **common_args)
    ldos = run_kpm_ldos(calc.system, calc.pseudos, density, [t.POINT], **common_args)
    orb = np.asarray(atomic_orbitals(calc, "ortho-atomic"))
    terms = t._hand_terms(calc, s)
    for label, route, i in (("PDOS", pdos, 0), ("LDOS", ldos, 1)):
        ref = t._projected_moments(calc, h, terms, orb, route.centre, route.half_width)[i]
        dropped = t._projected_moments(calc, h, None, orb, route.centre, route.half_width)[i]
        say(f"F14 h2c-two (6 Ry) {label}: {t._gap(route.moments[0], ref):.3e} of {np.abs(ref).max():.4g};"
            f" dropped {t._gap(dropped, ref):.3e}")
if "f9" in rows or "f10" in rows:
    from defuqumat.kpm.traces import run_kpm_pdos
    for kind in ("us", "paw"):
        calc, density, becsum, h, s, with_term, without = t._si_cube(kind)
        out = run_kpm_pdos(calc.system, calc.pseudos, density, becsum=becsum, calculation=calc,
                           result=s, n_moments=t.SI_N, fermi_energy=0.0)
        ref = t._si_pdos_reference(calc, with_term, out.centre, out.half_width, t.SI_N)
        dropped = t._si_pdos_reference(calc, without, out.centre, out.half_width, t.SI_N)
        say(f"F9 si1-{kind} ({t.SI_ECUT} Ry) PDOS N={t.SI_N}: {t._gap(out.moments[0], ref):.3e} of "
            f"{np.abs(ref).max():.4g}; dropped {t._gap(dropped, ref):.3e}")
if "f10" in rows:
    import defuqumat.kpm.overlap as kov
    from defuqumat.kpm.bounds import spectral_interval
    from defuqumat.kpm.dos import kpm_setup
    from defuqumat.kpm.traces import _given_moments
    from defuqumat.projwfc.projections import atomic_orbitals
    calc, density, becsum, h, s, with_term, without = t._si_cube("us")
    _, (attached,), _ = kpm_setup(calc.system, calc.pseudos, density, becsum=becsum,
                                  calculation=calc, trace="pdos", result=s, symmetrize=True)
    (wrapped,) = kov.symmetrized((attached.hamiltonian,), fold=True)
    original = kov._foldable
    kov._foldable = lambda hamiltonian: True
    (forced,) = kov.symmetrized((attached.hamiltonian,), fold=True)
    kov._foldable = original
    c, w, _ = spectral_interval((wrapped,), k_batch=None)
    w = 1.05 * w
    starts = kov.half_inverse_vectors(wrapped, jnp.swapaxes(atomic_orbitals(calc, "ortho-atomic"), 1, 2))
    weights = np.asarray(calc.system.kpoints.weights)
    route = _given_moments((wrapped,), starts, c, w, t.SI_N, weights, None)[0]
    folded = _given_moments((forced,), starts, c, w, t.SI_N, weights, None)[0]
    ref = t._si_pdos_reference(calc, with_term, c, w, t.SI_N)
    dropped = t._si_pdos_reference(calc, without, c, w, t.SI_N)
    say(f"F10 si1-us: unfolded {t._gap(route, ref):.3e}; fold forced vs reference {t._gap(folded, ref):.3e},"
        f" fold forced vs the term dropped {t._gap(folded, dropped):.3e}")
if "f12" in rows:
    from defuqumat.kpm.dos import kpm_setup
    from defuqumat.kpm.traces import run_kpm_ldos
    calc, density, h, s = t._selenium()
    _, (attached,), _ = kpm_setup(calc.system, calc.pseudos, density, calculation=calc,
                                  trace="dos", result=s)
    terms = t._hand_terms(calc, s)
    say(f"F12 se (6 Ry, spin-orbit, nocc {calc.berry_field.occupied()}, ndim {h.ndim}): berry.matrix vs hand "
        f"{max(t._gap(attached.berry.matrix(k), m) for k, m in enumerate(terms)):.3e} of "
        f"{max(np.abs(m).max() for m in terms):.3e}")
    n = 16
    dos = t._exact_dos(calc, density, s, n=n)
    ref = t._dos_moments(calc, h, terms, dos.centre, dos.half_width, n)
    dropped = t._dos_moments(calc, h, None, dos.centre, dos.half_width, n)
    say(f"F12 exact DOS N=16: {t._gap(dos.samples[0, 0], ref):.3e} of {np.abs(ref).max():.4g}; dropped "
        f"{t._gap(dropped, ref):.3e}")
    ldos = run_kpm_ldos(calc.system, calc.pseudos, density, [t.POINT], calculation=calc, result=s,
                        n_moments=n, fermi_energy=0.0)
    ref = t._projected_moments(calc, h, terms, None, ldos.centre, ldos.half_width, n)[1]
    line = f"F12 LDOS N=16: {t._gap(ldos.moments[0], ref):.3e} of {np.abs(ref).max():.4g}"
    for name, wrong in (("dropped", None), ("other sign", [-x for x in terms]),
                        ("a -> i a", t._hand_terms(calc, s, phase=1j))):
        arm = t._projected_moments(calc, h, wrong, None, ldos.centre, ldos.half_width, n)[1]
        line += f"; {name} {t._gap(arm, ref):.3e}"
    say(line)
if "f11" in rows:
    # the spiral with lelfield at the starting density, both guards bypassed (the lift was
    # not taken, D5): the measurement a future lift starts from
    import defuqumat.kpm.dos as kdos
    from defuqumat.kpm.traces import (axis_start_vectors, point_vectors, run_kpm_ldos,
                                      run_kpm_pdos)
    from defuqumat.projwfc.projections import atomic_orbitals, calculation_channels
    from defuqumat.workflows.pdos import laboratory_to_turned
    calc, density, h, s = t._spiral_with_field()
    guard = kdos.require_a_kpm_regime

    class Shadow:
        spiral = False

    original_states = kdos.require_field_states

    def states_bypass(calculation, result, trace):
        if calculation.spiral:
            return
        original_states(calculation, result, trace)

    kdos.require_field_states = states_bypass
    kdos.require_a_kpm_regime = lambda c, hs, trace: guard(Shadow(), hs, trace)
    terms = t._hand_terms(calc, s)
    control = t._hand_terms(calc, s, up_rows_only=True)
    (attached,) = kdos.with_berry_terms(calc, (h,), s)
    nk = calc.system.kpoints.nk
    say(f"F11 c2 (field along q): berry.matrix vs hand {max(t._gap(attached.berry.matrix(k), terms[k]) for k in range(nk)):.3e}"
        f" of {max(np.abs(m).max() for m in terms):.3e}; both components on the up rows "
        f"{max(t._gap(attached.berry.matrix(k), control[k]) for k in range(nk)):.3e}")
    axes = np.array([[1.0, 0.0, 0.0], [0.3, 0.8, -0.52]])
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    orbitals = jnp.swapaxes(atomic_orbitals(calc), 1, 2)
    channels = calculation_channels(calc)
    common_args = dict(calculation=calc, result=s, n_moments=t.N, fermi_energy=0.0)
    for label, options in (("z", dict(spin_axis="z")), ("axes", dict(spin_axis="local", axes=axes))):
        pdos = run_kpm_pdos(calc.system, calc.pseudos, density, **options, **common_args)
        if label == "z":
            starts, route = orbitals, pdos.moments[0]
        else:
            starts, _ = axis_start_vectors(calc, orbitals, channels, laboratory_to_turned(axes, calc))
            route = pdos.moments.reshape(-1, t.N)
        vectors = np.swapaxes(np.asarray(starts), 1, 2)
        ref = t._projected_moments(calc, h, terms, vectors, pdos.centre, pdos.half_width)[0]
        dropped = t._projected_moments(calc, h, None, vectors, pdos.centre, pdos.half_width)[0]
        say(f"F11 PDOS along {label}: {t._gap(route, ref):.3e} of {np.abs(ref).max():.4g}; dropped {t._gap(dropped, ref):.3e}")
    dos = t._exact_dos(calc, density, s, n=16)
    ref = t._dos_moments(calc, h, terms, dos.centre, dos.half_width, 16)
    say(f"F11 exact DOS N=16: {t._gap(dos.samples[0, 0], ref):.3e} of {np.abs(ref).max():.4g}; dropped "
        f"{t._gap(t._dos_moments(calc, h, None, dos.centre, dos.half_width, 16), ref):.3e}")
    ldos = run_kpm_ldos(calc.system, calc.pseudos, density, [t.POINT], **common_args)
    cell = calc.system.cell
    vectors = np.swapaxes(np.asarray(point_vectors(
        h, np.asarray(calc.basis_kpoints.crystal(cell)), [t.POINT], float(cell.volume))), 1, 2)
    ref = t._projected_moments(calc, h, terms, vectors, ldos.centre, ldos.half_width)[0]
    dropped = t._projected_moments(calc, h, None, vectors, ldos.centre, ldos.half_width)[0]
    ref, dropped = ref[:1] + ref[1:], dropped[:1] + dropped[1:]
    say(f"F11 LDOS: {t._gap(ldos.moments[0], ref):.3e} of {np.abs(ref).max():.4g}; dropped {t._gap(dropped, ref):.3e}")
    kdos.require_field_states = original_states
    kdos.require_a_kpm_regime = guard
say("done")
