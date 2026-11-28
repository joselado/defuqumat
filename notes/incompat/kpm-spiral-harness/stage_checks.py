"""KPM spiral, P206: the numbers of the fast tests, through the real route (no guard bypassed).

Usage: stage_checks.py <worktree> <dos|pdos|ldos|cond>

Each mode prints the agreement of a test's identity and the miss of each of its
arms, with the factor between them, using the helpers of
``tests/unit/test_kpm_spiral.py`` (the same cells, the same hand-built live
blocks, the same references). No SCF: the starting density.
"""
import sys
import time
from pathlib import Path

import numpy as np

root = Path(sys.argv[1]).resolve()
mode = sys.argv[2]
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / "tests" / "unit"))
import defuqumat  # noqa: E402

print("defuqumat from", defuqumat.__file__, flush=True)
import test_kpm_spiral as T  # noqa: E402

T0 = time.time()


def stamp():
    return f"[t={time.time() - T0:.0f}s]"


def row(label, agree, scale, arms):
    text = f"{label}: {agree:.2e} of {scale:.4g}"
    for name, miss in arms:
        text += f"; arm {name} {miss:.3e} (factor {miss / max(agree, 1e-300):.1e})"
    print(stamp(), text, flush=True)


def interval(spectra):
    low = min(e[0] for e, _ in spectra)
    high = max(e[-1] for e, _ in spectra)
    return 0.5 * (low + high), 0.51 * (high - low)


if mode == "dos":
    from defuqumat.kpm.dos import kpm_moments

    for name in ("c2", "si2"):
        calc, density, h, _ = T._cell(name)
        weights = np.asarray(calc.system.kpoints.weights)
        for n in (16, 40):
            result = T._exact_dos(calc, density, n_moments=n)
            got = result.samples[0, 0]
            c, hw = result.centre, result.half_width
            ref = T._trace_reference(T._dense(calc, h), weights, c, hw, n)
            one = T._trace_reference(T._dense(calc, h, up_on_both=True), weights, c, hw, n)
            arms = [("up mask on both halves", np.max(np.abs(got - one)))]
            if name == "c2":
                m, _, hm, _ = T._cell("c2-minus")
                ex = T._trace_reference(T._dense(m, hm), weights, c, hw, n)
                arms.append(("spheres exchanged (-q)", np.max(np.abs(got - ex))))
            row(f"V1 {name} N={n} exact DOS moments vs dense", np.max(np.abs(got - ref)),
                ref[0], arms)
    calc, density, h, _ = T._cell("c2")
    weights = np.asarray(calc.system.kpoints.weights)
    c, hw = interval(T._dense(calc, h))
    whole = kpm_moments((h,), weights, c, hw, 16, trace="exact", k_batch=None)
    chunk = kpm_moments((h,), weights, c, hw, 16, trace="exact", k_batch=1)
    row("F2 c2 k_batch=1 vs whole axis", np.max(np.abs(whole - chunk)), whole[0, 0, 0], [])
    own = T._exact_dos(calc, density)
    passed = T._exact_dos(calc, density, kpoints=calc.system.kpoints)
    row("F17 c2 kpoints= route vs own", np.max(np.abs(own.samples - passed.samples)),
        own.samples[0, 0, 0], [])
    from defuqumat.kpm.dos import run_kpm_dos

    zero, dz, _, _ = T._cell("h2-q0")
    plain, _, _, _ = T._cell("h2-plain")
    for variate in (False, True):
        a, b = (run_kpm_dos(x.system, x.pseudos, dz, calculation=x, n_moments=16, n_random=2,
                            seed=3, fermi_energy=-0.3, control_variate=variate)
                for x in (zero, plain))
        row(f"V3 h2 q=0 vs plain, variate {variate}", np.max(np.abs(a.samples - b.samples)),
            a.samples[0, 0, 0], [])
    calc, density, h, ns = T._cell("h2-u")
    weights = np.asarray(calc.system.kpoints.weights)
    spectra = T._dense(calc, h)
    c, hw = interval(spectra)
    got = kpm_moments((h,), weights, c, hw, 16, trace="exact", k_batch=None)[0, 0]
    ref = T._trace_reference(spectra, weights, c, hw, 16)
    bare = T._trace_reference(T._dense(calc, h, minus=h.hubbard.matrix), weights, c, hw, 16)
    row("V16 h2+U exact DOS moments vs dense with hubbard.matrix", np.max(np.abs(got - ref)),
        ref[0], [("Hubbard term dropped on the reference", np.max(np.abs(got - bare)))])

if mode == "pdos":
    from defuqumat.projwfc.projections import calculation_channels, spin_columns

    for name in ("c2", "si2"):
        calc, density, h, _ = T._cell(name)
        nat = calc.system.structure.nat
        axes = T.C2_AXES[:nat]
        result = T._kpm_pdos(calc, density, spin_axis="local", axes=axes)
        psi, cheb = T._dense_states(calc, h, result.centre, result.half_width,
                                    result.n_moments)
        ref = T._axis_reference(calc, psi, cheb, result.spin_axes)
        arms = [(f"P203 rule {rule}", np.max(np.abs(result.moments - T._axis_reference(
            calc, psi, cheb, result.spin_axes, rule)))) for rule in ("minus", "no-turn")]
        arms.append(("laboratory axes used as turned", np.max(np.abs(
            result.moments - T._axis_reference(calc, psi, cheb, result.spin_axes,
                                               turn=False)))))
        row(f"V6 {name} N=16 v+- moments vs P203 on the dense states",
            np.max(np.abs(result.moments - ref)), np.max(np.abs(ref[..., 0])), arms)
        z = T._kpm_pdos(calc, density, spin_axis="z")
        vec = T._kpm_pdos(calc, density, spin_axis=np.array([0.0, 0.0, 1.0]))
        up, down = spin_columns(calculation_channels(calc))
        row(f"F9 {name} +z through v+- vs the z columns",
            max(np.max(np.abs(vec.moments[0] - z.moments[0, up])),
                np.max(np.abs(vec.moments[1] - z.moments[0, down]))), 1.0, [])
        print(stamp(), f"{name}: max |mu_+ - mu_-| along the axes (the a <-> -a arm of V7):"
              f" {np.max(np.abs(result.moments[0] - result.moments[1])):.3e}", flush=True)
        expected = T._paired_expected(calc, h, result)
        row(f"V7 {name} v+- moments vs (n +- a.s)/2 by the paired doubling",
            np.max(np.abs(result.moments - expected)), 1.0,
            [("a and -a exchanged", np.max(np.abs(result.moments - expected[::-1])))])
    zero, dz, _, _ = T._cell("h2-q0")
    plain, _, _, _ = T._cell("h2-plain")
    a, b = (T._kpm_pdos(x, dz, spin_axis="z").moments for x in (zero, plain))
    row("V3 h2 q=0 vs plain, PDOS moments along z", np.max(np.abs(a - b)), 1.0, [])

if mode == "ldos":
    for name in ("c2", "si2"):
        calc, density, h, _ = T._cell(name)
        got, ref, arm = T._ldos_check(calc, density, h)
        row(f"V11 {name} N=16 LDOS moments at {T.POINT.tolist()} vs kplusg on the dense states",
            np.max(np.abs(got - ref)), ref[0],
            [("down plane waves from the up row", np.max(np.abs(got - arm)))])

if mode == "cond":
    calc, density, h, _ = T._cell("c2")
    for n in (8, 16):
        got, ref, arms = T._velocity_check(calc, h, n)
        row(f"F14 c2 N={n} exact zz moments vs v_z = 2 (k +- q/2 + G)_z by hand",
            np.max(np.abs(got - ref)), np.max(np.abs(ref)), sorted(arms.items()))
    from defuqumat.kpm.conductivity import run_kpm_conductivity

    t = time.time()
    result = run_kpm_conductivity(calc.system, calc.pseudos, density, calculation=calc,
                                  n_moments=16, n_random=2, fermi_energy=-0.3,
                                  control_variate=True)
    print(stamp(), f"run_kpm_conductivity on c2 with the variate ran ({time.time() - t:.1f} s):"
          f" sigma finite {bool(np.all(np.isfinite(result.sigma)))}", flush=True)

if mode == "default":
    from defuqumat.workflows.pdos import local_axes

    calc, density, h, _ = T._cell("c2")
    fake = T._states_result(calc, h)
    result = T._kpm_pdos(calc, density, result=fake)
    axes, kept = local_axes(calc, fake)
    psi, cheb = T._dense_states(calc, h, result.centre, result.half_width, result.n_moments)
    ref = T._axis_reference(calc, psi, cheb, axes)
    z = T._axis_reference(calc, psi, cheb, np.tile([0.0, 0.0, 1.0], (2, 1)))
    print(stamp(), f"default path: axes {np.round(axes, 4).tolist()}, kept {kept}, equal to"
          f" local_axes: {np.array_equal(result.spin_axes, axes)}", flush=True)
    row("D3 c2 default spin_axis with result= vs P203 at local_axes", np.max(np.abs(
        result.moments - ref)), 1.0, [("the axes along z", np.max(np.abs(result.moments - z)))])

if mode == "scf":
    # S7, S8 and S5/S6 (charges) of tests/regression/test_kpm_spiral.py, measured here
    import warnings

    from defuqumat import Calculator

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calc = Calculator.from_file(root / "tests" / "data" / "qe" / "h-chain-spiral.in",
                                    root / "tests" / "data" / "pseudo", announce=False)
        t = time.time()
        scf = calc.get_scf()
        print(stamp(), f"SCF {time.time() - t:.0f} s, E_F {scf.fermi_energy:.6f}", flush=True)
        t = time.time()
        bands = calc.get_pdos()
        print(stamp(), f"get_pdos {time.time() - t:.0f} s, spin_axis {bands.spin_axis},"
              f" axes {np.round(bands.spin_axes, 6).tolist()}", flush=True)
        for broadening in (0.02, 0.01):
            t = time.time()
            kpm = calc.get_kpm_pdos(broadening=broadening)
            print(stamp(), f"get_kpm_pdos(broadening={broadening}) {time.time() - t:.0f} s,"
                  f" N {kpm.n_moments}, spin_axis {kpm.spin_axis}, pdos {kpm.pdos.shape}",
                  flush=True)
            print(stamp(), f"  axes against get_pdos: max diff"
                  f" {np.max(np.abs(kpm.spin_axes - bands.spin_axes)):.2e}, bit-identical"
                  f" {np.array_equal(kpm.spin_axes, bands.spin_axes)}", flush=True)
            charges = kpm.charges_at(float(scf.fermi_energy))
            loewdin = np.asarray(bands.charges.charges_by_spin)
            print(stamp(), f"  charges below E_F {np.round(charges, 6).tolist()} against"
                  f" Loewdin {np.round(loewdin, 6).tolist()}"
                  f" (shapes {charges.shape}, {loewdin.shape})", flush=True)

if mode == "super":
    sys.path.insert(0, str(root / "tests" / "regression"))
    import jax.numpy as jnp

    import test_kpm_spiral as S  # the slow file's helpers: one density, one interval
    from defuqumat.kpm.bounds import spectral_interval
    from defuqumat.kpm.conductivity import conductivity_moments, velocity_tangents
    from defuqumat.kpm.dos import kpm_moments
    from defuqumat.kpm.traces import _given_moments
    from defuqumat.projwfc.projections import atomic_orbitals, calculation_channels
    from defuqumat.workflows.nscf import fixed_density_hamiltonians

    for dataset in ("h2", "si2"):
        sp, sc, density, lab = S._pair(dataset)
        (hs,) = fixed_density_hamiltonians(sp, density)
        (hc,) = fixed_density_hamiltonians(sc, lab)
        centre, half, _ = spectral_interval((hs, hc), k_batch=1)
        ws = np.asarray(sp.system.kpoints.weights)
        a = kpm_moments((hs,), ws, centre, half, 32, trace="exact", k_batch=1)[0, 0]
        b = kpm_moments((hc,), np.ones(1), centre, half, 32, trace="exact", k_batch=1)[0, 0]
        row(f"S1 {dataset} 4 sum_k w Tr (spiral) vs Tr (supercell), N = 32",
            np.max(np.abs(4.0 * a - b)), b[0], [])
        os_ = jnp.swapaxes(atomic_orbitals(sp), 1, 2)
        oc = jnp.swapaxes(atomic_orbitals(sc), 1, 2)
        ps = _given_moments((hs,), os_, centre, half, 32, ws, 1)[0]
        pc = _given_moments((hc,), oc, centre, half, 32, np.ones(1), 1)[0]
        chs, chc = calculation_channels(sp), calculation_channels(sc)
        nat = sp.system.structure.nat
        worst = 0.0
        for index, c in enumerate(chc):
            home = next(i for i, d in enumerate(chs) if d.atom == c.atom % nat and d.wfc == c.wfc
                        and d.l == c.l and d.m == c.m and d.s_z == c.s_z)
            worst = max(worst, float(np.max(np.abs(pc[index] - ps[home]))))
        row(f"S9 {dataset} z columns of every supercell atom vs the spiral's, N = 32", worst,
            1.0, [])
        if dataset == "si2":
            directions = [np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])]

            def moments_of(calc, h, weights):
                moving, tangents = velocity_tangents(calc, (h,), directions)
                mu, _, _ = conductivity_moments(
                    h, moving[0], tuple(t[0] for t in tangents), centre, half,
                    jax.random.PRNGKey(0), jnp.asarray(weights), 16, 1, kind="exact",
                    k_batch=1)
                return np.asarray(mu)

            t = time.time()
            ms = 4.0 * moments_of(sp, hs, ws)
            mc = moments_of(sc, hc, np.ones(1))
            row(f"S3 si2 conductivity moments zz/xx/xz, spiral vs supercell ({time.time() - t:.0f} s)",
                np.max(np.abs(ms - mc)), np.max(np.abs(mc[0, 0])), [])
    # the wedge: run_kpm_dos with its defaults on the zigzag chain's spin space group
    sys.path.insert(0, str(root / "tests" / "unit"))
    from defuqumat.kpm.dos import run_kpm_dos
    from test_spiral_symmetry import ZIGZAG

    wedge = T._from_text(ZIGZAG.replace("ecutwfc = 25.0", "ecutwfc = 7.0"))
    t = time.time()
    result = run_kpm_dos(wedge.system, wedge.pseudos, wedge.starting_density(),
                         calculation=wedge, fermi_energy=-0.2, n_moments=64)
    print(stamp(), f"run_kpm_dos defaults on the zigzag wedge ({wedge.system.kpoints.nk} k,"
          f" {time.time() - t:.0f} s): finite {bool(np.all(np.isfinite(result.dos)))},"
          f" mu_0 per sample {np.round(result.samples[0, :, 0], 3).tolist()}", flush=True)

print(stamp(), "DONE", flush=True)
