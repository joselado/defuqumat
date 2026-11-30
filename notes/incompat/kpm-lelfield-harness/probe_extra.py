"""P207 probe 8: the rows the advisor's read of the first draft asked for. No SCF.

Usage: probe_extra.py <worktree> <mode>

  c2field  the conical chain c2 of tests/unit/test_kpm_spiral.py with lelfield along q
           (``efield_cart(3) = 0.01`` on its 1 x 1 x 4 grid, so the strings run along the
           spiral's q and dk = b3/4 = q), fixed occupations: the hand-built term (own rows,
           and the up rows for both components) against berry.matrix; the PDOS along z and
           along given axes (``spin_axis="local", axes=``) through run_kpm_pdos patched and with
           the spiral branch of the guard bypassed, against the dense states of H + H_E with the
           same start vectors; the arm H_E dropped.
  ratios   the field-doubling ratio of the PDOS and LDOS arms (reference side, dense only) on
           h2c, h2c-nc and hsp, so "first order" is a measured statement.
  v9       the stochastic DOS with the variate on h2c, H_E attached, 8 seeds at R = 4, N = 40,
           each seed against the exact moments at its own interval: the pooled mean deviation
           of each moment in standard errors.
"""
import dataclasses
import sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__file__))
import common  # noqa: E402

root = common.setup(sys.argv[1])
mode = sys.argv[2]

import jax.numpy as jnp  # noqa: E402

import defuqumat.kpm.dos as kdos  # noqa: E402
import defuqumat.workflows.nscf as nscf  # noqa: E402
from defuqumat.kpm.traces import axis_start_vectors, point_vectors, run_kpm_pdos  # noqa: E402
from defuqumat.projwfc.projections import atomic_orbitals, calculation_channels  # noqa: E402


def cell(name):
    if name == "h2c":
        text = common.text_of(root, "h2-dimer-chain-lelfield.in")
    elif name == "h2c-nc":
        text = common.text_of(root, "h2-dimer-chain-lelfield.in", (
            ("nosym = .true.", "nosym = .true.\n    noncolin = .true., "
             "starting_magnetization(1) = 0.5, angle1(1) = 90.0"),))
    elif name == "hsp":
        text = common.text_of(root, "h-chain-spiral-lelfield.in",
                              (("ecutwfc = 25.0", "ecutwfc = 8.0"),))
    elif name == "c2field":
        text = common.text_of(root, "h2-chain-spiral-cone.in", (
            ("calculation = 'scf'", "calculation = 'scf'\n    lelfield = .true."),
            ("mixing_beta = 0.3", "mixing_beta = 0.3\n    efield_cart(3) = 0.01"),
            ("occupations = 'smearing', smearing = 'gaussian', degauss = 0.10",
             "occupations = 'fixed'"),
            ("    nbnd = 8\n", "")))
    calc, system, pseudos = common.calculation_of(root, text)
    (h,) = nscf.fixed_density_hamiltonians(calc, calc.starting_density())
    return calc, system, pseudos, h


def bypass_spiral_guard():
    original_guard = kdos.require_a_kpm_regime

    def bypass(calculation, hamiltonians, trace):
        class Shadow:
            spiral = False
        original_guard(Shadow(), hamiltonians, trace)

    kdos.require_a_kpm_regime = bypass


def given_reference(blocks, starts, weights, centre, half, n):
    """``(r, N)``: sum_k w_k sum_n |<v_r|psi_n>|^2 T_n(e_n)."""
    out = np.zeros((starts.shape[1], n))
    for ik, (m, _, live) in enumerate(blocks):
        w, v = np.linalg.eigh(m)
        amp = np.abs(np.asarray(starts[ik])[:, live].conj() @ v) ** 2
        out += weights[ik] * amp @ common.chebyshev(w, centre, half, n)
    return out


if mode == "c2field":
    calc, system, pseudos, h = cell("c2field")
    field = calc.berry_field
    nk = system.kpoints.nk
    weights = np.asarray(system.kpoints.weights)
    print(common.stamp(), "c2field nk", nk, "gdir", field.gdir, "nppstr", field.nppstr, "efield",
          field.efield, "nocc", field.occupied(), "spiral_q", list(system.spiral_q),
          "strings", field.strings.tolist(), flush=True)
    blocks0 = common.dense_blocks(h, nk)
    u0, _ = common.dense_states(blocks0, 4, h.ndim)
    term = field.term(jnp.asarray(u0), 0, calc)
    occ = np.asarray(u0[0, :, :field.occupied()])
    for label, flag in (("own rows", False), ("up rows for both (the I85 control)", True)):
        hand = common.hand_term(calc, occ, up_rows_only=flag)
        worst = max(np.abs(np.asarray(term.matrix(ik)) - hand[ik]).max() for ik in range(nk))
        scale = max(np.abs(np.asarray(term.matrix(ik))).max() for ik in range(nk))
        print(common.stamp(), f"berry.matrix vs hand H_E, {label}: {worst:.3e} of {scale:.4g}",
              flush=True)
    hb = common.attach(h, term)
    blocks_b = common.dense_blocks(hb, nk)
    original = nscf.fixed_density_hamiltonians
    nscf.fixed_density_hamiltonians = lambda c, d, **kw: tuple(
        common.attach(x, term) for x in original(c, d, **kw))
    bypass_spiral_guard()
    N = 40
    axes = np.array([[1.0, 0.0, 0.0], [0.3, 0.8, -0.52]])
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    from defuqumat.workflows.pdos import laboratory_to_turned

    orbitals = jnp.swapaxes(atomic_orbitals(calc), 1, 2)
    channels = calculation_channels(calc)
    for label, kwargs in (("z", dict(spin_axis="z")),
                          ("axes", dict(spin_axis="local", axes=axes))):
        pdos = run_kpm_pdos(system, pseudos, calc.starting_density(), calculation=calc,
                            n_moments=N, **kwargs)
        if label == "z":
            starts = orbitals
            route = pdos.moments[0]
        else:
            starts, _ = axis_start_vectors(calc, orbitals, channels,
                                           laboratory_to_turned(axes, calc))
            route = pdos.moments.reshape(-1, N)
        ref = given_reference(blocks_b, starts, weights, pdos.centre, pdos.half_width, N)
        ref0 = given_reference(blocks0, starts, weights, pdos.centre, pdos.half_width, N)
        common.report(f"PDOS along {label}, patched, vs dense H + H_E", route, ref,
                      arms=[("H_E dropped", ref0)])

elif mode == "ratios":
    point = np.array([[0.1, 0.2, 0.3]])
    for name in ("h2c", "h2c-nc", "hsp"):
        calc, system, pseudos, h = cell(name)
        field = calc.berry_field
        nk = system.kpoints.nk
        weights = np.asarray(system.kpoints.weights)
        blocks0 = common.dense_blocks(h, nk)
        u0, _ = common.dense_states(blocks0, 4, h.ndim)
        lows = [np.linalg.eigvalsh(m)[[0, -1]] for m, _, _ in blocks0]
        low, high = min(x[0] for x in lows), max(x[1] for x in lows)
        centre, half, N = 0.5 * (low + high), 0.6 * (high - low), 40
        orbitals = np.swapaxes(np.asarray(atomic_orbitals(calc)), 1, 2)
        kset = calc.basis_kpoints if calc.spiral else system.kpoints
        vec = np.asarray(point_vectors(h, np.asarray(kset.crystal(system.cell)), point,
                                       float(system.cell.volume)))
        refs = {}
        for scale in (0.0, 1.0, 2.0):
            if scale == 0.0:
                blocks = blocks0
            else:
                f = dataclasses.replace(field, efield=scale * field.efield)
                blocks = common.dense_blocks(common.attach(h, f.term(jnp.asarray(u0), 0, calc)),
                                             nk)
            refs[scale] = (given_reference(blocks, orbitals, weights, centre, half, N),
                           given_reference(blocks, vec, weights, centre, half, N).sum(axis=0))
        for i, label in ((0, "PDOS"), (1, "LDOS")):
            a1 = np.abs(refs[1.0][i] - refs[0.0][i]).max()
            a2 = np.abs(refs[2.0][i] - refs[0.0][i]).max()
            print(common.stamp(), f"{name} {label} arm at E {a1:.3e}, at 2E {a2:.3e}, ratio "
                  f"{a2 / a1:.3f} (2 for first order, 4 for second)", flush=True)

elif mode == "v9":
    calc, system, pseudos, h = cell("h2c")
    field = calc.berry_field
    nk = system.kpoints.nk
    weights = np.asarray(system.kpoints.weights)
    u0, _ = common.dense_states(common.dense_blocks(h, nk), 4, h.ndim)
    term = field.term(jnp.asarray(u0), 0, calc)
    blocks_b = common.dense_blocks(common.attach(h, term), nk)
    original = nscf.fixed_density_hamiltonians
    nscf.fixed_density_hamiltonians = lambda c, d, **kw: tuple(
        common.attach(x, term) for x in original(c, d, **kw))
    N, R = 40, 4
    deviations = []
    for seed in range(8):
        sto = kdos.run_kpm_dos(system, pseudos, calc.starting_density(), calculation=calc,
                               n_random=R, n_moments=N, seed=seed, control_variate="auto")
        exact = common.dense_dos_moments(blocks_b, weights, sto.centre, sto.half_width, N)
        deviations.append(sto.samples[0] - exact[None, :])
    d = np.concatenate(deviations)  # (8 R, N)
    se = d.std(axis=0, ddof=1) / np.sqrt(d.shape[0])
    z = np.abs(d.mean(axis=0))[1:] / se[1:]
    print(common.stamp(), f"v9: {d.shape[0]} samples; max |mean deviation| / se over n = 1..{N-1}: "
          f"{z.max():.2f} (at n = {int(np.argmax(z)) + 1}); mean of |z| {z.mean():.2f}; "
          f"mu_0 mean deviation {d[:, 0].mean():.3e} +- {se[0]:.3e}", flush=True)
print(common.stamp(), "done", flush=True)
