"""The KPM traces of a run with ``lelfield`` against identities too heavy for the fast gate (P207).

Written and marked, never run by the session that wrote them (the user's rule of
2026-10-16); the user runs them. The computation of each was run once at the lifted
commit by a harness under ``notes/incompat/kpm-lelfield-harness/`` (named in each
docstring with its log), and each bound is set from that number. The fast counterparts,
the cells and the references are in ``tests/unit/test_kpm_lelfield.py``; this file
reuses its helpers.
"""

from __future__ import annotations

import sys
import types
import warnings
from pathlib import Path

import jax
import numpy as np
import pytest

import defuqumat  # noqa: F401

pytestmark = [pytest.mark.regression, pytest.mark.slow]

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "unit"))
import test_kpm_lelfield as fast  # noqa: E402


@pytest.fixture(autouse=True)
def _clear_compiled():
    yield
    jax.clear_caches()


def _calculator(name, conv_thr, swaps=()):
    """A ``Calculator`` of ``tests/data/qe/<name>`` with ``swaps``, at its SCF."""
    from defuqumat import Calculator

    text = (fast.QE / name).read_text()
    for old, new in swaps:
        assert old in text, old
        text = text.replace(old, new)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calculator = Calculator.from_text(text, pseudo_dir=str(fast.PSEUDO), conv_thr=conv_thr,
                                          announce=False)
        calculator.get_scf()
    return calculator


def _fixed_point_rows(calculator):
    """Per channel: ``(V10, V10 with no term, V12, max |T'|)`` at the calculator's SCF.

    ``T'`` is the term ``kpm_setup`` attaches (rebuilt from the result), ``H`` the dense
    fixed-density matrix without it, ``P`` the projector on the SCF's occupied rows.
    """
    from defuqumat.kpm.dos import kpm_setup
    from defuqumat.kpm.moments import live_mask
    from defuqumat.workflows.nscf import fixed_density_hamiltonians

    result = calculator.get_scf()
    calc = calculator.calculation
    _, attached, _ = kpm_setup(calc.system, calc.pseudos, result.density, calculation=calc,
                               trace="dos", result=result)
    bare = fixed_density_hamiltonians(calc, result.density)
    eigenvalues = np.asarray(result.eigenvalues_by_spin)
    states = np.asarray(result.wavefunctions)
    rows = []
    for s, (h, hb) in enumerate(zip(bare, attached)):
        nocc = calc.berry_field.occupied(s)
        mask = np.asarray(live_mask(h))
        v10 = v10_0 = v12 = scale = 0.0
        for ik in range(calc.system.kpoints.nk):
            live = mask[ik]
            m = np.asarray(h.matrix(ik))[np.ix_(live, live)]
            t = np.asarray(hb.berry.matrix(ik))[np.ix_(live, live)]
            psi = states[s, ik, :nocc][:, live].T
            p = psi @ psi.conj().T
            q = np.eye(p.shape[0]) - p
            # the occupied bands: the top computed band carries the eigensolver's loose
            # empty-band threshold, which no term moves (the Fable read of P207)
            occupied = eigenvalues[s, ik, :nocc]
            v10 = max(v10, np.abs(np.linalg.eigvalsh(m + t)[:nocc] - occupied).max())
            v10_0 = max(v10_0, np.abs(np.linalg.eigvalsh(m)[:nocc] - occupied).max())
            v12 = max(v12, np.abs(t + q @ m @ p + p @ m @ q).max())
            scale = max(scale, np.abs(t).max())
        rows.append((float(v10), float(v10_0), float(v12), float(scale)))
    return rows


def test_the_kpm_charges_are_the_loewdin_charges_at_a_tight_scf(monkeypatch):
    """S1 (V8): h2c at ``conv_thr = 1e-11``, N = 2048: the KPM charges below the gap are ``get_pdos()``'s.

    ``exec_scf_rows-h2c-1e-11.log``: 1.475e-7 at N = 2048 (1.121e-6 at N = 1024, so the
    count is part of the bound), the arm with no ``H_E`` 4.502e-2, and the field-induced
    split 7.5269e-2 against -1.4713e-2 without the term. The bound 2e-6: at a stop just
    under 1e-11 the agreement scales to about 1.5 times the fixture's (the Fable read's
    scaling of F0, arithmetic, not measured at 1e-11).
    """
    import defuqumat.kpm.dos as kdos

    calculator = _calculator(fast.H2C, 1e-11)
    e = np.asarray(calculator.get_scf().eigenvalues)
    mid = 0.5 * (e[:, 0].max() + e[:, 1].min())
    lowdin = np.asarray(calculator.get_pdos().charges.charges)[:, 0]
    charges = np.asarray(calculator.get_kpm_pdos(n_moments=2048).charges_at(mid))[0]
    monkeypatch.setattr(kdos, "with_berry_terms", lambda calc, hs, result: hs)
    bare = np.asarray(calculator.get_kpm_pdos(n_moments=2048).charges_at(mid))[0]
    assert np.abs(charges - lowdin).max() < 2e-6
    assert np.abs(bare - lowdin).max() > 1e-2
    assert np.sign(charges[0] - charges[1]) == np.sign(lowdin[0] - lowdin[1])


@pytest.mark.parametrize("cell, conv_thr, bounds", [
    # (V10 bound on the occupied bands, V10 no-term floor, V12 bound), each measured:
    # exec_scf_rows-h2c-1e-11-occ.log: V10 4.918e-7 (no term 1.821e-3), V12 1.563e-7 of
    # 1.065e-2; the bounds allow about 1.5 times for a stop just under 1e-11
    pytest.param("h2c", 1e-11, (2e-6, 1e-3, 2e-6), id="h2c"),
    # exec_scf_rows-h2c-s2-1e-11-occ.log: V10 1.720e-7 / 1.219e-7 (no term 1.822e-3), V12
    # 3.797e-8 and 3.260e-8 of 1.065e-2 per channel
    pytest.param("h2c-s2", 1e-11, (1e-6, 1e-3, 3e-7), id="nspin2"),
    # exec_scf_rows-h4-12-1e-10-occ.log: the 90-degree spinor chain at 12 Ry, absolute moment
    # 3.71 bohr magnetons: V12 4.630e-7 of 4.550e-4; V10 on the occupied bands 3.1e-6 against
    # 6.9e-6 with no term, too thin an arm to assert (the field is 0.001 across the chain),
    # so V12 is the row that holds the term here
    pytest.param("h4-12", 1e-10, (1e-5, None, 5e-6), id="magnetized-spinor"),
])
def test_the_scf_states_are_eigenstates_of_h_plus_the_rebuilt_term(cell, conv_thr, bounds):
    """S2 (V10, V12): at the SCF, ``H + T' = P H P + Q H Q`` and the SCF's eigenvalues are those of ``H + T'``.

    ``T'`` is what ``kpm_setup`` attaches from the result. The magnetized spinor is
    ``h-chain-90deg-lelfield.in`` at 12 Ry from scratch (at 8 Ry it converged
    nonmagnetic, ``exec_scf_rows-h4-1e-10.log``, absolute moment 1.6e-4).
    """
    swaps = {"h2c": (fast.H2C, ()),
             "h2c-s2": (fast.H2C, fast.CELLS["h2c-s2"][1:]),
             "h4-12": ("h-chain-90deg-lelfield.in",
                       (("ecutwfc = 25.0", "ecutwfc = 12.0"),
                        (", startingwfc = 'file', startingpot = 'file'", "")))}
    name, changes = swaps[cell]
    calculator = _calculator(name, conv_thr, changes)
    if cell == "h4-12":
        result = calculator.get_scf()
        m = np.asarray(result.density)
        dv = float(calculator.calculation.system.cell.volume) / m[0].size
        assert float(np.linalg.norm(m[1:], axis=0).sum() * dv) > 3.0  # 3.71: magnetized
    v10_bound, floor, v12_bound = bounds
    for v10, v10_0, v12, scale in _fixed_point_rows(calculator):
        assert v10 < v10_bound
        assert v12 < v12_bound
        assert scale > 100 * v12  # the no-term arm of V12
        if floor is not None:
            assert v10_0 > floor


def test_the_variate_stays_unbiased_under_the_field():
    """S3 (V9): the stochastic trace with the control variate, 8 seeds at R = 4, N = 40, against the exact trace.

    ``exec_v9.log``: over 32 samples the largest ``|mean - exact| / se`` over
    ``n = 1 .. 39`` is 2.81 (at ``n = 1``), with mean 1.02, and ``mu_0`` deviates by
    -6.1e-2 +- 1.9e-1 (the variate is unbiased on average only, P170). The bound is
    P171's form, 4.5 standard errors. The run took 16 s here, so it stays slow.
    """
    from defuqumat.kpm.dos import run_kpm_dos

    calc, density, _, stand_in = fast._cell("h2c")
    deviations = []
    for seed in range(8):
        common = dict(calculation=calc, result=stand_in, n_moments=40, seed=seed,
                      fermi_energy=0.0)
        noisy = run_kpm_dos(calc.system, calc.pseudos, density, n_random=4,
                            control_variate="auto", **common)
        exact = run_kpm_dos(calc.system, calc.pseudos, density, trace="exact",
                            control_variate=False, **common)
        deviations.append(noisy.samples[0] - exact.samples[0, 0][None])
    d = np.concatenate(deviations)
    z = np.abs(d.mean(axis=0)[1:]) / (d.std(axis=0, ddof=1)[1:] / np.sqrt(d.shape[0]))
    assert z.max() < 4.5


def test_an_augmented_lelfield_run_at_its_scf(monkeypatch):
    """S4: ``si8-paw-lelfield.in`` at 12/96 Ry (``nbnd = 20``, ``conv_thr = 1e-8``), at its SCF, end to end.

    The first augmented check of P207 at an SCF (the Si cube's stand-in states cut its
    ``p`` shell). ``exec_si8-paw-12.log``: the residual ``|(H + T') u - e S u|`` of the
    SCF's occupied states 7.9e-6 (no term 3.8e-3); ``get_kpm_pdos(n_moments=4096)``'s
    charge per atom below mid-gap (gap 0.0287 Ry, broadening 0.0033 Ry) against the Löwdin
    charges of ``get_pdos()`` 3.2e-5, with no ``H_E`` 1.3e-3; at N = 1024 (0.0133 Ry,
    wider than half the gap) the same read 1.9e-3 and 3.2e-3, so the count is part of the
    bound. Bounds: residual 5e-5, charges 1e-4 (three times), the arm above 5e-4.
    """
    import defuqumat.kpm.dos as kdos
    from defuqumat.kpm.moments import live_mask
    from defuqumat.workflows.nscf import fixed_density_hamiltonians

    calculator = _calculator("si8-paw-lelfield.in", 1e-8, (
        ("ecutwfc = 20.0, ecutrho = 160.0", "ecutwfc = 12.0, ecutrho = 96.0, nbnd = 20"),))
    result = calculator.get_scf()
    calc = calculator.calculation
    (h,) = fixed_density_hamiltonians(calc, result.density, becsum=result.becsum)
    (attached,) = kdos.with_berry_terms(calc, (h,), result)
    states = np.asarray(result.wavefunctions)
    e = np.asarray(result.eigenvalues)
    nocc = calc.berry_field.occupied()
    mask = np.asarray(live_mask(h))
    worst = worst0 = 0.0
    for ik in range(calc.system.kpoints.nk):
        live = mask[ik]
        m = np.asarray(h.matrix(ik))[np.ix_(live, live)]
        overlap = np.asarray(h.overlap_matrix(ik))[np.ix_(live, live)]
        t = np.asarray(attached.berry.matrix(ik))[np.ix_(live, live)]
        u = states[0, ik, :nocc][:, live].T
        su = (overlap @ u) * e[ik, :nocc][None]
        worst = max(worst, np.abs((m + t) @ u - su).max())
        worst0 = max(worst0, np.abs(m @ u - su).max())
    assert worst < 5e-5
    assert worst0 > 1e-3
    mid = 0.5 * (e[:, nocc - 1].max() + e[:, nocc].min())
    lowdin = np.asarray(calculator.get_pdos().charges.charges).sum(axis=1)

    def per_atom(kpm):
        q = kpm.charges_at(mid)[0]
        return np.array([sum(x for x, c in zip(q, kpm.channels) if c.atom == a)
                         for a in range(calc.system.structure.nat)])

    charges = per_atom(calculator.get_kpm_pdos(n_moments=4096))
    monkeypatch.setattr(kdos, "with_berry_terms", lambda c, hs, r: hs)
    bare = per_atom(calculator.get_kpm_pdos(n_moments=4096))
    assert np.abs(charges - lowdin).max() < 1e-4
    assert np.abs(bare - lowdin).max() > 5e-4


@pytest.mark.parametrize("kind", ["us", "paw"])
def test_an_augmented_run_takes_h_e_inside_the_symmetrized_operator(kind):
    """F9 (V7): the PDOS of an ultrasoft and a PAW run with ``result=`` against ``eigh(H + H_E, S)``.

    The route is ``S^(-1/2) (H + H_E) S^(-1/2)`` on the given start vectors
    ``S^(-1/2) chi``. ``exec_numbers.log``, at 8 Ry and N = 16: 1.9e-14 (US) and 1.4e-14
    (PAW) of 2, the term dropped 2.9e-3 in both. Moved here
    from the fast file at 7.5 s and 8.9 s; its fold arm is the fast
    ``test_the_fold_stays_off_with_h_e``.
    """
    from defuqumat.kpm.traces import run_kpm_pdos

    calc, density, becsum, _, stand_in, with_term, without = fast._si_cube(kind)
    out = run_kpm_pdos(calc.system, calc.pseudos, density, becsum=becsum, calculation=calc,
                       result=stand_in, n_moments=fast.SI_N, fermi_energy=0.0)
    reference = fast._si_pdos_reference(calc, with_term, out.centre, out.half_width, fast.SI_N)
    dropped = fast._si_pdos_reference(calc, without, out.centre, out.half_width, fast.SI_N)
    assert fast._gap(out.moments[0], reference) < 1e-10
    assert fast._gap(dropped, reference) > 1e-3


def test_a_spinor_with_spin_orbit_coupling_carries_h_e():
    """F12 (V14): trigonal selenium with spin-orbit coupling, one string at 6 Ry, against the hand-built ``H_E``.

    On a norm-conserving dataset the coupling is in ``dvan_so`` only, so the term is the
    plain spinor one; this is the measurement that keeps the regime admitted. The SG15
    dataset carries no atomic orbitals (no ``PP_CHI``), so the first-order row is the LDOS
    at a point, with its three arms. ``exec_numbers.log`` (``ndim`` 290, 18 occupied
    bands): ``berry.matrix`` against the hand-built term 2.3e-18 of 2.1e-3, the exact DOS
    2.3e-13 of 281.5 (dropped 1.1e-3), the LDOS 2.4e-16 of 0.51 (dropped 8.2e-5, the other
    sign 1.6e-4, ``a -> i a`` 7.9e-5). Moved here from the fast file at 8.7 s.
    """
    from defuqumat.kpm.dos import kpm_setup
    from defuqumat.kpm.traces import run_kpm_ldos

    calc, density, h, stand_in = fast._selenium()
    assert calc.berry_field.spin_orbit and calc.berry_field.occupied() == 18
    assert calc.system.lspinorb and not calc.system.domag
    _, (attached,), _ = kpm_setup(calc.system, calc.pseudos, density, calculation=calc,
                                  trace="dos", result=stand_in)
    terms = fast._hand_terms(calc, stand_in)
    for ik, m in enumerate(terms):
        assert fast._gap(attached.berry.matrix(ik), m) < 1e-12
    n = 16
    dos = fast._exact_dos(calc, density, stand_in, n=n)
    reference = fast._dos_moments(calc, h, terms, dos.centre, dos.half_width, n)
    dropped = fast._dos_moments(calc, h, None, dos.centre, dos.half_width, n)
    assert fast._gap(dos.samples[0, 0], reference) < 1e-9
    assert fast._gap(dropped, reference) > 3e-4  # 1.1e-3
    ldos = run_kpm_ldos(calc.system, calc.pseudos, density, [fast.POINT], calculation=calc,
                        result=stand_in, n_moments=n, fermi_energy=0.0)
    arms = {"dropped": None, "other sign": [-t for t in terms],
            "a -> i a": fast._hand_terms(calc, stand_in, phase=1j)}
    reference = fast._projected_moments(calc, h, terms, None, ldos.centre, ldos.half_width,
                                        n)[1]
    assert fast._gap(ldos.moments[0], reference) < 1e-11
    for label, wrong in arms.items():  # 8.2e-5, 1.6e-4, 7.9e-5
        arm = fast._projected_moments(calc, h, wrong, None, ldos.centre, ldos.half_width, n)[1]
        assert fast._gap(arm, reference) > 2e-5, label


def test_a_spiral_with_lelfield_along_axes():
    """F11, the rest (V3, V1, V4): the spiral ``c2`` with the field along ``q``, along given axes, the DOS and the LDOS.

    ``exec_numbers-f11.log`` (the same computations): the PDOS along two given axes 1.1e-14
    of 1 (dropped 3.1e-1), the exact DOS at N = 16 1.1e-13 of 212 (dropped 4.2e-1), the LDOS
    8.3e-16 of 0.50 (dropped 2.9e-3). Moved from the fast file at 10 s with them.
    """
    from defuqumat.kpm.traces import (axis_start_vectors, point_vectors, run_kpm_ldos,
                                      run_kpm_pdos)
    from defuqumat.projwfc.projections import atomic_orbitals, calculation_channels
    from defuqumat.workflows.pdos import laboratory_to_turned

    calc, density, h, stand_in = fast._spiral_with_field()
    terms = fast._hand_terms(calc, stand_in)
    axes = np.array([[1.0, 0.0, 0.0], [0.3, 0.8, -0.52]])
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    orbitals = jax.numpy.swapaxes(atomic_orbitals(calc), 1, 2)
    common = dict(calculation=calc, result=stand_in, n_moments=fast.N, fermi_energy=0.0)
    pdos = run_kpm_pdos(calc.system, calc.pseudos, density, spin_axis="local", axes=axes,
                        **common)
    starts, _ = axis_start_vectors(calc, orbitals, calculation_channels(calc),
                                   laboratory_to_turned(axes, calc))
    vectors = np.swapaxes(np.asarray(starts), 1, 2)
    reference = fast._projected_moments(calc, h, terms, vectors, pdos.centre,
                                        pdos.half_width)[0]
    dropped = fast._projected_moments(calc, h, None, vectors, pdos.centre, pdos.half_width)[0]
    assert fast._gap(pdos.moments.reshape(-1, fast.N), reference) < 1e-11
    assert fast._gap(dropped, reference) > 1e-1
    dos = fast._exact_dos(calc, density, stand_in, n=16)
    reference = fast._dos_moments(calc, h, terms, dos.centre, dos.half_width, 16)
    assert fast._gap(dos.samples[0, 0], reference) < 1e-9
    assert fast._gap(fast._dos_moments(calc, h, None, dos.centre, dos.half_width, 16),
                     reference) > 1e-2
    ldos = run_kpm_ldos(calc.system, calc.pseudos, density, [fast.POINT], **common)
    cell = calc.system.cell
    vectors = np.swapaxes(np.asarray(point_vectors(
        h, np.asarray(calc.basis_kpoints.crystal(cell)), [fast.POINT], float(cell.volume))),
        1, 2)
    reference = fast._projected_moments(calc, h, terms, vectors, ldos.centre,
                                        ldos.half_width)[0]
    dropped = fast._projected_moments(calc, h, None, vectors, ldos.centre, ldos.half_width)[0]
    reference, dropped = reference[:1] + reference[1:], dropped[:1] + dropped[1:]
    assert fast._gap(ldos.moments[0], reference) < 1e-11
    assert fast._gap(dropped, reference) > 1e-3


def test_the_spiral_with_lelfield_at_its_scf(monkeypatch):
    """S5 (D5's condition): ``h-chain-spiral-lelfield.in`` at 8 Ry, its SCF at ``conv_thr = 1e-11``, end to end.

    ``get_kpm_pdos(spin_axis="z")`` and ``get_kpm_pdos()`` (the default ``"local"``, its
    axes from the SCF's own states, the result that also gives the term) at N = 2048:
    the charge of each curve below mid-gap against P203's weights of the SCF's states
    (``atomic_projections(components="spin")``, ``resolve_spin_axis``). ``exec_spiral-1e-11.log``:
    ``z`` 3.8e-7 (no ``H_E`` 3.0e-6), ``local`` 5.9e-7 (no ``H_E`` 6.6e-6). At ``conv_thr =
    1e-8`` the ``local`` row reads 5.8e-6, the SCF's floor (the reference itself moves by
    7.1e-6 between the two), and with no field the same rows read 1.7e-6 and 1.1e-6
    (``exec_spiral-zero-1e-11.log``), the floor of the spiral's own route. The arm is thin
    (the field across the chain moves the on-axis charge at second order), so V12 is
    asserted too, with the I85 control (the hand-built term with both spinor components
    gathered on the up rows): 5.6e-7 against 4.1e-4 of ``max |T'|`` 5.0e-4 (the Fable read,
    ``review-exec/probe_b.log``). Bounds: ``z`` 1.5e-6 with its arm above 2.5e-6 (measured
    3.0e-6, a thin arm); ``local`` 5e-6 and no arm asserted, since the KPM value crosses the
    reference as N grows (1.2e-5, 5.9e-7, 1.9e-6 at N = 1024, 2048, 4096) and the arm
    (6.6e-6) cannot be told from that; V12 3e-6 and its control above 1e-4.
    """
    import defuqumat.kpm.dos as kdos
    from defuqumat.kpm.moments import live_mask
    from defuqumat.projwfc.projections import atomic_projections, calculation_channels
    from defuqumat.workflows.nscf import fixed_density_hamiltonians
    from defuqumat.workflows.pdos import laboratory_to_turned, resolve_spin_axis

    calculator = _calculator("h-chain-spiral-lelfield.in", 1e-11,
                             (("ecutwfc = 25.0", "ecutwfc = 8.0"),))
    result = calculator.get_scf()
    calc = calculator.calculation
    e = np.asarray(result.eigenvalues)
    mid = 0.5 * (e[:, 0].max() + e[:, 1].min())
    (h,) = fixed_density_hamiltonians(calc, result.density)
    (hb,) = kdos.with_berry_terms(calc, (h,), result)
    states = np.asarray(result.wavefunctions)
    mask = np.asarray(live_mask(h))
    v12 = scale = 0.0
    for ik in range(calc.system.kpoints.nk):
        live = mask[ik]
        m = np.asarray(h.matrix(ik))[np.ix_(live, live)]
        t = np.asarray(hb.berry.matrix(ik))[np.ix_(live, live)]
        psi = states[0, ik, :1][:, live].T
        p = psi @ psi.conj().T
        q = np.eye(p.shape[0]) - p
        v12 = max(v12, np.abs(t + q @ m @ p + p @ m @ q).max())
        scale = max(scale, np.abs(t).max())
    assert v12 < 3e-6 and scale > 1e-4
    stand_in = types.SimpleNamespace(wavefunctions=result.wavefunctions)
    control = fast._hand_terms(calc, stand_in, up_rows_only=True)
    worst = 0.0
    for ik in range(calc.system.kpoints.nk):
        live = mask[ik]
        m = np.asarray(h.matrix(ik))[np.ix_(live, live)]
        t = control[ik][np.ix_(live, live)]
        psi = states[0, ik, :1][:, live].T
        p = psi @ psi.conj().T
        q = np.eye(p.shape[0]) - p
        worst = max(worst, np.abs(t + q @ m @ p + p @ m @ q).max())
    assert worst > 1e-4  # the I85 control: 4.1e-4
    labels = [c for c in calculation_channels(calc) if c.s_z > 0]
    below = (e < mid).astype(float)
    k_weights = np.asarray(calc.system.kpoints.weights)
    components = atomic_projections(calc, result.wavefunctions, components="spin")

    def reference(spin_axis, axes=None):
        weights, _, _ = resolve_spin_axis(
            components, labels, None, calc.system.structure.nat, spin_axis, spiral=True,
            axes=None if axes is None else laboratory_to_turned(axes, calc))
        return np.einsum("k,skpb,kb->sp", k_weights, np.asarray(weights), below)

    def charges(kpm, label):
        q = np.asarray(kpm.charges_at(mid))
        if label == "z":  # (1, 2 nproj) columns onto (2, nproj) rows by s_z
            up = [i for i, c in enumerate(kpm.channels) if c.s_z > 0]
            down = [i for i, c in enumerate(kpm.channels) if c.s_z < 0]
            q = np.stack([q[0, up], q[0, down]])
        return q

    original = kdos.with_berry_terms
    for label, options, bound, arm in (("z", dict(spin_axis="z"), 1.5e-6, 2.5e-6),
                                       ("local", {}, 5e-6, None)):
        monkeypatch.setattr(kdos, "with_berry_terms", original)
        kpm = calculator.get_kpm_pdos(n_moments=2048, **options)
        ref = reference("z") if label == "z" else reference("local", kpm.spin_axes)
        monkeypatch.setattr(kdos, "with_berry_terms", lambda c, hs, r: hs)
        bare = calculator.get_kpm_pdos(n_moments=2048, **options)
        assert np.abs(charges(kpm, label) - ref).max() < bound, label
        if arm is not None:
            assert np.abs(charges(bare, label) - ref).max() > arm, label
