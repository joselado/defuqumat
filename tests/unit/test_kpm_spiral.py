"""The KPM traces of a norm-conserving spin spiral (P206, ``notes/incompat/kpm-spiral.md``).

A spiral's state at ``k`` is the up component on the sphere of ``k + q/2`` (row
``ik`` of the doubled basis) beside the down one on the sphere of ``k - q/2``
(row ``nk + ik``). Every check here is at the starting density, which carries
the moments by construction, so no SCF is run. The references are built on the
dense ``SpinorHamiltonian.matrix(ik)``, restricted to a live block taken by hand
from the basis' own mask rows, never from :func:`~defuqumat.kpm.moments.live_mask`,
so a mutant of the route's mask does not move the reference with it. Each
identity has its arm on the reference side, the wrong rule, which must miss by
the stated factor.

The tests are ordered by cell, and the calculations sit behind
``lru_cache(maxsize=2)``, so that the cells are not all held at once.
"""

from __future__ import annotations

import functools
import types
import warnings
from pathlib import Path

import jax
import numpy as np
import pytest

import defuqumat  # noqa: F401
from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.scf.driver import Calculation
from defuqumat.system.builder import build_system
from defuqumat.workflows.nscf import fixed_density_hamiltonians

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]
PSEUDO = ROOT / "data" / "pseudo"
QE = ROOT / "data" / "qe"

H2_CHEAP = (("ecutwfc = 25.0, ecutrho = 100.0", "ecutwfc = 4.0, ecutrho = 16.0"),)
#: The cells, chosen for cost: an identity of the route holds at any cutoff.
CELLS = {
    # the main cell: conical atom 1, atom 2 at angle2 = 50, so B'_y /= 0
    "c2": ("h2-chain-spiral-cone.in", ()),
    # the same at -q: the exchanged spheres at the same m'
    "c2-minus": ("h2-chain-spiral-cone.in",
                 (("spiral_q(3) = 0.25", "spiral_q(3) = -0.25"),)),
    "h2": ("h2-chain-spiral.in", H2_CHEAP),
    "h2-q0": ("h2-chain-spiral.in", H2_CHEAP + (("spiral_q(3) = 0.25", "spiral_q(3) = 0.0"),)),
    "h2-plain": ("h2-chain-spiral.in", H2_CHEAP + (
        ("    spiral_q(1) = 0.0, spiral_q(2) = 0.0, spiral_q(3) = 0.25\n", ""),)),
    "h2-u": ("h2-chain-spiral.in", H2_CHEAP, "HUBBARD {ortho-atomic}\n U H-1s 4.0\n"),
    # the h2 geometry with a dataset that carries projectors (3s 3p, PP_CHI)
    "si2": ("h2-chain-spiral.in", (("ecutwfc = 25.0, ecutrho = 100.0",
                                    "ecutwfc = 6.0, ecutrho = 24.0"),
                                   ("H  1.008  H.pz-vbc.UPF", "Si 28.086 Si.pz-vbc.UPF"),
                                   (" H 0.0000000000", " Si 0.0000000000"),
                                   (" H 3.0000000000", " Si 3.0000000000"),
                                   ("nbnd = 8", "nbnd = 12"))),
    # c2 with Si.pz-vbc on both species: 3s 3p, projectors, the turn live on both atoms
    "c2-si": ("h2-chain-spiral-cone.in", (
        (" H1  1.008  H.pz-vbc.UPF", " Si1 28.086 Si.pz-vbc.UPF"),
        (" H2  1.008  H.pz-vbc.UPF", " Si2 28.086 Si.pz-vbc.UPF"),
        (" H1 0.0000000000", " Si1 0.0000000000"), (" H2 3.0000000000", " Si2 3.0000000000"),
        ("nbnd = 8", "nbnd = 12"))),
    # refusals only, at the lowest cutoff that builds
    "o2-us": ("o2-chain-spiral-us.in", (("ecutwfc = 25.0, ecutrho = 200.0",
                                         "ecutwfc = 5.0, ecutrho = 40.0"),)),
}


@pytest.fixture(autouse=True)
def _clear_compiled():
    yield
    jax.clear_caches()


def _text(name, swaps=(), append=""):
    text = (QE / name).read_text()
    for old, new in swaps:
        assert old in text, old
        text = text.replace(old, new)
    return text + append


def _from_text(text):
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Calculation(system, pseudos)


@functools.lru_cache(maxsize=2)
def _cell(name):
    """``(calculation, density, hamiltonian)`` of a cell at its starting density."""
    calc = _from_text(_text(*CELLS[name]))
    density = calc.starting_density()
    ns = calc.starting_ns() if calc.is_hubbard else None
    (h,) = fixed_density_hamiltonians(calc, density, ns=ns)
    return calc, density, h, ns


def _spheres(calc, ik, up_on_both=False):
    """The live block of a spiral state at ``ik``, by hand from the basis' mask rows."""
    nk = calc.system.kpoints.nk
    mask = np.asarray(calc.basis.planewaves.mask)
    if not calc.spiral:
        return np.concatenate([mask[ik], mask[ik]])
    down = mask[ik] if up_on_both else mask[nk + ik]
    return np.concatenate([mask[ik], down])


def _dense(calc, h, up_on_both=False, minus=None):
    """``[(e, v)]`` per k-point on the hand-built live block; ``minus`` subtracts a term."""
    out = []
    for ik in range(calc.system.kpoints.nk):
        live = _spheres(calc, ik, up_on_both)
        m = np.asarray(h.matrix(ik))
        if minus is not None:
            m = m - np.asarray(minus(ik))
        e, v = np.linalg.eigh(m[np.ix_(live, live)])
        full = np.zeros((h.ndim, v.shape[1]), complex)
        full[live] = v
        out.append((e, full))
    return out


def _cheb(e, centre, half, n):
    x = np.clip((np.asarray(e) - centre) / half, -1.0, 1.0)
    return np.cos(np.arange(n)[None, :] * np.arccos(x)[:, None])


def _trace_reference(spectra, weights, centre, half, n):
    return sum(w * _cheb(e, centre, half, n).sum(axis=0) for (e, _), w in zip(spectra, weights))


def _exact_dos(calc, density, ns=None, n_moments=16, **options):
    from defuqumat.kpm.dos import run_kpm_dos

    return run_kpm_dos(calc.system, calc.pseudos, density, calculation=calc, ns=ns,
                       trace="exact", n_moments=n_moments, fermi_energy=0.0,
                       control_variate=False, **options)


@pytest.fixture
def no_recursion(monkeypatch):
    """Any Lanczos or Chebyshev recursion fails: a refused call must cost none."""
    import defuqumat.kpm.bounds as bounds
    import defuqumat.kpm.dos as kdos

    def forbidden(*args, **kwargs):
        raise AssertionError("a refused call reached the recursion")

    monkeypatch.setattr(bounds, "spectral_interval", forbidden)
    monkeypatch.setattr(kdos, "spectral_interval", forbidden)


# -- c2: the conical two-species cell --------------------------------------------------


def test_the_exact_dos_of_a_spiral_is_its_dense_spectrum():
    """V1: the route's exact moments are ``sum_i T_n(e_i')`` of the dense matrix on the two spheres.

    The dense ``matrix(ik)`` shares ``_rows`` with the route, so this checks the
    recursion and the doubled vector; the rows are held by the supercell (slow
    S1) and by the hand-built ``H(k)`` of ``review/run_a.py``. Arms on the
    reference side: the up sphere's mask on both halves, and the spheres
    exchanged (the spectrum at ``-q`` at the same ``m'``, which ``c2``'s
    ``B'_y /= 0`` lets the k-summed trace see).
    """
    calc, density, h, _ = _cell("c2")
    result = _exact_dos(calc, density)
    got = result.samples[0, 0]
    weights = np.asarray(calc.system.kpoints.weights)
    centre, half, n = result.centre, result.half_width, result.n_moments
    reference = _trace_reference(_dense(calc, h), weights, centre, half, n)
    assert np.max(np.abs(got - reference)) < 1e-10 * reference[0]
    one_sphere = _trace_reference(_dense(calc, h, up_on_both=True), weights, centre, half, n)
    assert np.max(np.abs(got - one_sphere)) > 1e-1
    minus, _, h_minus, _ = _cell("c2-minus")
    exchanged = _trace_reference(_dense(minus, h_minus), weights, centre, half, n)
    # measured 1.5e-2 at N = 16 against the agreement 1.2e-13 (stage_checks-dos.log)
    assert np.max(np.abs(got - exchanged)) > 1e-3


def test_the_k_chunk_does_not_show():
    """F2: one k-point in flight against the whole axis, exact moments."""
    from defuqumat.kpm.dos import kpm_moments

    calc, _, h, _ = _cell("c2")
    weights = np.asarray(calc.system.kpoints.weights)
    spectra = _dense(calc, h)
    low = min(e[0] for e, _ in spectra)
    high = max(e[-1] for e, _ in spectra)
    centre, half = 0.5 * (low + high), 0.51 * (high - low)
    whole = kpm_moments((h,), weights, centre, half, 16, trace="exact", k_batch=None)
    chunked = kpm_moments((h,), weights, centre, half, 16, trace="exact", k_batch=1)
    assert np.max(np.abs(whole - chunked)) < 1e-11 * whole[0, 0, 0]


def test_the_kpoints_route_of_a_spiral():
    """F17: the SCF's own k-set passed as ``kpoints=`` builds a fresh spiral and the same trace."""
    calc, density, _, _ = _cell("c2")
    own = _exact_dos(calc, density)
    passed = _exact_dos(calc, density, kpoints=calc.system.kpoints)
    assert passed.centre == own.centre and passed.half_width == own.half_width
    assert np.max(np.abs(passed.samples - own.samples)) < 1e-11 * own.samples[0, 0, 0]


#: Two axes per atom of ``c2`` in the laboratory frame, away from z and from each other.
C2_AXES = np.array([[0.48, -0.31, 0.82], [-0.60, 0.70, -0.39]])


def _dense_states(calc, h, centre, half, n):
    """``(psi (nk, nb, ndim), T (nk, nb, N))``: every dense state, zero-padded to one ``nb``."""
    spectra = _dense(calc, h)
    width = max(v.shape[1] for _, v in spectra)
    nk = len(spectra)
    psi = np.zeros((nk, width, h.ndim), complex)
    cheb = np.zeros((nk, width, n))
    for ik, (e, v) in enumerate(spectra):
        psi[ik, : v.shape[1]] = v.T
        cheb[ik, : v.shape[1]] = _cheb(e, centre, half, n)
    return psi, cheb


def _axis_reference(calc, psi, cheb, axes, rule=None, turn=True):
    """``(2, nproj, N)``: P203's route on the dense states, ``sum_n W_+- T_n(e_n')``."""
    from defuqumat.projwfc.projections import atomic_projections, calculation_channels
    from defuqumat.workflows.pdos import laboratory_to_turned, resolve_spin_axis

    components = atomic_projections(calc, jax.numpy.asarray(psi)[None], symmetrize=False,
                                    components="spin", _wrong_rule=rule)
    labels = [c for c in calculation_channels(calc) if c.s_z > 0]
    given = laboratory_to_turned(axes, calc) if turn else np.asarray(axes)
    weights, _, _ = resolve_spin_axis(components, labels, None, calc.system.structure.nat,
                                      "local", spiral=True, axes=given)
    return np.einsum("k,skpb,kbn->spn", np.asarray(calc.system.kpoints.weights),
                     np.asarray(weights), cheb)


def _kpm_pdos(calc, density, **options):
    from defuqumat.kpm.traces import run_kpm_pdos

    return run_kpm_pdos(calc.system, calc.pseudos, density, calculation=calc, n_moments=16,
                        fermi_energy=0.0, **options)


def test_the_axis_curves_are_p203_s_on_the_dense_states():
    """V6: the moments of ``v_+-`` along given axes are P203's ``(n +- a . s)/2`` on the dense states.

    The reference is P203's own route (``atomic_projections(components="spin")``
    and ``resolve_spin_axis``) on every dense eigenvector, which fixes the sense
    of the turn to P203's. Arms on the reference side: P203's turn with the
    other sign (``"minus"``), no turn (``"no-turn"``), and the laboratory axes
    used as turned ones (``q . tau`` is not zero on either atom of ``c2``).
    """
    calc, density, h, _ = _cell("c2")
    result = _kpm_pdos(calc, density, spin_axis="local", axes=C2_AXES)
    assert result.nspin == 2 and result.spin_axis == "local"
    assert result.pdos.shape[:2] == (2, len(result.channels))
    assert all(c.s_z is None for c in result.channels)
    np.testing.assert_allclose(result.spin_axes,
                               C2_AXES / np.linalg.norm(C2_AXES, axis=1)[:, None], atol=1e-14)
    psi, cheb = _dense_states(calc, h, result.centre, result.half_width, result.n_moments)
    axes = result.spin_axes
    reference = _axis_reference(calc, psi, cheb, axes)
    assert np.max(np.abs(result.moments - reference)) < 1e-12
    for rule in ("minus", "no-turn"):
        assert np.max(np.abs(result.moments - _axis_reference(calc, psi, cheb, axes, rule))) > 1e-2
    unturned = _axis_reference(calc, psi, cheb, axes, turn=False)
    assert np.max(np.abs(result.moments - unturned)) > 1e-2


def _states_result(calc, h):
    """A stand-in for an SCF result on ``c2``: the dense states and smooth occupations ``wg``."""
    spectra = _dense(calc, h)
    width = max(v.shape[1] for _, v in spectra)
    nk = len(spectra)
    psi = np.zeros((nk, width, h.ndim), complex)
    energies = np.full((nk, width), 1e3)
    for ik, (e, v) in enumerate(spectra):
        psi[ik, : v.shape[1]] = v.T
        energies[ik, : v.shape[1]] = e
    level = np.sort(energies.ravel())[2 * nk]  # about two states per k-point below it
    weights = np.asarray(calc.system.kpoints.weights)
    occupations = weights[:, None] / (1.0 + np.exp(np.minimum((energies - level) / 0.05, 700.0)))
    return types.SimpleNamespace(wavefunctions=jax.numpy.asarray(psi)[None],
                                 occupations=occupations)


def test_the_default_axes_are_the_states_local_axes():
    """D3, the default path: ``spin_axis=None`` with ``result=`` takes ``local_axes`` of the states.

    The result is the dense states of ``c2`` with smooth occupations, so both
    atoms are off the origin and the ``q . tau`` turn is live. The axes equal
    ``local_axes(calc, result)``, the one computation ``get_pdos`` makes, and the
    moments meet P203's route at those axes. Arm: the axes along ``z``.
    """
    from defuqumat.workflows.pdos import local_axes

    calc, density, h, _ = _cell("c2")
    fake = _states_result(calc, h)
    result = _kpm_pdos(calc, density, result=fake)
    assert result.spin_axis == "local" and result.kept_z == ()
    axes, kept = local_axes(calc, fake)
    assert kept == ()
    np.testing.assert_array_equal(result.spin_axes, axes)
    assert np.min(np.linalg.norm(axes[:, :2], axis=1)) > 1e-2  # away from z
    psi, cheb = _dense_states(calc, h, result.centre, result.half_width, result.n_moments)
    reference = _axis_reference(calc, psi, cheb, axes)
    assert np.max(np.abs(result.moments - reference)) < 1e-12
    along_z = _axis_reference(calc, psi, cheb, np.tile([0.0, 0.0, 1.0], (2, 1)))
    assert np.max(np.abs(result.moments - along_z)) > 1e-2


def test_an_axis_start_is_the_moment_of_its_components():
    """V7: the route's ``v_+-`` moments are ``(n +- a . s)/2`` from the paired doubling, test side.

    The four moments ``n, s`` of each spatial orbital from two independent
    families ``T_m(H') phi_up`` and ``T_m(H') phi_dn`` on ``h.apply``, with the
    cross moment ``<phi_dn|T_n|phi_up>`` by ``c_2m = 2 <b_m|a_m> - c_0`` and
    ``c_2m+1 = 2 <b_m+1|a_m> - c_1``. The arm: ``a`` and ``-a`` exchanged, which
    misses by ``max |a . s|``.
    """
    calc, density, h, _ = _cell("c2")
    result = _kpm_pdos(calc, density, spin_axis="local", axes=C2_AXES)
    expected = _paired_expected(calc, h, result)
    assert np.max(np.abs(result.moments - expected)) < 1e-12
    swapped = expected[::-1]
    assert np.max(np.abs(result.moments - swapped)) > 1e-2


def _paired_expected(calc, h, result):
    """``(2, nproj, N)``: ``(n +- a . s)/2`` from the paired doubling on ``h.apply``, test side."""
    from defuqumat.projwfc.projections import atomic_orbitals, calculation_channels, spin_columns
    from defuqumat.workflows.pdos import laboratory_to_turned

    centre, half, n = result.centre, result.half_width, result.n_moments
    orbitals = np.swapaxes(np.asarray(atomic_orbitals(calc)), 1, 2)  # (nk, natw, ndim)
    channels = calculation_channels(calc)
    up, down = spin_columns(channels)
    weights = np.asarray(calc.system.kpoints.weights)
    nk = calc.system.kpoints.nk
    diag = np.zeros((len(channels), n))
    cross = np.zeros((len(up), n), complex)
    for ik in range(nk):
        live = _spheres(calc, ik)

        def apply(v, ik=ik, live=live):
            return np.where(live, (np.asarray(h.apply(jax.numpy.asarray(v), ik)) - centre * v)
                            / half, 0.0)

        family = [orbitals[ik], apply(orbitals[ik])]
        for _ in range(n // 2 - 1):
            family.append(2.0 * apply(family[-1]) - family[-2])
        family = np.asarray(family)  # (n/2 + 1, natw, ndim)
        same = np.einsum("mrg,mrg->mr", family.conj(), family).real
        follow = np.einsum("mrg,mrg->mr", family[1:].conj(), family[:-1]).real
        pair_same = np.einsum("mpg,mpg->mp", family[:, down].conj(), family[:, up])
        pair_next = np.einsum("mpg,mpg->mp", family[1:, down].conj(), family[:-1, up])
        d = np.zeros((len(channels), n))
        c = np.zeros((len(up), n), complex)
        d[:, 0], d[:, 1], c[:, 0], c[:, 1] = same[0], follow[0], pair_same[0], pair_next[0]
        for m in range(1, n // 2):
            d[:, 2 * m] = 2 * same[m] - same[0]
            d[:, 2 * m + 1] = 2 * follow[m] - follow[0]
            c[:, 2 * m] = 2 * pair_same[m] - pair_same[0]
            c[:, 2 * m + 1] = 2 * pair_next[m] - pair_next[0]
        diag += weights[ik] * d
        cross += weights[ik] * c
    q = np.asarray(calc.system.spiral_q, dtype=float)
    tau = np.asarray(calc.system.structure.positions_crystal(calc.system.cell), dtype=float)
    atom = np.array([channels[i].atom for i in up])
    plus = 2.0 * np.exp(2j * np.pi * (tau[atom] @ q))[:, None] * cross  # s_x + i s_y, turned
    density_n = diag[up] + diag[down]
    spin = np.stack([plus.real, plus.imag, diag[up] - diag[down]])  # (3, nproj, N)
    a = laboratory_to_turned(result.spin_axes, calc)[atom]  # (nproj, 3)
    along = np.einsum("pi,ipn->pn", a, spin)
    return np.stack([0.5 * (density_n + along), 0.5 * (density_n - along)])


def test_the_z_columns_of_the_spiral_pdos_are_the_up_and_down_orbitals():
    """F9, D2: ``spin_axis="z"`` is the start block of the spliced orbitals as it is, and ``+z`` through ``v_+-`` agrees.

    The ``"z"`` moments against ``sum_n |<phi|psi_n>|^2 T_n(e_n')`` on the dense
    states, and against the axis route at ``spin_axis=(0, 0, 1)``, whose
    ``v_+ = e^{+i t} phi_up`` and ``v_- = -e^{i (phi - t)} phi_dn`` carry phases
    the moments do not see.
    """
    from defuqumat.projwfc.projections import atomic_orbitals, calculation_channels, spin_columns

    calc, density, h, _ = _cell("c2")
    along_z = _kpm_pdos(calc, density, spin_axis="z")
    assert along_z.nspin == 1 and along_z.spin_axis == "z"
    psi, cheb = _dense_states(calc, h, along_z.centre, along_z.half_width, along_z.n_moments)
    orbitals = np.asarray(atomic_orbitals(calc))  # (nk, ndim, natw)
    amplitude = np.einsum("kgr,kbg->krb", orbitals.conj(), psi)
    reference = np.einsum("k,krb,kbn->rn", np.asarray(calc.system.kpoints.weights),
                          np.abs(amplitude) ** 2, cheb)
    assert np.max(np.abs(along_z.moments[0] - reference)) < 1e-12
    vector = _kpm_pdos(calc, density, spin_axis=np.array([0.0, 0.0, 1.0]))
    assert vector.spin_axis == "vector"
    up, down = spin_columns(calculation_channels(calc))
    assert np.max(np.abs(vector.moments[0] - along_z.moments[0, up])) < 1e-13
    assert np.max(np.abs(vector.moments[1] - along_z.moments[0, down])) < 1e-13


def test_what_a_spiral_kpm_trace_still_refuses(monkeypatch, no_recursion):
    """V15: each refusal by its phrase, before any recursion, and the guard fails closed."""
    from defuqumat.kpm import conductivity, dos, moments, traces

    from defuqumat.system.kpoints import KPoints

    calc, density, h, _ = _cell("c2")
    common = dict(calculation=calc, n_moments=8, fermi_energy=0.0)
    # the allowlist: a trace that is not in it is refused by SPIRAL_TRACE_REFUSED
    assert "unfolded" not in dos.SPIRAL_TRACES
    with pytest.raises(NotImplementedError, match="KPM unfolded trace of a spin spiral"):
        dos.kpm_setup(calc.system, calc.pseudos, density, calculation=calc, trace="unfolded")
    # a k-set reduced by time reversal alone, which the constructor accepts on a spiral
    halved = KPoints.automatic((1, 1, 4), (0, 0, 0), calc.system.cell,
                               rotations=np.eye(3, dtype=int)[None])
    assert halved.nk < calc.system.kpoints.nk
    with pytest.raises(NotImplementedError, match="reduced k-set passed as kpoints="):
        dos.run_kpm_dos(calc.system, calc.pseudos, density, kpoints=halved, n_random=1,
                        control_variate=False, **common)
    with pytest.raises(NotImplementedError, match="spin_resolved on a spin spiral"):
        dos.run_kpm_dos(calc.system, calc.pseudos, density, spin_resolved=True, **common)
    # ``spin_resolved_dos`` refuses before it reaches ``spin_moments``, which refuses too
    with monkeypatch.context() as patch:
        patch.setattr(moments, "spin_moments", lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("spin_resolved_dos reached spin_moments")))
        with pytest.raises(NotImplementedError, match="spin_resolved on a spin spiral"):
            dos.spin_resolved_dos((h,), np.ones(4) / 4, 0.0, 1.0, 8, 1, 0, "jackson",
                                  np.zeros(1), None)
    with pytest.raises(NotImplementedError, match="spin_resolved on a spin spiral"):
        moments.spin_moments(h, 0.0, 1.0, jax.random.PRNGKey(0), 8, 1)
    # the local axis of a direct call with neither the states nor the axes
    with pytest.raises(NotImplementedError, match="no states to find that moment"):
        traces.run_kpm_pdos(calc.system, calc.pseudos, density, **common)
    with pytest.raises(ValueError, match="part across z"):
        traces.run_kpm_pdos(calc.system, calc.pseudos, density, spin_axis=[1.0, 0.0, 0.0],
                            **common)
    # the argument checks before any build: states without wavefunctions, axes of zero length,
    # and an axis array whose axes= would be dropped
    with pytest.raises(ValueError, match="carries no wavefunctions"):
        traces.run_kpm_pdos(calc.system, calc.pseudos, density,
                            result=types.SimpleNamespace(wavefunctions=None), **common)
    with pytest.raises(ValueError, match="zero length"):
        traces.run_kpm_pdos(calc.system, calc.pseudos, density, spin_axis="local",
                            axes=np.zeros((2, 3)), **common)
    with pytest.raises(ValueError, match="axes would be dropped"):
        traces.run_kpm_pdos(calc.system, calc.pseudos, density, spin_axis=[0.0, 0.0, 1.0],
                            axes=C2_AXES, **common)
    with pytest.raises(NotImplementedError, match="KPM unfolding of a spin spiral"):
        traces.run_kpm_unfolded(calc.system, calc.pseudos, density, np.asarray(calc.system.cell.at),
                                [(0.0, 0.0, 0.0)], **common)
    # fail closed: no trace name, or a name that is not a trace
    with pytest.raises(TypeError):
        dos.require_a_kpm_regime(calc, (h,))
    with pytest.raises(TypeError):
        dos.kpm_setup(calc.system, calc.pseudos, density, calculation=calc)
    with pytest.raises(ValueError, match="trace must be one of"):
        dos.require_a_kpm_regime(calc, (h,), "exact")


def _with_field(text):
    """``lelfield`` with a field of 1e-3 along the chain, fixed occupations, as ``pw.x`` wants."""
    return (text.replace("calculation = 'scf'", "calculation = 'scf'\n    lelfield = .true.")
            .replace("mixing_beta = 0.3", "mixing_beta = 0.3\n    efield_cart(3) = 0.001")
            .replace("occupations = 'smearing', smearing = 'gaussian', degauss = 0.10",
                     "occupations = 'fixed'").replace("    nbnd = 8\n", ""))


def test_lelfield_and_a_meta_gga_are_refused_on_real_cells(no_recursion):
    """What ``lelfield`` and a meta-GGA still refuse, on cells that carry them.

    Since P207 the DOS, PDOS and LDOS of a spiral with ``lelfield`` carry ``H_E``,
    built from the SCF's states (``tests/unit/test_kpm_lelfield.py::
    test_a_spiral_with_lelfield``), so without ``result`` they are refused before any
    recursion; the guard reads ``Calculation.berry_field``, since the fixed-density
    Hamiltonians do not carry ``h.berry`` until ``kpm_setup`` attaches it. The
    conductivity of a plain noncollinear run with ``lelfield`` is refused at its door.
    """
    from defuqumat.kpm import conductivity, dos, traces

    field = _from_text(_with_field(_text(*CELLS["c2"])))
    assert field.spiral and field.berry_field is not None and field.berry_field.active
    density = field.starting_density()
    common = dict(calculation=field, n_moments=8, fermi_energy=0.0)
    for call in (lambda: dos.run_kpm_dos(field.system, field.pseudos, density, n_random=1,
                                         control_variate=False, **common),
                 lambda: traces.run_kpm_pdos(field.system, field.pseudos, density,
                                             spin_axis="z", **common),
                 lambda: traces.run_kpm_ldos(field.system, field.pseudos, density,
                                             [(0.1, 0.2, 0.3)], **common)):
        with pytest.raises(NotImplementedError, match="pass result=scf_result"):
            call()
    plain = _from_text(_with_field(_text(*CELLS["h2-plain"])))
    assert not plain.spiral and plain.berry_field.active
    with pytest.raises(NotImplementedError, match="conductivity of a run with lelfield"):
        conductivity.run_kpm_conductivity(plain.system, plain.pseudos,
                                          plain.starting_density(), calculation=plain,
                                          n_moments=8, n_random=1, fermi_energy=0.0,
                                          control_variate=False)
    meta = _from_text(_text(*CELLS["c2"]).replace(
        "noncolin = .true.", "noncolin = .true.\n    input_dft = 'tb09'\n"
        "    noncollinear_gga = 'kubler'"))
    assert meta.spiral and meta.functional.is_meta
    density = meta.starting_density()
    with pytest.raises(NotImplementedError, match="spin spiral with a meta-GGA"):
        dos.run_kpm_dos(meta.system, meta.pseudos, density, calculation=meta,
                        tau=jax.numpy.zeros_like(density), n_moments=8, n_random=1,
                        fermi_energy=0.0, control_variate=False)


def _kpg(calc):
    """``(2 nk, npwx, 3)``: ``k +- q/2 + G`` in 1/bohr on each row of the doubled basis, by ``kplusg``."""
    return np.asarray(calc.basis.planewaves.kplusg(calc.basis.smooth, calc.basis_kpoints,
                                                    calc.system.cell))


POINT = np.array([0.1, 0.2, 0.3])


def _point_amplitudes(calc, psi, up_rows_on_both=False):
    """``(nk, nb)``: ``|psi_up(r0)|^2 + |psi_dn(r0)|^2`` of every dense state, from ``kplusg``."""
    nk = calc.system.kpoints.nk
    npwx = calc.basis.planewaves.npwx
    kpg = _kpg(calc)
    cell = calc.system.cell
    r0 = POINT @ np.asarray(cell.at)  # bohr
    volume = float(cell.volume)
    out = np.zeros(psi.shape[:2])
    for ik in range(nk):
        down = ik if up_rows_on_both else nk + ik
        up_amplitude = psi[ik, :, :npwx] @ (np.exp(1j * kpg[ik] @ r0) / np.sqrt(volume))
        down_amplitude = psi[ik, :, npwx:] @ (np.exp(1j * kpg[down] @ r0) / np.sqrt(volume))
        out[ik] = np.abs(up_amplitude) ** 2 + np.abs(down_amplitude) ** 2
    return out


def _ldos_check(calc, density, h):
    """``(got, reference, arm)``: the route's LDOS moments at ``POINT``, the reference and the one-row arm."""
    from defuqumat.kpm.traces import run_kpm_ldos

    result = run_kpm_ldos(calc.system, calc.pseudos, density, [POINT], calculation=calc,
                          n_moments=16, fermi_energy=0.0)
    psi, cheb = _dense_states(calc, h, result.centre, result.half_width, result.n_moments)
    weights = np.asarray(calc.system.kpoints.weights)
    reference = np.einsum("k,kb,kbn->n", weights, _point_amplitudes(calc, psi), cheb)
    arm = np.einsum("k,kb,kbn->n", weights,
                    _point_amplitudes(calc, psi, up_rows_on_both=True), cheb)
    return result.moments[0, 0], reference, arm


def test_the_ldos_point_vector_sits_on_each_sphere():
    """V11: the LDOS moments at a point are ``sum_n (|psi_up(r0)|^2 + |psi_dn(r0)|^2) T_n(e_n')``.

    ``psi(r0)`` from ``kplusg`` on each component's own row, not from the
    ``fft_index`` the route reads. The arm: the down component's plane waves
    taken from the up row. The ``exp(-+ i pi q . r0)`` part of the phase is a
    global phase of each component's vector and cannot show (a null, not
    counted).
    """
    calc, density, h, _ = _cell("c2")
    got, reference, arm = _ldos_check(calc, density, h)
    assert np.max(np.abs(got - reference)) < 1e-12
    assert np.max(np.abs(got - arm)) > 1e-3


def test_the_spiral_velocity_takes_the_doubled_list():
    """F13, D9: the velocity's k-list is ``spiral_kcart``, ``k + q/2`` then ``k - q/2``, ``2 nk`` rows."""
    from defuqumat.kpm.conductivity import velocity_kcart
    from defuqumat.system.spiral import spiral_kcart

    calc, _, _, _ = _cell("c2")
    kcart = np.asarray(velocity_kcart(calc))
    nk = calc.system.kpoints.nk
    assert kcart.shape == (2 * nk, 3)
    expected = np.asarray(spiral_kcart(calc.system.kpoints, calc.system.spiral_q,
                                       calc.system.cell))
    np.testing.assert_array_equal(kcart, expected)
    assert np.max(np.abs(kcart[:nk] - kcart[nk:])) > 0.0


def _velocity_reference(calc, h, centre, half, n, rule=None):
    """``(N, N)``: ``sum_k w_k Tr[v_z T_n(H') v_z T_m(H')]`` with ``v_z = 2 (k +- q/2 + G)_z`` on each sphere.

    Built on the dense eigenpairs, ``v_z`` written by hand from ``kplusg`` (no
    projectors on ``c2``, so the kinetic term is the whole velocity). ``rule``
    is an arm: ``"k-k"`` takes both components at ``k`` (``q/2`` taken off the
    up row and put on the down one), ``"exchanged"`` the up component at
    ``k - q/2`` and the down one at ``k + q/2``.
    """
    nk = calc.system.kpoints.nk
    kpg = _kpg(calc)
    cell = calc.system.cell
    shift = 0.5 * np.asarray(cell.k_to_cartesian(
        jax.numpy.asarray(calc.system.spiral_q, dtype=float))) * float(cell.tpiba)
    weights = np.asarray(calc.system.kpoints.weights)
    out = np.zeros((n, n), complex)
    for ik, (e, v) in enumerate(_dense(calc, h)):
        up, down = kpg[ik].copy(), kpg[nk + ik].copy()
        if rule == "k-k":
            up, down = up - shift, down + shift
        elif rule == "exchanged":
            up, down = up - 2 * shift, down + 2 * shift
        vz = 2.0 * np.concatenate([up[:, 2], down[:, 2]])
        matrix = v.conj().T @ (vz[:, None] * v)  # <i|v_z|j>
        t = _cheb(e, centre, half, n)  # (nb, N)
        out += weights[ik] * np.einsum("ij,jn,ji,im->nm", matrix, t, matrix, t)
    return out


def _velocity_check(calc, h, n=8):
    """``(got, reference, {arm: miss})``: the route's exact ``zz`` moments against the hand-built velocity."""
    from defuqumat.kpm.conductivity import conductivity_moments, velocity_tangents

    spectra = _dense(calc, h)
    low = min(e[0] for e, _ in spectra)
    high = max(e[-1] for e, _ in spectra)
    centre, half = 0.5 * (low + high), 0.51 * (high - low)
    moving, tangents = velocity_tangents(calc, (h,), [np.array([0.0, 0.0, 1.0])])
    mu, _, _ = conductivity_moments(h, moving[0], tuple(t[0] for t in tangents), centre, half,
                                    jax.random.PRNGKey(0),
                                    jax.numpy.asarray(calc.system.kpoints.weights), n, 1,
                                    kind="exact", k_batch=None)
    got = np.asarray(mu)[0, 0]
    reference = _velocity_reference(calc, h, centre, half, n)
    arms = {rule: float(np.max(np.abs(got - _velocity_reference(calc, h, centre, half, n,
                                                                rule))))
            for rule in ("k-k", "exchanged")}
    return got, reference, arms


def test_the_kinetic_velocity_of_a_spiral_sees_q():
    """F14: the exact two-index moments ``zz`` of the route against ``v_z = 2 (k +- q/2 + G)_z`` by hand.

    ``zz``, not ``xx``: across the chain the kinetic velocity does not carry
    ``q`` (blind, the plan's section 3). Arms on the reference side: both
    components at ``k``, and the components exchanged.
    """
    calc, _, h, _ = _cell("c2")
    got, reference, arms = _velocity_check(calc, h)
    scale = np.max(np.abs(reference))
    assert np.max(np.abs(got - reference)) < 1e-11 * scale
    for rule, miss in arms.items():
        assert miss > 1e-3 * scale, rule


# -- c2-si: the conical cell with p orbitals and projectors -----------------------------


def test_the_axis_curves_of_p_orbitals_with_projectors():
    """V6 and V11 on ``c2-si``: 3s 3p on both atoms, eight projectors each, the turn live.

    The axis curves against P203's route on every dense state, per ``l``, and
    the LDOS at a point with the projectors in ``H``. Arms on the reference
    side: P203's other turn sign, no turn, the laboratory axes unturned, the
    ``m`` of atom 1's p shell rotated (the pairing of the up and down columns),
    and for the LDOS the down plane waves from the up row.
    """
    calc, density, h, _ = _cell("c2-si")
    result = _kpm_pdos(calc, density, spin_axis="local", axes=C2_AXES)
    assert any(c.l == 1 for c in result.channels)
    psi, cheb = _dense_states(calc, h, result.centre, result.half_width, result.n_moments)
    axes = result.spin_axes
    reference = _axis_reference(calc, psi, cheb, axes)
    assert np.max(np.abs(result.moments - reference)) < 1e-12
    for rule in ("minus", "no-turn"):
        assert np.max(np.abs(result.moments - _axis_reference(calc, psi, cheb, axes, rule))) > 1e-2
    assert np.max(np.abs(result.moments - _axis_reference(calc, psi, cheb, axes,
                                                          turn=False))) > 1e-2
    perm = np.arange(len(result.channels))
    p = [j for j, c in enumerate(result.channels) if c.l == 1 and c.atom == 0]
    perm[p] = np.roll(p, 1)
    assert np.max(np.abs(result.moments - reference[:, perm])) > 1e-1
    got, ldos_reference, arm = _ldos_check(calc, density, h)
    assert np.max(np.abs(got - ldos_reference)) < 1e-12
    assert np.max(np.abs(got - arm)) > 1e-3


def test_the_spiral_conductivity_walks_to_the_whole_route():
    """P227: the velocity tables on the doubled list, built a chunk at a time, give the whole route's tensor.

    ``c2-si`` (projectors, PP_CHI, so the variate is on) on its four k-points at a
    chunk of three: the chunk's basis rows are ``rows`` then ``nk + rows``
    (:meth:`~defuqumat.scf.driver.Calculation.at_rows`), and the last chunk is
    padded. Measured 4.3e-15 relative in the moments on ``si2`` (2026-12-01).
    """
    import copy

    from defuqumat.kpm.conductivity import run_kpm_conductivity

    calc, density, _, _ = _cell("c2-si")
    options = dict(directions=("x", "z"), n_moments=12, n_random=2, window=0.4,
                   delta_e=0.01, fermi_energy=0.0, memory_check="off")
    runs = {}
    for walk, batch in ((False, 1), (True, 3)):
        moved = copy.copy(calc)
        moved.k_batch = batch
        runs[walk] = run_kpm_conductivity(calc.system, calc.pseudos, density, calculation=moved,
                                          walk_k=walk, **options)
    scale = np.abs(runs[False].moments).max()
    assert np.abs(runs[True].moments - runs[False].moments).max() < 1e-12 * scale


# -- h2: the planar chain ---------------------------------------------------------------


def test_a_zero_spiral_is_the_plain_noncollinear_run():
    """V3: at ``q = 0`` the stochastic DOS at one seed, with and without the variate, is the plain run's.

    Weak by construction (at ``q = 0`` the two rows coincide, so no swap of them
    can show): a regression check of the variate and the splice, not of the
    spiral.
    """
    from defuqumat.kpm.dos import run_kpm_dos

    zero, density, _, _ = _cell("h2-q0")
    assert zero.spiral
    plain, _, _, _ = _cell("h2-plain")
    assert not plain.spiral
    # with the variate: its samples are the plain trace's plus the corrections
    a, b = (run_kpm_dos(c.system, c.pseudos, density, calculation=c, n_moments=16,
                        n_random=2, seed=3, fermi_energy=-0.3, control_variate=True)
            for c in (zero, plain))
    np.testing.assert_array_equal(a.samples, b.samples)
    a, b = (_kpm_pdos(c, density, spin_axis="z").moments for c in (zero, plain))
    np.testing.assert_array_equal(a, b)
    # an axis other than z on a noncollinear run that is not a spiral: not measured
    with pytest.raises(NotImplementedError, match="not a spin spiral is not measured"):
        _kpm_pdos(plain, density, spin_axis="local", axes=np.array([0.0, 0.0, 1.0]))


def test_a_spiral_with_dftu():
    """V16: with ``U H-1s 4.0`` the exact DOS moments are the dense spectrum of ``H`` with its Hubbard term.

    The arm: the Hubbard term taken out of the reference's matrix.
    """
    from defuqumat.kpm.dos import kpm_moments

    calc, density, h, ns = _cell("h2-u")
    assert h.hubbard is not None
    weights = np.asarray(calc.system.kpoints.weights)
    spectra = _dense(calc, h)
    low = min(e[0] for e, _ in spectra)
    high = max(e[-1] for e, _ in spectra)
    centre, half, n = 0.5 * (low + high), 0.51 * (high - low), 16
    got = kpm_moments((h,), weights, centre, half, n, trace="exact", k_batch=None)[0, 0]
    reference = _trace_reference(spectra, weights, centre, half, n)
    assert np.max(np.abs(got - reference)) < 1e-10 * reference[0]
    bare = _trace_reference(_dense(calc, h, minus=h.hubbard.matrix), weights, centre, half, n)
    assert np.max(np.abs(got - bare)) > 1e-3
    # the conductivity with a Hubbard U stays refused, as for every regime (K10)
    from defuqumat.kpm.conductivity import run_kpm_conductivity

    with pytest.raises(NotImplementedError, match="with a Hubbard U is not checked"):
        run_kpm_conductivity(calc.system, calc.pseudos, density, calculation=calc, ns=ns,
                             n_moments=8, n_random=1, fermi_energy=0.0,
                             control_variate=False)


# -- the zigzag chain: a spiral on its spin space group's wedge -------------------------


def test_a_spiral_wedge_refuses_the_projected_trace(no_recursion):
    """F12, D5: on a reduced spiral k-set the PDOS, LDOS and conductivity are refused, ``nosym`` named.

    Construction only. The wedge DOS (V5) has no fast test that can fail: a
    scalar trace on the wedge's weights with no new code in this phase, whose
    one identity takes 375 s (the slow S2).
    """
    import sys

    from defuqumat.kpm import conductivity, traces
    from defuqumat.system.kpoints import is_reduced

    sys.path.insert(0, str(ROOT / "unit"))
    from test_spiral_symmetry import ZIGZAG

    calc = _from_text(ZIGZAG.replace("ecutwfc = 25.0", "ecutwfc = 4.0"))
    assert calc.spiral and is_reduced(calc.system.kpoints)
    density = calc.starting_density()
    common = dict(calculation=calc, n_moments=8, fermi_energy=0.0)
    # with axes given, so the argument check of the local axis passes
    for call in (lambda: traces.run_kpm_pdos(calc.system, calc.pseudos, density,
                                             spin_axis="local", axes=[0.0, 0.0, 1.0],
                                             **common),
                 lambda: traces.run_kpm_pdos(calc.system, calc.pseudos, density,
                                             spin_axis="z", **common),
                 lambda: traces.run_kpm_ldos(calc.system, calc.pseudos, density,
                                             [(0.1, 0.2, 0.3)], **common),
                 lambda: conductivity.run_kpm_conductivity(
                     calc.system, calc.pseudos, density, calculation=calc, n_moments=8,
                     n_random=1, fermi_energy=0.0, control_variate=False)):
        with pytest.raises(NotImplementedError, match="need the whole grid.*nosym"):
            call()
    # its own spin-space-group wedge passed as kpoints= runs: the constructor checks it point
    # by point under symmetry, and the reduced-set refusal is for a nosym spiral only (the
    # third Fable read of P206: keyed on is_reduced alone it refused this, and the whole grid
    # it advised is refused by the constructor, so kpoints= could not run here at all)
    from defuqumat.kpm.dos import kpm_setup

    moved, hamiltonians, _ = kpm_setup(calc.system, calc.pseudos, density,
                                       kpoints=calc.system.kpoints, calculation=calc,
                                       trace="dos")
    assert moved.use_symmetry and moved.system.kpoints.nk == calc.system.kpoints.nk
    assert len(hamiltonians) == 1


# -- o2-us: the augmented spiral, refusals only -----------------------------------------


def test_an_augmented_spiral_is_told_about_two_spheres(monkeypatch, no_recursion):
    """D8: an ultrasoft spiral is refused for every trace by the two spheres of its overlap.

    Before ``symmetrized`` and before ``atomic_orbitals`` (patched to record a
    call), and not with the norm-conserving message of the overlap.
    """
    import defuqumat.kpm.overlap as overlap
    import defuqumat.projwfc.projections as projections
    from defuqumat.kpm import dos, traces

    calc, density, _, _ = _cell("o2-us")
    calls = []
    monkeypatch.setattr(projections, "atomic_orbitals", lambda *a, **k: calls.append(1))
    monkeypatch.setattr(overlap, "symmetrized", lambda *a, **k: calls.append(2))
    common = dict(calculation=calc, n_moments=8, fermi_energy=0.0)
    for call in (lambda: dos.run_kpm_dos(calc.system, calc.pseudos, density, n_random=1,
                                         control_variate=False, **common),
                 lambda: traces.run_kpm_pdos(calc.system, calc.pseudos, density,
                                             spin_axis="z", **common),
                 lambda: traces.run_kpm_pdos(calc.system, calc.pseudos, density,
                                             spin_axis="local", axes=[0.0, 0.0, 1.0],
                                             **common)):
        with pytest.raises(NotImplementedError, match="ultrasoft or PAW spin spiral") as error:
            call()
        assert "S^-1 H" not in str(error.value)
        assert "two spheres" in str(error.value) or "k + q/2 and k - q/2" in str(error.value)
    assert not calls
