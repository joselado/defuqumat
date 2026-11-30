"""The KPM traces of a run with ``lelfield`` carry the field's term ``H_E`` (P207).

``notes/incompat/kpm-lelfield.md`` is the plan and the record. Under ``lelfield``
the SCF's states are eigenstates of ``H + H_E``, with ``H_E = sum_n |a_n><u_n| +
|u_n><a_n|`` built from the occupied states on the strings, and ``kpm_setup``
attaches that term, rebuilt from ``result.wavefunctions``, to the fixed-density
Hamiltonians before any trace.

Two kinds of reference. Most tests run at the starting density with stand-in
states, the dense eigenvectors of ``H`` there, and compare with a hand-built
``H_E`` (:func:`_hand_term`: its own string neighbours, its own Miller matching,
its own overlaps, duals and ``fact``; it shares the states and nothing else with
``scf/berryfield.py``). With such states the exact DOS cannot read the sign or the
phase of the term at any order (plan section 2.2), so the sign and phase arms sit
on the PDOS and the LDOS. The F0 tests run one SCF through the ``Calculator`` and
compare with ``P H P + Q H Q``, which at the SCF's fixed point equals ``H + H_E``
and needs no code of ``berryfield.py`` at all: ``H`` the dense fixed-density matrix
without the term, ``P`` the projector on the SCF's occupied states.

Every identity has its arm on the reference side, the wrong rule, which must miss
by the stated factor. The cells are chosen for cost (a route identity holds at any
cutoff); the calculations sit behind ``lru_cache(maxsize=2)`` and the tests are
ordered by cell.
"""

from __future__ import annotations

import functools
import types
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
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
H2C = "h2-dimer-chain-lelfield.in"
N = 40
POINT = np.array([0.1, 0.2, 0.3])
#: The Si cube of the augmented tests: its cutoff and the moment count of its given vectors.
SI_ECUT, SI_N = 8, 16

TWO_STRINGS = """K_POINTS crystal
8
 0.0 0.0 0.00 1
 0.0 0.0 0.25 1
 0.0 0.0 0.50 1
 0.0 0.0 0.75 1
 0.5 0.5 0.00 {w}
 0.5 0.5 0.25 {w}
 0.5 0.5 0.50 {w}
 0.5 0.5 0.75 {w}
"""
ONE_STRING = """K_POINTS crystal
4
 0.0 0.0 0.00 1
 0.0 0.0 0.25 1
 0.0 0.0 0.50 1
 0.0 0.0 0.75 1
"""

#: The cells: the dimerized hydrogen chain of the plan (``nspin = 1``, one occupied band,
#: the field along the chain on one string of 4), its spinor and ``nspin = 2`` forms,
#: two strings, and no field. All but h2c at 6 Ry, for cost.
CHEAP = (("ecutwfc = 12.0", "ecutwfc = 6.0"),)
CELLS = {
    "h2c": (),
    "h2c-nc": CHEAP + (("nosym = .true.", "nosym = .true.\n    noncolin = .true.,"
                        " starting_magnetization(1) = 0.5, angle1(1) = 90.0"),),
    "h2c-s2": CHEAP + (("nosym = .true.", "nosym = .true.\n    nspin = 2, tot_magnetization = 0,"
                        " starting_magnetization(1) = 0.5"),),
    "h2c-two": CHEAP + ((ONE_STRING, TWO_STRINGS.format(w=1)),),
    "h2c-two-unequal": CHEAP + ((ONE_STRING, TWO_STRINGS.format(w=2)),),
    "h2c-zero": CHEAP + (("efield = 0.01", "efield = 0.0"),),
}


@pytest.fixture(autouse=True)
def _clear_compiled():
    yield
    jax.clear_caches()


def _text(swaps=()):
    text = (QE / H2C).read_text()
    for old, new in swaps:
        assert old in text, old
        text = text.replace(old, new)
    return text


def _from_text(text):
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Calculation(system, pseudos)


def _live(calc, ik):
    """The live block of a state at ``ik``, by hand from the basis' mask rows.

    A spin spiral's down component lives on row ``nk + ik`` (the sphere of ``k - q/2``).
    """
    mask = np.asarray(calc.basis.planewaves.mask)
    if getattr(calc, "spiral", False):
        return np.concatenate([mask[ik], mask[calc.system.kpoints.nk + ik]])
    return np.concatenate([mask[ik]] * int(calc.system.npol))


def _dense(calc, h, ik, extra=None):
    """``(e, v)`` of ``h.matrix(ik) + extra`` on the live block, ``v`` padded to ``ndim``."""
    live = _live(calc, ik)
    m = np.asarray(h.matrix(ik))
    if extra is not None:
        m = m + extra
    e, v = np.linalg.eigh(m[np.ix_(live, live)])
    full = np.zeros((h.ndim, v.shape[1]), complex)
    full[live] = v
    return e, full


@functools.lru_cache(maxsize=2)
def _cell(name):
    """``(calculation, density, hamiltonians, stand_in)`` at the starting density.

    The stand-in result holds the four lowest dense eigenvectors of each channel's
    ``H`` as a JAX array, ``(nchannel, nk, 4, ndim)``.
    """
    calc = _from_text(_text(CELLS[name]))
    density = calc.starting_density()
    hs = fixed_density_hamiltonians(calc, density)
    nk = calc.system.kpoints.nk
    states = np.zeros((len(hs), nk, 4, hs[0].ndim), complex)
    for s, h in enumerate(hs):
        for ik in range(nk):
            states[s, ik] = _dense(calc, h, ik)[1][:, :4].T
    return calc, density, hs, types.SimpleNamespace(wavefunctions=jnp.asarray(states))


def _hand_parts(calc, u, efield=None, up_rows_only=False):
    """``[(u_k, a_k)]``: ``H_E``'s two blocks at each k from states ``u`` ``(nk, nocc, ndim)``, numpy only.

    Written from ``h_epsi_her_set.f90``'s formulas with no code of
    ``scf/berryfield.py``: the neighbours from the crystal coordinates, the Miller
    matching from a dictionary on each row's indices, ``M``, its inverse, the duals
    ``e_m = sum_n |nb_n> (M^-1)_nm`` and ``a = fact (e- - e+)``. On a spin spiral each
    component is gathered on its own rows, ``ik`` and ``nk + ik``; ``up_rows_only``
    gathers both on the up rows, the I85 control.
    """
    system = calc.system
    cell = system.cell
    gdir, nppstr = system.berry_field[0], system.berry_field[1]
    efield = system.berry_field[2] if efield is None else efield
    kcrystal = np.asarray(system.kpoints.crystal(cell), dtype=float)
    nk = kcrystal.shape[0]
    npol = int(system.npol)
    indices = np.asarray(calc.basis.planewaves.indices)
    mask = np.asarray(calc.basis.planewaves.mask)
    miller = np.asarray(calc.basis.smooth.miller)
    npwx = indices.shape[1]
    tables = [{tuple(int(x) for x in miller[indices[row, ig]]): ig
               for ig in range(npwx) if mask[row, ig]} for row in range(indices.shape[0])]
    step = np.zeros(3)
    step[gdir] = 1.0 / nppstr

    def neighbour(ik, sign):
        target = kcrystal[ik] + sign * step
        for jk in range(nk):
            shift = target - kcrystal[jk]
            if np.allclose(shift, np.round(shift), atol=1e-6):
                return jk, np.round(shift).astype(int)
        raise AssertionError("no neighbour on the string")

    spiral = bool(getattr(calc, "spiral", False)) and not up_rows_only

    def row(ik, c):
        return ik + c * nk if spiral else ik

    def gathered(ik, jk, shift):
        out = np.zeros((u.shape[1], npol * npwx), dtype=complex)
        for c in range(npol):
            here, there = row(ik, c), row(jk, c)
            for ig in np.flatnonzero(mask[here]):
                jg = tables[there].get(tuple(int(x) for x in miller[indices[here, ig]] + shift))
                if jg is not None:
                    out[:, c * npwx + ig] = u[jk][:, c * npwx + jg]
        return out

    length = float(np.linalg.norm(np.asarray(cell.at)[gdir]))
    fact = -1j * efield * np.sqrt(2.0) * length * nppstr / (4.0 * np.pi)
    parts = []
    for ik in range(nk):
        plus, minus = gathered(ik, *neighbour(ik, +1)), gathered(ik, *neighbour(ik, -1))
        here = u[ik]
        e_plus = np.linalg.inv(here.conj() @ plus.T).T @ plus
        e_minus = np.linalg.inv(here.conj() @ minus.T).T @ minus
        parts.append((here, fact * (e_minus - e_plus)))
    return parts


def _matrix(here, a, phase=1.0):
    """``sum_n |a_n><u_n| + |u_n><a_n|`` with ``a -> phase a``."""
    a = phase * a
    return np.einsum("ng,nh->gh", a, here.conj()) + np.einsum("ng,nh->gh", here, a.conj())


def _hand_terms(calc, stand_in, spin=0, efield=None, phase=1.0, up_rows_only=False):
    nocc = calc.berry_field.occupied(spin)
    u = np.asarray(stand_in.wavefunctions)[spin, :, :nocc]
    return [_matrix(here, a, phase) for here, a in _hand_parts(calc, u, efield, up_rows_only)]


def _cheb(e, centre, half, n=N):
    x = (np.asarray(e) - centre) / half
    assert np.all(np.abs(x) < 1.0), (x.min(), x.max())
    return np.cos(np.arange(n)[None, :] * np.arccos(x)[:, None])


def _dos_moments(calc, h, terms, centre, half, n=N):
    weights = np.asarray(calc.system.kpoints.weights)
    return sum(w * _cheb(_dense(calc, h, ik, None if terms is None else terms[ik])[0],
                         centre, half, n).sum(axis=0)
               for ik, w in enumerate(weights))


def _amplitudes(calc, v, ik):
    """``(nb,)``: ``sum_spin |psi(r0)|^2`` of the padded states ``v`` ``(ndim, nb)`` at :data:`POINT`, from ``kplusg``."""
    cell = calc.system.cell
    kpg = np.asarray(calc.basis.planewaves.kplusg(calc.basis.smooth, calc.basis_kpoints,
                                                   cell))[ik]
    wave = np.exp(1j * kpg @ (POINT @ np.asarray(cell.at))) / np.sqrt(float(cell.volume))
    npwx = kpg.shape[0]
    return sum(np.abs(wave @ v[c * npwx:(c + 1) * npwx]) ** 2
               for c in range(int(calc.system.npol)))


def _projected_moments(calc, h, terms, orbitals, centre, half, n=N):
    """``(PDOS (natw, n), LDOS (n,))`` of ``h + terms`` from its dense states."""
    weights = np.asarray(calc.system.kpoints.weights)
    pdos, ldos = 0.0, 0.0
    for ik, w in enumerate(weights):
        e, v = _dense(calc, h, ik, None if terms is None else terms[ik])
        ch = _cheb(e, centre, half, n)
        if orbitals is not None:
            pdos = pdos + w * (np.abs(orbitals[ik].conj().T @ v) ** 2) @ ch
        ldos = ldos + w * _amplitudes(calc, v, ik) @ ch
    return pdos, ldos


def _gap(a, b):
    return float(np.abs(np.asarray(a) - np.asarray(b)).max())


def _exact_dos(calc, density, stand_in, n=N, **options):
    from defuqumat.kpm.dos import run_kpm_dos

    return run_kpm_dos(calc.system, calc.pseudos, density, calculation=calc, result=stand_in,
                       trace="exact", n_moments=n, control_variate=False, fermi_energy=0.0,
                       **options)


@pytest.fixture
def nothing_built(monkeypatch):
    """A refused call must move no calculation, build no Hamiltonian and run no recursion."""
    import defuqumat.kpm.bounds as bounds
    import defuqumat.kpm.dos as kdos
    import defuqumat.kpm.traces as ktraces
    import defuqumat.workflows.nscf as nscf

    def forbidden(*args, **kwargs):
        raise AssertionError("a refused call reached a build or a recursion")

    for module, name in ((nscf, "fixed_density_hamiltonians"), (kdos, "kpm_moments"),
                         (kdos, "chebyshev_moments"), (ktraces, "chebyshev_moments"),
                         (bounds, "spectral_interval"), (kdos, "spectral_interval")):
        monkeypatch.setattr(module, name, forbidden)
    monkeypatch.setattr(Calculation, "at_kpoints", forbidden)


# -- h2c: nspin = 1, one string ---------------------------------------------------------


def test_the_facade_hands_the_result_to_every_field_trace(monkeypatch):
    """F0e: ``get_kpm_dos``, ``get_kpm_pdos`` and ``get_kpm_ldos`` pass ``result=``; the conductivity and the unfolding do not.

    No SCF: the cached ground state is a stub holding the starting density and the
    stand-in states. With the entry points replaced by recorders the facade's
    arguments are read; restored, ``get_kpm_dos`` on the stub runs, and
    ``run_kpm_dos`` called as the facade calls it but without ``result`` is refused.
    """
    from defuqumat import Calculator
    from defuqumat.kpm import conductivity, dos, traces

    calc, density, _, stand_in = _cell("h2c")
    stub = types.SimpleNamespace(density=density, homo=0.0, fermi_energy=None,
                                 wavefunctions=stand_in.wavefunctions)
    stub.require_converged = lambda quantity: stub
    calculator = Calculator.from_text(_text(), pseudo_dir=str(PSEUDO))
    calculator._calculation = calc
    calculator._scf = stub
    assert calculator.calculation is calc
    seen = {}

    def recorder(module, name):
        original = getattr(module, name)

        @functools.wraps(original)
        def record(*args, **kwargs):
            seen[name] = kwargs
            return None

        monkeypatch.setattr(module, name, record)

    for module, name in ((dos, "run_kpm_dos"), (traces, "run_kpm_pdos"),
                         (traces, "run_kpm_ldos"), (traces, "run_kpm_unfolded"),
                         (conductivity, "run_kpm_conductivity")):
        recorder(module, name)
    calculator.get_kpm_dos()
    calculator.get_kpm_pdos()
    calculator.get_kpm_ldos([POINT])
    calculator.get_kpm_unfolded(np.asarray(calc.system.cell.at), [(0.0, 0.0, 0.0)])
    calculator.get_kpm_conductivity()
    for name in ("run_kpm_dos", "run_kpm_pdos", "run_kpm_ldos"):
        assert seen[name].get("result") is stub, name
    for name in ("run_kpm_unfolded", "run_kpm_conductivity"):
        assert seen[name].get("result") is None, name
    monkeypatch.undo()
    out = calculator.get_kpm_dos(trace="exact", n_moments=8, control_variate=False)
    assert out.samples.shape == (1, 1, 8)
    with pytest.raises(NotImplementedError, match="pass result=scf_result"):
        dos.run_kpm_dos(calc.system, calc.pseudos, density, calculation=calc, trace="exact",
                        n_moments=8, control_variate=False, fermi_energy=0.0)


def test_the_kpm_dos_carries_h_e():
    """F1, V1: the exact DOS moments with ``result=`` are those of ``H`` plus the hand-built ``H_E``.

    What this row holds: a term of the right size on the right k-points. It cannot
    read the sign or the phase of the term: the stand-in states span an invariant
    subspace of ``H``, so ``H - H_E`` and ``H + e^{i phi} H_E`` are unitarily similar
    to ``H + H_E`` (plan section 2.2). Its arm, the term dropped, is second order in
    the field: the ratio at twice the field is near 4 (3.908 measured).
    """
    calc, density, (h,), stand_in = _cell("h2c")
    out = _exact_dos(calc, density, stand_in)
    centre, half = out.centre, out.half_width
    reference = _dos_moments(calc, h, _hand_terms(calc, stand_in), centre, half)
    dropped = _dos_moments(calc, h, None, centre, half)
    double = _dos_moments(calc, h, _hand_terms(calc, stand_in, efield=0.02), centre, half)
    assert _gap(out.samples[0, 0], reference) < 1e-9  # 1.5e-12 of 366.5
    arm = _gap(dropped, reference)
    assert arm > 1e-3  # 1.07e-2, ratio 3.862 at twice the field
    assert 3.5 < _gap(dropped, double) / arm < 4.5


@pytest.mark.parametrize("name", ["h2c", "h2c-nc"])
def test_h_e_is_the_hand_built_term(name):
    """F2, V2: the attached ``berry.matrix(ik)`` against the hand-built ``H_E``, element by element."""
    from defuqumat.kpm.dos import kpm_setup

    calc, density, _, stand_in = _cell(name)
    _, (h,), _ = kpm_setup(calc.system, calc.pseudos, density, calculation=calc, trace="dos",
                           result=stand_in)
    assert h.berry is not None
    hand = _hand_terms(calc, stand_in)
    scale = max(np.abs(m).max() for m in hand)
    assert scale > 5e-3  # 9.2e-3 (h2c), 1.07e-2 (spinor): the no-term arm
    for ik, m in enumerate(hand):
        assert _gap(h.berry.matrix(ik), m) < 1e-12  # 7.8e-18, 9.3e-18 (spinor at 6 Ry)


def test_the_projected_and_local_traces_carry_h_e():
    """F3, V3, V4: the PDOS and the LDOS with ``result=`` against the dense states of ``H`` plus the hand-built ``H_E``.

    These traces read the term at first order, its sign and its phase: the three
    arms on the reference side are the term dropped, the other sign, and
    ``a -> i a``.
    """
    from defuqumat.kpm.traces import run_kpm_ldos, run_kpm_pdos
    from defuqumat.projwfc.projections import atomic_orbitals

    calc, density, (h,), stand_in = _cell("h2c")
    common = dict(calculation=calc, result=stand_in, n_moments=N, fermi_energy=0.0)
    pdos = run_kpm_pdos(calc.system, calc.pseudos, density, **common)
    ldos = run_kpm_ldos(calc.system, calc.pseudos, density, [POINT], **common)
    orbitals = np.asarray(atomic_orbitals(calc, "ortho-atomic"))
    terms = _hand_terms(calc, stand_in)
    arms = {"dropped": None, "other sign": [-t for t in terms],
            "a -> i a": _hand_terms(calc, stand_in, phase=1j)}
    for route, index, bound, floor in ((pdos, 0, 1e-11, 1e-2), (ldos, 1, 1e-11, 1e-4)):
        centre, half = route.centre, route.half_width
        reference = _projected_moments(calc, h, terms, orbitals, centre, half)[index]
        assert _gap(route.moments[0], reference) < bound  # 8.2e-15 of 2, 4.7e-15 of 1.43
        for label, wrong in arms.items():
            arm = _projected_moments(calc, h, wrong, orbitals, centre, half)[index]
            # PDOS 5.2e-2, 1.04e-1, 5.2e-2; LDOS 3.4e-4, 6.8e-4, 3.4e-4
            assert _gap(arm, reference) > floor, label


def test_a_direct_call_without_states_is_refused(nothing_built):
    """F6: ``result`` is needed under an active field, before any build; a result of another shape is not taken.

    ``kpm_setup`` fails closed by trace: the conductivity and the unfolding are refused
    by their own messages even with a result.
    """
    from defuqumat.kpm import dos, traces

    calc, density, _, stand_in = _cell("h2c")
    common = dict(calculation=calc, n_moments=8, fermi_energy=0.0)
    for call in (lambda: dos.run_kpm_dos(calc.system, calc.pseudos, density, trace="exact",
                                         control_variate=False, **common),
                 lambda: traces.run_kpm_pdos(calc.system, calc.pseudos, density, **common),
                 lambda: traces.run_kpm_ldos(calc.system, calc.pseudos, density, [POINT],
                                             **common),
                 lambda: dos.kpm_setup(calc.system, calc.pseudos, density, calculation=calc,
                                       trace="dos")):
        with pytest.raises(NotImplementedError, match="pass result=scf_result"):
            call()
    store = np.asarray(stand_in.wavefunctions)
    for wrong in (store[:, :3], store[:, :, :0], store[..., :-1],
                  np.concatenate([store, store])):
        with pytest.raises(ValueError, match="wavefunctions are"):
            dos.kpm_setup(calc.system, calc.pseudos, density, calculation=calc, trace="pdos",
                          result=types.SimpleNamespace(wavefunctions=jnp.asarray(wrong)))
    for trace, phrase in (("conductivity", "conductivity of a run with lelfield"),
                          ("unfolded", "unfolding of a run with lelfield")):
        with pytest.raises(NotImplementedError, match=phrase):
            dos.kpm_setup(calc.system, calc.pseudos, density, calculation=calc, trace=trace,
                          result=stand_in)


def test_another_k_set_a_moved_calculation_and_the_unfolding_are_refused(monkeypatch):
    """F7, V11: ``kpoints=``, the run's own list included, a calculation moved with ``at_kpoints``, the unfolding.

    The moved calculation has the same number of k-points, so the result's shape
    passes; what refuses it is the k-set recorded on the field setup
    (``BerryFieldSetup.kcrystal``), which ``at_kpoints`` keeps with the old strings.
    """
    from defuqumat.kpm import dos, traces
    from defuqumat.system.kpoints import KPoints, for_spin

    calc, density, _, stand_in = _cell("h2c")
    cell = calc.system.cell
    shifted = KPoints.from_crystal(np.asarray(calc.system.kpoints.crystal(cell))
                                   + [0.0, 0.0, 0.125], np.ones(4), cell)
    moved = calc.at_kpoints(for_spin(shifted, 1))
    assert moved.berry_field is calc.berry_field and moved.system.kpoints.nk == 4
    other = KPoints.automatic((1, 1, 3), (0, 0, 0), cell)
    common = dict(n_moments=8, fermi_energy=0.0, result=stand_in)
    import defuqumat.workflows.nscf as nscf

    def forbidden(*args, **kwargs):
        raise AssertionError("a refused call reached a build")

    monkeypatch.setattr(nscf, "fixed_density_hamiltonians", forbidden)
    monkeypatch.setattr(Calculation, "at_kpoints", forbidden)
    monkeypatch.setattr(Calculation, "__init__", forbidden)
    for kpoints in (other, calc.system.kpoints):
        for given in (calc, None):
            with pytest.raises(NotImplementedError, match="k-points of the SCF only"):
                dos.run_kpm_dos(calc.system, calc.pseudos, density, kpoints=kpoints,
                                calculation=given, trace="exact", control_variate=False,
                                **common)
            with pytest.raises(NotImplementedError, match="k-points of the SCF only"):
                dos.kpm_setup(calc.system, calc.pseudos, density, kpoints=kpoints,
                              calculation=given, trace="dos", result=stand_in)
    with pytest.raises(NotImplementedError, match="k-points of the SCF only"):
        dos.run_kpm_dos(calc.system, calc.pseudos, density, calculation=moved, trace="exact",
                        control_variate=False, **common)
    with pytest.raises(NotImplementedError, match="k-points of the SCF only"):
        traces.run_kpm_pdos(calc.system, calc.pseudos, density, calculation=moved, **common)
    with pytest.raises(NotImplementedError, match="unfolding of a run with lelfield"):
        traces.run_kpm_unfolded(calc.system, calc.pseudos, density, np.asarray(cell.at),
                                [(0.0, 0.0, 0.0)], calculation=calc, n_moments=8)


def test_the_conductivity_refuses_a_field_at_its_door(nothing_built):
    """F8: the conductivity's own message, with no ``result``, on one string, on two, and on two of unequal weights.

    Not "pass result=" (the facade's ``get_kpm_conductivity`` has none to pass), not
    "pass the whole grid" (a field run's two strings are not a whole grid), and not
    the unequal weights of the per-orbital traces: the refusal is at the door.
    """
    from defuqumat.kpm.conductivity import run_kpm_conductivity

    for name in ("h2c", "h2c-two", "h2c-two-unequal"):
        calc, density, _, _ = _cell(name)
        with pytest.raises(NotImplementedError,
                           match="conductivity of a run with lelfield") as caught:
            run_kpm_conductivity(calc.system, calc.pseudos, density, calculation=calc,
                                 n_moments=8, n_random=1, fermi_energy=0.0,
                                 control_variate=False)
        message = str(caught.value)
        assert "result=" not in message and "whole grid" not in message
        assert "unequal weights" not in message


# -- h2c-nc: the magnetized spinor ------------------------------------------------------


def test_kpoints_with_the_spin_trace_is_refused_at_the_door(nothing_built):
    """F4, V5: ``spin_resolved`` against ``<psi_n|sigma|psi_n>`` of the dense states of ``H`` plus the hand-built ``H_E``.

    The refusal of ``kpoints=`` with ``spin_resolved=True`` is at the door of
    ``run_kpm_dos``: the spin route moves the calculation itself and hands
    ``kpm_setup`` no k-set.
    """
    from defuqumat.kpm.dos import run_kpm_dos
    from defuqumat.system.kpoints import KPoints

    calc, density, (h,), stand_in = _cell("h2c-nc")
    other = KPoints.automatic((1, 1, 3), (0, 0, 0), calc.system.cell)
    with pytest.raises(NotImplementedError, match="k-points of the SCF only"):
        run_kpm_dos(calc.system, calc.pseudos, density, calculation=calc, kpoints=other,
                    spin_resolved=True, result=stand_in, n_moments=8, n_random=1,
                    control_variate=False)


def test_the_spin_dos_of_a_spinor_carries_h_e():
    """F4, V5: the exact ``spin_resolved`` moments against the dense states of ``H`` plus the hand-built ``H_E``."""
    calc, density, (h,), stand_in = _cell("h2c-nc")
    n = 16
    out = _exact_dos(calc, density, stand_in, n=n, spin_resolved=True)
    npwx = int(calc.basis.planewaves.npwx)
    weights = np.asarray(calc.system.kpoints.weights)
    sigma = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]),
             np.array([[1, 0], [0, -1]])]

    def spin_moments(terms):
        total = np.zeros((3, n))
        for ik, w in enumerate(weights):
            e, v = _dense(calc, h, ik, None if terms is None else terms[ik])
            up, dn = v[:npwx], v[npwx:]
            ch = _cheb(e, out.centre, out.half_width, n)
            for i, s in enumerate(sigma):
                spin = (s[0, 0] * np.sum(up.conj() * up, 0) + s[0, 1] * np.sum(up.conj() * dn, 0)
                        + s[1, 0] * np.sum(dn.conj() * up, 0)
                        + s[1, 1] * np.sum(dn.conj() * dn, 0)).real
                total[i] += w * spin @ ch
        return total

    reference = spin_moments(_hand_terms(calc, stand_in))
    assert _gap(out.spin_moments, reference) < 1e-10  # 9.1e-14 of 3.9 (6 Ry, N = 16)
    assert _gap(spin_moments(None), reference) > 1e-3  # 4.4e-3


# -- h2c-s2: nspin = 2, equal channels ----------------------------------------------


def test_each_channel_takes_its_own_term():
    """F5, V6: one term per channel, from that channel's states; the arm exchanges the two terms."""
    calc, density, hs, stand_in = _cell("h2c-s2")
    states = np.asarray(stand_in.wavefunctions)
    assert _gap(states[0, :, :1], states[1, :, :1]) > 1e-3  # the channels differ
    out = _exact_dos(calc, density, stand_in)
    terms = [_hand_terms(calc, stand_in, s) for s in range(2)]
    for s, h in enumerate(hs):
        reference = _dos_moments(calc, h, terms[s], out.centre, out.half_width)
        exchanged = _dos_moments(calc, h, terms[1 - s], out.centre, out.half_width)
        assert _gap(out.samples[s, 0], reference) < 1e-9  # 9.9e-14, 1.4e-13 of 60.25 (6 Ry)
        assert _gap(exchanged, reference) > 1e-4  # 4.5e-4, 4.8e-4


@pytest.mark.parametrize("store", ["numpy", "jax"])
def test_a_host_store_gives_the_same_term(store):
    """F13, V13: a numpy store (what a streamed SCF returns) takes ``host_term``, a JAX one ``term``.

    Both attach the hand-built ``H_E``, each channel its own (``nspin = 2``, so a host
    branch that hands every channel the first one's term dies here). The DOS of the
    host store meets the dense reference as F5 does for the JAX store.
    """
    from defuqumat.kpm.dos import kpm_setup

    as_store = np.asarray if store == "numpy" else jnp.asarray
    calc, density, hs, stand_in = _cell("h2c-s2")
    given = types.SimpleNamespace(wavefunctions=as_store(np.asarray(stand_in.wavefunctions)))
    _, attached, _ = kpm_setup(calc.system, calc.pseudos, density, calculation=calc,
                               trace="dos", result=given)
    assert len(attached) == len(hs) == 2
    for spin, h in enumerate(attached):
        assert h.berry.rows is None
        for ik, m in enumerate(_hand_terms(calc, stand_in, spin)):
            assert _gap(h.berry.matrix(ik), m) < 1e-12, (spin, ik)
    if store == "numpy":
        out = _exact_dos(calc, density, given)
        for spin, h in enumerate(hs):
            reference = _dos_moments(calc, h, _hand_terms(calc, stand_in, spin), out.centre,
                                     out.half_width)
            assert _gap(out.samples[spin, 0], reference) < 1e-9


# -- h2c-two: two strings, not a whole grid -------------------------------------------


def test_a_field_run_traces_its_own_strings():
    """F14, V15: two strings at ``(0, 0)`` and ``(1/2, 1/2)`` are not a whole grid, and a field run traces them as they are.

    The PDOS and the LDOS meet the dense states of ``H`` plus the hand-built ``H_E``
    on the same k-points. The same list with unequal weights is refused by name for
    the per-orbital and per-point traces, and the DOS runs on both.
    """
    from defuqumat.kpm.traces import run_kpm_ldos, run_kpm_pdos
    from defuqumat.projwfc.projections import atomic_orbitals
    from defuqumat.system.kpoints import covers_a_whole_grid

    calc, density, (h,), stand_in = _cell("h2c-two")
    assert not covers_a_whole_grid(calc.system.kpoints, calc.system.cell)
    common = dict(calculation=calc, result=stand_in, n_moments=N, fermi_energy=0.0)
    pdos = run_kpm_pdos(calc.system, calc.pseudos, density, **common)
    ldos = run_kpm_ldos(calc.system, calc.pseudos, density, [POINT], **common)
    orbitals = np.asarray(atomic_orbitals(calc, "ortho-atomic"))
    terms = _hand_terms(calc, stand_in)
    for route, index, floor in ((pdos, 0, 1e-2), (ldos, 1, 1e-4)):
        reference = _projected_moments(calc, h, terms, orbitals, route.centre,
                                       route.half_width)[index]
        dropped = _projected_moments(calc, h, None, orbitals, route.centre,
                                     route.half_width)[index]
        # PDOS 8.0e-15 of 2, dropped 5.5e-2; LDOS 7.3e-16 of 0.50, dropped 5.2e-4 (6 Ry)
        assert _gap(route.moments[0], reference) < 1e-11
        assert _gap(dropped, reference) > floor
    _exact_dos(calc, density, stand_in, n=8)


def test_strings_of_unequal_weights_are_refused_for_a_per_orbital_trace():
    """F14: the two strings with unequal weights: the PDOS and the LDOS refuse by name, the DOS runs."""
    from defuqumat.kpm.traces import run_kpm_ldos, run_kpm_pdos

    calc, density, _, stand_in = _cell("h2c-two-unequal")
    common = dict(calculation=calc, result=stand_in, n_moments=8, fermi_energy=0.0)
    with pytest.raises(NotImplementedError, match="unequal weights"):
        run_kpm_pdos(calc.system, calc.pseudos, density, **common)
    with pytest.raises(NotImplementedError, match="unequal weights"):
        run_kpm_ldos(calc.system, calc.pseudos, density, [POINT], **common)
    _exact_dos(calc, density, stand_in, n=8)


# -- h2c-zero: lelfield with efield = 0 -----------------------------------------------


def test_with_no_field_nothing_is_needed_and_kpoints_runs():
    """F6, F7: with ``efield = 0`` the run needs no ``result``, attaches no term and takes ``kpoints=``."""
    from defuqumat.kpm.dos import kpm_setup, run_kpm_dos
    from defuqumat.system.kpoints import KPoints

    calc, density, _, _ = _cell("h2c-zero")
    assert calc.berry_field is not None and not calc.berry_field.active
    _, (h,), _ = kpm_setup(calc.system, calc.pseudos, density, calculation=calc, trace="dos")
    assert h.berry is None
    other = KPoints.automatic((1, 1, 3), (0, 0, 0), calc.system.cell)
    out = run_kpm_dos(calc.system, calc.pseudos, density, calculation=calc, kpoints=other,
                      trace="exact", n_moments=8, control_variate=False, fermi_energy=0.0)
    assert out.samples.shape == (1, 1, 8)


# -- si1: one Si atom in a cube, ultrasoft and PAW, nspin = 1 -------------------------
# F9 is in tests/regression/test_kpm_lelfield.py (7.5 s and 8.9 s); F10 stays here.

SI_CUBE = """
 &control
    calculation='scf', lelfield=.true., gdir=3, nppstr=3, nberrycyc=2
 /
 &system
    ibrav=1, celldm(1)=10.0, nat=1, ntyp=1, ecutwfc={ecut}, nbnd=6
 /
 &electrons
    efield=0.002
 /
ATOMIC_SPECIES
Si 28.0 {dataset}
ATOMIC_POSITIONS bohr
Si 0.3 -0.2 0.7
K_POINTS crystal
3
0.0 0.0 0.0 1
0.0 0.0 0.3333333333333333 1
0.0 0.0 0.6666666666666666 1
"""
SI_DATASETS = {"us": "Si.pbe-n-rrkjus_psl.0.1.UPF", "paw": "Si.pbe-n-kjpaw_psl.0.1.UPF"}


@functools.lru_cache(maxsize=2)
def _si_cube(kind):
    """``(calculation, density, becsum, H, stand_in, [(e, x)] with, [(e, x)] without)``.

    The stand-in states are the six lowest generalised eigenvectors of ``(H, S)`` at the
    starting density, ``S``-orthonormal. ``H_E`` there holds ``S u`` (``h_epsi_her_apply``'s
    ``evct``), and there is no hand-built term on an augmented dataset, so the reference
    ``eigh(H + H_E, S)`` shares ``S u`` and ``a`` with the route and holds the wrapper and
    the order only (plan section 6).
    """
    import scipy.linalg

    calc = _from_text(SI_CUBE.format(ecut=SI_ECUT, dataset=SI_DATASETS[kind]))
    density = calc.starting_density()
    becsum = calc.starting_becsum() if calc.is_paw else ()
    (h,) = fixed_density_hamiltonians(calc, density, becsum=becsum)
    nk = calc.system.kpoints.nk
    blocks = []
    for ik in range(nk):
        live = _live(calc, ik)
        blocks.append((live, np.asarray(h.matrix(ik))[np.ix_(live, live)],
                       np.asarray(h.overlap_matrix(ik))[np.ix_(live, live)]))
    states = np.zeros((1, nk, 6, h.ndim), complex)
    for ik, (live, m, s) in enumerate(blocks):
        states[0, ik][:, live] = scipy.linalg.eigh(m, s)[1][:, :6].T
    stand_in = types.SimpleNamespace(wavefunctions=jnp.asarray(states))
    term = calc.berry_field.term(stand_in.wavefunctions, 0, calc)

    def spectra(with_term):
        out = []
        for ik, (live, m, s) in enumerate(blocks):
            t = np.asarray(term.matrix(ik))[np.ix_(live, live)] if with_term else 0.0
            e, x = scipy.linalg.eigh(m + t, s)
            full = np.zeros((h.ndim, x.shape[1]), complex)
            full[live] = x
            out.append((e, full))
        return out

    return calc, density, becsum, h, stand_in, spectra(True), spectra(False)


def _si_pdos_reference(calc, spectra, centre, half, n):
    """``sum_k w_k |<chi|x_n>|^2 T_n(e_n)``, ``chi = atomic_orbitals`` (``S phi``), ``x_n`` ``S``-normalised (P204)."""
    from defuqumat.projwfc.projections import atomic_orbitals

    chi = np.asarray(atomic_orbitals(calc, "ortho-atomic"))
    weights = np.asarray(calc.system.kpoints.weights)
    return sum(w * (np.abs(chi[ik].conj().T @ x) ** 2) @ _cheb(e, centre, half, n)
               for ik, ((e, x), w) in enumerate(zip(spectra, weights)))


def test_the_fold_stays_off_with_h_e(monkeypatch):
    """F10: ``symmetrized(fold=True)`` of ``H + H_E`` is the unfolded apply, and that is load-bearing.

    The folded apply is ``K + V_loc + B D B^dagger`` and nothing else, so with the fold
    forced on the term drops out exactly: its given-vector moments are those of the term
    dropped (3.0e-14) and miss the reference by 3.4e-3 at 8 Ry and N = 16, where the
    unfolded route meets it to 1.5e-14 (``exec_numbers.log``).
    """
    import defuqumat.kpm.overlap as kov
    from defuqumat.kpm.bounds import spectral_interval
    from defuqumat.kpm.dos import kpm_setup
    from defuqumat.kpm.traces import _given_moments
    from defuqumat.projwfc.projections import atomic_orbitals

    calc, density, becsum, h, stand_in, with_term, without = _si_cube("us")
    _, (attached,), _ = kpm_setup(calc.system, calc.pseudos, density, becsum=becsum,
                                  calculation=calc, trace="pdos", result=stand_in,
                                  symmetrize=True)
    (bare,) = kov.symmetrized((h,), fold=True)
    (wrapped,) = kov.symmetrized((attached.hamiltonian,), fold=True)
    assert bare.is_folded and not wrapped.is_folded and not attached.is_folded
    monkeypatch.setattr(kov, "_foldable", lambda hamiltonian: True)
    (forced,) = kov.symmetrized((attached.hamiltonian,), fold=True)
    assert forced.is_folded
    centre, half, _ = spectral_interval((wrapped,), k_batch=None)
    half = 1.05 * half
    orbitals = jnp.swapaxes(atomic_orbitals(calc, "ortho-atomic"), 1, 2)
    starts = kov.half_inverse_vectors(wrapped, orbitals, k_batch=None)
    weights = np.asarray(calc.system.kpoints.weights)
    route = _given_moments((wrapped,), starts, centre, half, SI_N, weights, None)[0]
    folded = _given_moments((forced,), starts, centre, half, SI_N, weights, None)[0]
    reference = _si_pdos_reference(calc, with_term, centre, half, SI_N)
    dropped = _si_pdos_reference(calc, without, centre, half, SI_N)
    assert _gap(route, reference) < 1e-10
    assert _gap(folded, dropped) < 1e-10  # the fold drops H_E exactly
    assert _gap(folded, reference) > 1e-3


# -- se1: trigonal selenium with spin-orbit coupling, one string -----------------------
# F12 is in tests/regression/test_kpm_lelfield.py (8.7 s); the cell is built here.


@functools.lru_cache(maxsize=1)
def _selenium():
    """``(calculation, density, H, stand_in)``: ``se-trigonal-soc-lelfield.in`` on its first string, at 6 Ry.

    A norm-conserving fully relativistic spinor with no magnetization, the one
    spin-orbit regime ``lelfield`` admits; 18 occupied spinor bands. The stand-in holds the
    20 lowest dense eigenvectors of ``H``.
    """
    text = (QE / "se-trigonal-soc-lelfield.in").read_text()
    assert "ecutwfc = 20.0" in text
    text = text.replace("ecutwfc = 20.0", "ecutwfc = 6.0")
    text = text[:text.index("K_POINTS crystal")] + ONE_STRING
    calc = _from_text(text)
    density = calc.starting_density()
    (h,) = fixed_density_hamiltonians(calc, density)
    nk = calc.system.kpoints.nk
    states = np.zeros((1, nk, 20, h.ndim), complex)
    for ik in range(nk):
        states[0, ik] = _dense(calc, h, ik)[1][:, :20].T
    return calc, density, h, types.SimpleNamespace(wavefunctions=jnp.asarray(states))


# -- c2: the conical spin spiral with the field along q -------------------------------


def test_a_spiral_with_lelfield():
    """F11, V2, V3: the conical spiral ``c2`` of P206 with ``efield_cart(3) = 0.01`` along ``q``.

    One string of 4 along ``z``, ``dk = b3/4 = q``, at the starting density with
    stand-in states. The attached term is the hand-built one, whose gather puts each
    spinor component on its own rows (``ik`` and ``nk + ik``); the I85 control, both
    components on the up rows, misses the matrix by 1.1e-1 (``probe_extra-c2field.log``).
    The PDOS along ``z`` and along two given axes meets the dense states of ``H`` plus the
    hand-built term, with the term dropped as the arm (3.3e-1 and 3.1e-1). Not the spiral
    of I85 (``hsp``), whose PDOS arm is second order (plan section 2.2).
    """
    from defuqumat.kpm.dos import kpm_setup
    from defuqumat.kpm.traces import axis_start_vectors, run_kpm_pdos
    from defuqumat.projwfc.projections import atomic_orbitals, calculation_channels
    from defuqumat.workflows.pdos import laboratory_to_turned

    text = (QE / "h2-chain-spiral-cone.in").read_text()
    for old, new in (("calculation = 'scf'", "calculation = 'scf'\n    lelfield = .true."),
                     ("mixing_beta = 0.3", "mixing_beta = 0.3\n    efield_cart(3) = 0.01"),
                     ("occupations = 'smearing', smearing = 'gaussian', degauss = 0.10",
                      "occupations = 'fixed'"), ("    nbnd = 8\n", "")):
        assert old in text, old
        text = text.replace(old, new)
    calc = _from_text(text)
    assert calc.spiral and calc.berry_field.active
    density = calc.starting_density()
    (h,) = fixed_density_hamiltonians(calc, density)
    nk = calc.system.kpoints.nk
    states = np.zeros((1, nk, 4, h.ndim), complex)
    for ik in range(nk):
        states[0, ik] = _dense(calc, h, ik)[1][:, :4].T
    stand_in = types.SimpleNamespace(wavefunctions=jnp.asarray(states))
    _, (attached,), _ = kpm_setup(calc.system, calc.pseudos, density, calculation=calc,
                                  trace="dos", result=stand_in)
    terms = _hand_terms(calc, stand_in)
    control = _hand_terms(calc, stand_in, up_rows_only=True)
    for ik in range(nk):
        assert _gap(attached.berry.matrix(ik), terms[ik]) < 1e-12  # 3.0e-17 of 6.4e-2
    assert max(_gap(attached.berry.matrix(ik), control[ik]) for ik in range(nk)) > 1e-2
    axes = np.array([[1.0, 0.0, 0.0], [0.3, 0.8, -0.52]])
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    orbitals = jnp.swapaxes(atomic_orbitals(calc), 1, 2)  # (nk, r, ndim)
    channels = calculation_channels(calc)
    common = dict(calculation=calc, result=stand_in, n_moments=N, fermi_energy=0.0)
    for label, options in (("z", dict(spin_axis="z")),
                           ("axes", dict(spin_axis="local", axes=axes))):
        pdos = run_kpm_pdos(calc.system, calc.pseudos, density, **options, **common)
        if label == "z":
            starts, route = orbitals, pdos.moments[0]
        else:
            starts, _ = axis_start_vectors(calc, orbitals, channels,
                                           laboratory_to_turned(axes, calc))
            route = pdos.moments.reshape(-1, N)
        vectors = np.swapaxes(np.asarray(starts), 1, 2)  # (nk, ndim, r)
        reference = _projected_moments(calc, h, terms, vectors, pdos.centre,
                                       pdos.half_width)[0]
        dropped = _projected_moments(calc, h, None, vectors, pdos.centre, pdos.half_width)[0]
        assert _gap(route, reference) < 1e-11, label  # 6.8e-15, 5.6e-15 of 1
        assert _gap(dropped, reference) > 1e-1, label  # 3.3e-1, 3.1e-1
    # the DOS and the LDOS run too; the point vector is P206's, on each component's row
    from defuqumat.kpm.traces import point_vectors, run_kpm_ldos

    dos = _exact_dos(calc, density, stand_in, n=16)
    reference = _dos_moments(calc, h, terms, dos.centre, dos.half_width, 16)
    assert _gap(dos.samples[0, 0], reference) < 1e-9
    assert _gap(_dos_moments(calc, h, None, dos.centre, dos.half_width, 16), reference) > 1e-4
    ldos = run_kpm_ldos(calc.system, calc.pseudos, density, [POINT], **common)
    cell = calc.system.cell
    vectors = np.swapaxes(np.asarray(point_vectors(
        h, np.asarray(calc.basis_kpoints.crystal(cell)), [POINT], float(cell.volume))), 1, 2)
    reference = _projected_moments(calc, h, terms, vectors, ldos.centre, ldos.half_width)[0]
    dropped = _projected_moments(calc, h, None, vectors, ldos.centre, ldos.half_width)[0]
    route = ldos.moments[0]
    reference, dropped = reference[:1] + reference[1:], dropped[:1] + dropped[1:]
    assert _gap(route, reference) < 1e-11
    assert _gap(dropped, reference) > 1e3 * _gap(route, reference)


# -- the SCF through the Calculator ---------------------------------------------------


@pytest.fixture(scope="module")
def at_the_scf():
    """h2c at its SCF, ``conv_thr = 1e-8``, and the reference ``P H P + Q H Q`` built from it.

    ``H`` is the dense fixed-density matrix at the SCF's density with no
    ``h.berry``, and ``P`` the projector on the occupied rows of
    ``result.wavefunctions``: no code of ``scf/berryfield.py``. The bounds of F0a
    to F0d are tied to this ``conv_thr``.
    """
    from defuqumat import Calculator

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calculator = Calculator.from_text(_text(), pseudo_dir=str(PSEUDO), conv_thr=1e-8)
        result = calculator.get_scf()
    calc = calculator.calculation
    (h,) = fixed_density_hamiltonians(calc, result.density)
    nocc = calc.berry_field.occupied()
    states = np.asarray(result.wavefunctions)
    blocks = {}
    for ik in range(calc.system.kpoints.nk):
        live = _live(calc, ik)
        m = np.asarray(h.matrix(ik))[np.ix_(live, live)]
        psi = states[0, ik, :nocc][:, live].T
        p = psi @ psi.conj().T
        q = np.eye(p.shape[0]) - p
        coupling = q @ m @ p + p @ m @ q
        blocks[ik] = (live, m, coupling)
    return calculator, result, calc, h, blocks


def _scf_spectra(calc, h, blocks, kind):
    """Per k: ``(e, v padded)`` of ``P H P + Q H Q`` (``"fixed point"``), ``H`` or ``H + (Q H P + P H Q)``."""
    out = []
    for ik in range(calc.system.kpoints.nk):
        live, m, coupling = blocks[ik]
        matrix = {"fixed point": m - coupling, "no term": m, "other sign": m + coupling}[kind]
        e, v = np.linalg.eigh(matrix)
        full = np.zeros((h.ndim, v.shape[1]), complex)
        full[live] = v
        out.append((e, full))
    return out


KINDS = ("fixed point", "no term", "other sign")


def test_the_facade_traces_the_scf_operator(at_the_scf):
    """F0a, V12: ``get_kpm_dos`` at the SCF against the dense ``P H P + Q H Q``.

    At the SCF ``H`` is not block diagonal in the occupied manifold, so here the DOS
    reads the other sign of the term (6.0e-2), where on stand-in states it cannot.
    """
    calculator, _, calc, h, blocks = at_the_scf
    out = calculator.get_kpm_dos(trace="exact", n_moments=N, control_variate=False)
    weights = np.asarray(calc.system.kpoints.weights)
    moments = {kind: sum(w * _cheb(e, out.centre, out.half_width).sum(axis=0)
                         for (e, _), w in zip(_scf_spectra(calc, h, blocks, kind), weights))
               for kind in KINDS}
    reference = moments["fixed point"]
    assert _gap(out.samples[0, 0], reference) < 2e-8  # 1.6e-9 of 366.5 at conv_thr 1e-8
    assert _gap(moments["no term"], reference) > 5e-3  # 1.5e-2
    assert _gap(moments["other sign"], reference) > 2e-2  # 6.0e-2


def test_the_attached_term_is_the_scf_fixed_point(at_the_scf):
    """F0b, V12: the attached ``berry.matrix(ik)`` is ``-(Q H P + P H Q)`` at the SCF."""
    from defuqumat.kpm.dos import kpm_setup

    calculator, result, calc, h, blocks = at_the_scf
    _, (attached,), _ = kpm_setup(calc.system, calc.pseudos, result.density, calculation=calc,
                                  trace="dos", result=result)
    scale = 0.0
    for ik, (live, _, coupling) in blocks.items():
        term = np.asarray(attached.berry.matrix(ik))[np.ix_(live, live)]
        scale = max(scale, float(np.abs(term).max()))
        assert _gap(term, -coupling) < 5e-5  # 7.5e-6 at conv_thr 1e-8
    assert scale > 5e-3  # 1.07e-2 over the k-points: the no-term arm


def test_the_facade_projected_and_local_traces_at_the_scf(at_the_scf):
    """F0c, V12: ``get_kpm_pdos`` and ``get_kpm_ldos`` at the SCF against ``P H P + Q H Q``."""
    from defuqumat.projwfc.projections import atomic_orbitals

    calculator, _, calc, h, blocks = at_the_scf
    orbitals = np.asarray(atomic_orbitals(calc, "ortho-atomic"))
    weights = np.asarray(calc.system.kpoints.weights)
    pdos = calculator.get_kpm_pdos(n_moments=N)
    ldos = calculator.get_kpm_ldos([POINT], n_moments=N)

    def projected(kind, route):
        p, l = 0.0, 0.0
        for ik, ((e, v), w) in enumerate(zip(_scf_spectra(calc, h, blocks, kind), weights)):
            ch = _cheb(e, route.centre, route.half_width)
            p = p + w * (np.abs(orbitals[ik].conj().T @ v) ** 2) @ ch
            l = l + w * _amplitudes(calc, v, ik) @ ch
        return p, l

    # bound, no-term arm, other-sign arm (measured 8.8e-6, 6.4e-2, 1.26e-1 for the PDOS
    # of 2 and 1.5e-7, 4.3e-4, 8.6e-4 for the LDOS of 1.43, at conv_thr 1e-8)
    for route, index, bound, dropped, flipped in ((pdos, 0, 5e-5, 2e-2, 5e-2),
                                                  (ldos, 1, 1e-6, 1e-4, 3e-4)):
        reference = projected("fixed point", route)[index]
        assert _gap(route.moments[0], reference) < bound
        assert _gap(projected("no term", route)[index], reference) > dropped
        assert _gap(projected("other sign", route)[index], reference) > flipped


def test_the_kpm_charges_are_the_loewdin_charges_under_the_field(at_the_scf, monkeypatch):
    """F0d, V8: the KPM charge of each orbital below the gap is its Löwdin charge from ``get_pdos()``.

    ``get_pdos()`` projects the SCF's own states and diagonalises nothing, so this
    reference shares no ``matrix``, no dense solve and no ``berryfield.py`` with the
    route. Without ``H_E`` the field-induced charge transfer has the wrong sign.
    """
    import defuqumat.kpm.dos as kdos

    calculator, result, _, _, _ = at_the_scf
    e = np.asarray(result.eigenvalues)
    mid = 0.5 * (e[:, 0].max() + e[:, 1].min())
    lowdin = np.asarray(calculator.get_pdos().charges.charges)[:, 0]
    charges = np.asarray(calculator.get_kpm_pdos(n_moments=1024).charges_at(mid))[0]
    monkeypatch.setattr(kdos, "with_berry_terms", lambda calc, hamiltonians, result: hamiltonians)
    bare = np.asarray(calculator.get_kpm_pdos(n_moments=1024).charges_at(mid))[0]
    assert _gap(charges, lowdin) < 5e-5  # 6.9e-6, the SCF's floor at conv_thr 1e-8
    assert _gap(bare, lowdin) > 1e-2  # 4.5e-2
    split = lowdin[0] - lowdin[1]
    assert abs(split) > 5e-2  # 7.53e-2
    assert np.sign(charges[0] - charges[1]) == np.sign(split)
    assert np.sign(bare[0] - bare[1]) == -np.sign(split)  # -1.47e-2: the wrong sign
