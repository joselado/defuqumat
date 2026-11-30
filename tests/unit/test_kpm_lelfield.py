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
    """The live block of a state at ``ik``, by hand from the basis' mask rows."""
    mask = np.asarray(calc.basis.planewaves.mask)[ik]
    return np.concatenate([mask] * int(calc.system.npol))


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


def _hand_parts(calc, u, efield=None):
    """``[(u_k, a_k)]``: ``H_E``'s two blocks at each k from states ``u`` ``(nk, nocc, ndim)``, numpy only.

    Written from ``h_epsi_her_set.f90``'s formulas with no code of
    ``scf/berryfield.py``: the neighbours from the crystal coordinates, the Miller
    matching from a dictionary on each row's indices, ``M``, its inverse, the duals
    ``e_m = sum_n |nb_n> (M^-1)_nm`` and ``a = fact (e- - e+)``.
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

    def gathered(ik, jk, shift):
        out = np.zeros((u.shape[1], npol * npwx), dtype=complex)
        for c in range(npol):
            for ig in np.flatnonzero(mask[ik]):
                jg = tables[jk].get(tuple(int(x) for x in miller[indices[ik, ig]] + shift))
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


def _hand_terms(calc, stand_in, spin=0, efield=None, phase=1.0):
    nocc = calc.berry_field.occupied(spin)
    u = np.asarray(stand_in.wavefunctions)[spin, :, :nocc]
    return [_matrix(here, a, phase) for here, a in _hand_parts(calc, u, efield)]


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
    assert _gap(out.samples[0, 0], reference) < 1e-9  # 8.5e-13 of 366.5
    arm = _gap(dropped, reference)
    assert arm > 1e-3  # 1.0e-2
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
    assert scale > 5e-3  # 9.2e-3 (h2c), 9.3e-3 (spinor): the no-term arm
    for ik, m in enumerate(hand):
        assert _gap(h.berry.matrix(ik), m) < 1e-12  # 7.8e-18, 1.1e-17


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
        assert _gap(route.moments[0], reference) < bound  # 1.5e-14 of 2, 5.3e-15 of 1.43
        for label, wrong in arms.items():
            arm = _projected_moments(calc, h, wrong, orbitals, centre, half)[index]
            # PDOS 5.2e-2, 1.08e-1, 5.4e-2; LDOS 3.4e-4, 7.0e-4, 3.5e-4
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
    assert _gap(out.spin_moments, reference) < 1e-10  # 3.8e-13 of 8.9
    assert _gap(spin_moments(None), reference) > 1e-3  # 8.2e-3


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
        assert _gap(out.samples[s, 0], reference) < 1e-9  # 3.0e-13, 3.2e-13 of 183.2
        assert _gap(exchanged, reference) > 2e-5  # 2.8e-4, 3.6e-4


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
