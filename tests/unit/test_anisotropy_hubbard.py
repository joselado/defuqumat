"""The force theorem with a Hubbard U: the turn of ``ns`` and the refusals (I131).

With a U the frozen potential carries ``v_ns``, built from the occupation
matrix of the first leg. ``_turned_ns`` turns that matrix onto each direction
by the rotation the density takes, and nothing here runs an SCF: the turn is
checked against the matrix written down directly, ``N0 + M sigma.n`` with
``N = rho^T`` in the spin indices, and the refusals are checked on the input
alone. The identity that needs a ground state (every direction equal at
``soc_scale = 0``) is the slow test in ``tests/regression/test_anisotropy.py``.
"""

from pathlib import Path

import numpy as np
import pytest

from defuqumat.io.pwin import read_pw_input
from defuqumat.pseudo.upf import read_upf
from defuqumat.system.builder import build_system
from defuqumat.workflows import anisotropy as A

pytestmark = pytest.mark.unit

DATA = Path(__file__).resolve().parents[1] / "data"
NI = DATA / "qe" / "ni-bct-u-soc.in"
PSEUDO = DATA / "pseudo"

SIGMA = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])


def _system(tmp_path, text=None, **swap):
    source = NI.read_text() if text is None else text
    for old, new in swap.items():
        source = source.replace(old.replace("_", " "), new)
    path = tmp_path / "x.in"
    path.write_text(source)
    parsed = read_pw_input(path)
    system = build_system(parsed)
    files = [line.split()[2] for line in source.splitlines()
             if line.strip().startswith(("Ni ", "Fe ")) and "UPF" in line]
    pseudos = tuple(read_upf(PSEUDO / name) for name in files)
    return system, pseudos


def _collinear_ns(rng, nslot=2, ldim=5):
    """A spinor ns collinear along z: up-up block A, down-down block B, per slot.

    A and B are complex Hermitian, not real symmetric, so a turn that also
    transposed the orbital indices would show (the second read's M4a).
    """
    def hermitian():
        m = rng.normal(size=(nslot, ldim, ldim)) + 1j * rng.normal(size=(nslot, ldim, ldim))
        return m + np.conj(m.transpose(0, 2, 1))

    a, b = hermitian(), hermitian()
    # The second slot points the other way, as one sublattice of an antiferromagnet.
    a[1], b[1] = b[1].copy(), a[1].copy()
    ns = np.zeros((4, nslot, ldim, ldim), dtype=complex)
    ns[0], ns[3] = a, b
    return ns, a, b


def _laid_along(a, b, n):
    """``N^{st} = (A+B)/2 delta_st + (A-B)/2 (sigma.n)_{ts}``: ``rho^T`` along ``n``."""
    sn = np.einsum("a,ast->st", np.asarray(n, dtype=float), SIGMA)
    out = np.zeros((2, 2) + a.shape, dtype=complex)
    for s in range(2):
        for t in range(2):
            out[s, t] = 0.5 * (a + b) * (s == t) + 0.5 * (a - b) * sn[t, s]
    return out.reshape((4,) + a.shape)


def _density_along(axis, shape=(4, 4, 4), seed=1):
    rng = np.random.default_rng(seed)
    charge = 1.0 + rng.random(shape)
    m = 0.5 * rng.random(shape) - 0.1
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    return np.concatenate([charge[None], axis[:, None, None, None] * m[None]])


@pytest.mark.parametrize("n", [(0, 0, 1), (1, 0, 0), (0, 1, 0), (0.6, 0.8, 0.0),
                               (1, 1, 1), (0, 0, -1), (-0.3, 0.5, -0.81)])
def test_a_collinear_ns_is_laid_along_the_direction(n):
    """Every direction, ``y`` and ``-z`` among them, against the matrix written down."""
    ns, a, b = _collinear_ns(np.random.default_rng(0))
    density = _density_along((0, 0, 1))
    turned = A._turned_ns(ns, density, n)
    n = np.asarray(n, dtype=float) / np.linalg.norm(n)
    assert np.max(np.abs(turned - _laid_along(a, b, n))) < 1e-12


def test_the_axis_is_read_off_the_density_and_not_off_ns():
    """A state along ``x`` (both in the density and in ``ns``) turned onto ``y``."""
    rng = np.random.default_rng(3)
    ns_z, a, b = _collinear_ns(rng)
    ns_x = _laid_along(a, b, (1, 0, 0))
    turned = A._turned_ns(ns_x, _density_along((1, 0, 0)), (0, 1, 0))
    assert np.max(np.abs(turned - _laid_along(a, b, (0, 1, 0)))) < 1e-12
    # The control: the same ns with a density along z is transverse to that
    # axis, and is refused rather than turned off the wrong one.
    with pytest.raises(NotImplementedError, match="transverse"):
        A._turned_ns(ns_x, _density_along((0, 0, 1)), (0, 1, 0))


def test_ns_crosses_only_as_a_spinor_matrix_of_the_same_files(tmp_path):
    system, pseudos = _system(tmp_path)
    spinor = np.zeros((4, 1, 5, 5))
    assert A.ns_for_leg(spinor, pseudos, pseudos) is spinor
    assert A.ns_for_leg(np.zeros((2, 1, 5, 5)), pseudos, pseudos) is None
    assert A.ns_for_leg(None, pseudos, pseudos) is None
    other = tuple(read_upf(PSEUDO / "Ni.pbe-nc-sg15.UPF") for _ in pseudos)
    assert A.ns_for_leg(spinor, other, pseudos) is None


def test_the_measured_regime_passes_the_guard(tmp_path):
    system, pseudos = _system(tmp_path)
    A._refuse_system(system, pseudos, ns=np.zeros((4, 1, 5, 5)), carries_ns=True)


def test_a_u_without_ns_is_refused(tmp_path):
    system, pseudos = _system(tmp_path)
    with pytest.raises(NotImplementedError, match="it is an opt-in"):
        A._refuse_system(system, pseudos, carries_ns=True)
    with pytest.raises(NotImplementedError, match="spinor ns"):
        A._refuse_system(system, pseudos, ns=np.zeros((2, 1, 5, 5)), carries_ns=True)


@pytest.mark.parametrize("swap, match", [
    ({"HUBBARD_{atomic}": "HUBBARD {ortho-atomic}"}, "Hubbard_projectors"),
    ({"U_Ni-3d_3.0": "U Ni-3d 3.0\nJ0 Ni-3d 0.5"}, "J0"),
    ({"Ni.rel-pbe-nc-dojo.UPF": "Ni.rel-pbe-spn-rrkjus_psl.1.0.0.UPF"}, "ultrasoft or PAW"),
    ({"Ni.rel-pbe-nc-dojo.UPF": "Ni.rel-pbe-spn-kjpaw_psl.1.0.0.UPF"}, "ultrasoft or PAW"),
])
def test_what_was_not_measured_is_refused_by_name(tmp_path, swap, match):
    system, pseudos = _system(tmp_path, **swap)
    # A becsum stand-in, so a PAW dataset reaches the Hubbard clause and is not
    # stopped by the becsum one before it.
    with pytest.raises(NotImplementedError, match=match):
        A._refuse_system(system, pseudos, becsum=(None,),
                         ns=np.zeros((4, 1, 5, 5)), carries_ns=True)


def test_the_routes_that_carry_no_ns_keep_refusing_a_u(tmp_path):
    """The torque, the orientation torque and the first-order term hand no ns over."""
    system, pseudos = _system(tmp_path)
    with pytest.raises(NotImplementedError, match="hands no ns over"):
        A._refuse_system(system, pseudos)
    with pytest.raises(NotImplementedError, match="hands no ns over"):
        A.run_torque(system, pseudos, None)
    with pytest.raises(NotImplementedError, match="hands no ns over"):
        A.frozen_expectation(system, pseudos, None)


class _Reached(Exception):
    pass


def test_each_direction_of_a_scan_gets_its_own_turned_ns(tmp_path, monkeypatch):
    """``run_anisotropy`` over two directions: the second call is turned to the second.

    The stub records every call and returns, so a turn hoisted out of the loop
    of directions would hand the first direction's ``ns`` to both.
    """
    system, pseudos = _system(tmp_path)
    ns, a, b = _collinear_ns(np.random.default_rng(7))
    density = _density_along((0, 0, 1))
    calls = []

    class _Calc:
        def with_texture(self, system):
            return self

        def occupations(self, eigenvalues):
            return np.zeros_like(np.asarray(eigenvalues)), {}

    def stub(system, *args, **kwargs):
        calls.append(np.asarray(kwargs["ns"]))
        return _Calc(), system, np.zeros((1, 1)), None

    monkeypatch.setattr(A, "fixed_density_states", stub)
    directions = [(1.0, 0.0, 0.0), (0.0, 0.6, 0.8)]
    A.run_anisotropy(system, pseudos, density, directions=directions,
                     soc_scale=0.0, ns=ns)
    assert len(calls) == 2
    for seen, n in zip(calls, directions):
        assert np.max(np.abs(seen - _laid_along(a, b, n))) < 1e-12


def test_a_real_ns_is_promoted_and_not_cast_down():
    """``rotate_ns`` on a real ``ns`` keeps the imaginary part of the turn."""
    rng = np.random.default_rng(11)
    a = rng.normal(size=(1, 5, 5))
    b = rng.normal(size=(1, 5, 5))
    a, b = a + a.transpose(0, 2, 1), b + b.transpose(0, 2, 1)
    ns = np.zeros((4, 1, 5, 5))
    ns[0], ns[3] = a, b
    turned = A._turned_ns(ns, _density_along((0, 0, 1)), (0, 1, 0))
    assert np.iscomplexobj(turned)
    assert np.max(np.abs(turned - _laid_along(a, b, (0, 1, 0)))) < 1e-12


def test_an_ns_transverse_to_the_density_is_refused():
    """A first leg with the coupling on hands a transverse spin part; it is refused."""
    ns, a, b = _collinear_ns(np.random.default_rng(13))
    ns[1] += 1.0e-2 * np.max(np.abs(ns))
    ns[2] += 1.0e-2 * np.max(np.abs(ns))
    with pytest.raises(NotImplementedError, match="transverse"):
        A._turned_ns(ns, _density_along((0, 0, 1)), (1, 0, 0))


def _hubbard_changes(hub):
    name, n, l, u, *_ = hub.parameters[0]
    return {
        "J (full)": (dict(full=((name, 0.05, 0.0, 0.0, 0.0),)), "a J"),
        "J0": (dict(parameters=((name, n, l, u, 0.03, 0.0, 0.0),)), "J0"),
        "Hubbard_alpha": (dict(parameters=((name, n, l, u, 0.0, 0.02, 0.0),)), "Hubbard_alpha"),
        "Hubbard_beta": (dict(parameters=((name, n, l, u, 0.0, 0.0, 0.02),)), "Hubbard_beta"),
        "yukawa": (dict(slater="yukawa"), "yukawa"),
        "orbital constraint": (dict(orbital_constraints=(
            (0, 0, (1.0,), (0.0,), 0.1, 1.0, None, None),)), "constraint"),
        "tensor moment": (dict(tensor_moments=((name, 3, 2, 0, 1, 1, 0, 0.1),)), "constraint"),
    }


@pytest.mark.parametrize("label", ["J (full)", "J0", "Hubbard_alpha", "Hubbard_beta",
                                   "yukawa", "orbital constraint", "tensor moment"])
def test_each_hubbard_clause_is_refused_by_name(tmp_path, label):
    """The second read's ``check_refusals.py`` as a test: every clause fires on its own."""
    import dataclasses

    system, pseudos = _system(tmp_path)
    change, match = _hubbard_changes(system.hubbard)[label]
    changed = dataclasses.replace(
        system, hubbard=dataclasses.replace(system.hubbard, **change))
    with pytest.raises(NotImplementedError, match=match):
        A._refuse_system(changed, pseudos, ns=np.zeros((4, 1, 5, 5), dtype=np.zeros(1).dtype),
                         carries_ns=True)


@pytest.mark.parametrize("entry", ["run_force_theorem", "run_anisotropy"])
def test_the_ns_that_reaches_the_hamiltonian_is_the_turned_one(tmp_path, monkeypatch, entry):
    """The wiring: the ``ns`` handed to ``fixed_density_states`` is ``_turned_ns``'s.

    A stub stands in for the diagonalisation and records what it was handed, so
    a route that drops ``ns``, hands it over unturned or turns it off another
    axis fails here without an SCF.
    """
    system, pseudos = _system(tmp_path)
    ns, a, b = _collinear_ns(np.random.default_rng(5))
    density = _density_along((0, 0, 1))
    seen = {}

    def stub(*args, **kwargs):
        seen.update(kwargs)
        raise _Reached

    monkeypatch.setattr(A, "fixed_density_states", stub)
    direction = (0.3, -0.5, 0.81)
    with pytest.raises(_Reached):
        if entry == "run_force_theorem":
            A.run_force_theorem(system, pseudos, density, direction=direction,
                                soc_scale=0.0, ns=ns)
        else:
            A.run_anisotropy(system, pseudos, density, directions=[direction],
                             soc_scale=0.0, ns=ns)
    n = np.asarray(direction) / np.linalg.norm(direction)
    assert np.max(np.abs(np.asarray(seen["ns"]) - _laid_along(a, b, n))) < 1e-12


def test_a_run_without_nosym_or_with_amf_is_refused(tmp_path):
    for swap, match in ((("nosym = .true.,", "nosym = .false.,"), "nosym"),):
        system, pseudos = _system(tmp_path, text=NI.read_text().replace(*swap))
        with pytest.raises(NotImplementedError, match=match):
            A._refuse_system(system, pseudos, ns=np.zeros((4, 1, 5, 5)), carries_ns=True)
    system, pseudos = _system(tmp_path)
    import dataclasses
    amf = dataclasses.replace(system, hubbard=dataclasses.replace(
        system.hubbard, double_counting="amf"))
    with pytest.raises(NotImplementedError, match="amf"):
        A._refuse_system(amf, pseudos, ns=np.zeros((4, 1, 5, 5)), carries_ns=True)


def test_the_front_door_checks_an_ns_it_is_handed_and_forwards_none(tmp_path):
    """``ns`` is an opt-in: nothing passed is nothing checked, a wrong one is refused."""
    system, pseudos = _system(tmp_path)
    A.checked_leg_ns({}, pseudos, pseudos)
    A.checked_leg_ns({"ns": None}, pseudos, pseudos)
    A.checked_leg_ns({"ns": np.zeros((4, 1, 5, 5))}, pseudos, pseudos)
    with pytest.raises(ValueError, match="does not belong to the spinor leg"):
        A.checked_leg_ns({"ns": np.zeros((2, 1, 5, 5))}, pseudos, pseudos)
    other = tuple(read_upf(PSEUDO / "Ni.pbe-nc-sg15.UPF") for _ in pseudos)
    with pytest.raises(ValueError, match="does not belong to the spinor leg"):
        A.checked_leg_ns({"ns": np.zeros((4, 1, 5, 5))}, other, pseudos)
