"""The magnetic wedge's completion, driven through the entry points with synthetic states.

``notes/incompat/magwedge.md`` measured the optical conductivity, SHG, the shift
current and the tunnelling spectrum on a magnetic wedge against the whole grid,
and those numbers are slow tests. Its verification found seven mutations of the
completion that no fast test caught. These tests close that gap with no SCF and
no band solve:

* **The three velocity sums** (``optical_conductivity``, ``second_harmonic``,
  ``shift_current``) run their real walk, contraction and completion on matrix
  elements that are not computed but handed in: :class:`_Elements` stands in for
  :class:`~defuqumat.response.velocity.VelocityOperator` and returns the
  "wavefunctions" it is given. The cell is trigonal selenium in ``B_field(3) =
  0.02`` Ry, whose magnetic group is ``32'`` (6 operations, the three twofold
  axes across ``c`` with time reversal, no inversion). The wedge is two general
  k-points, whose orbits are free, and the whole set is their 12 images. The
  states at an image are those of its wedge point carried over by the operation:
  ``v^a(R k) = R_ab v^b(k)``, and under time reversal ``v(-k) = -conj(v(k))`` and
  ``w(-k) = conj(w(k))`` for the second derivative. The whole set's sum has no
  group to complete it, so it shares no line with the completion it checks.
* **The tunnelling spectrum** runs :func:`~defuqumat.workflows.stm.run_sts` on
  nickel's magnetic wedge (``4/mm'm'``, 16 operations, 8 anti-unitary) with the
  sampled states replaced by a lattice-periodic field ``(n, m)`` of no symmetry.
  Whatever that field is, its completion is a field the magnetic group leaves
  invariant, with ``m`` an axial vector that time reversal reverses: that is the
  check, with the explicit average beside it.

Each test is a few seconds (SHG about 12 s with a cold compilation cache); the
whole file builds two small cells, selenium and nickel, and runs no SCF.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.scf.driver import Calculation
from defuqumat.system import build_system
from defuqumat.system.kpoints import KPoints, for_spin
from defuqumat.system.wedge import wedge_group

CASES = Path(__file__).resolve().parents[1] / "data" / "qe"
PSEUDO = Path(__file__).resolve().parents[1] / "data" / "pseudo"

#: Trigonal selenium with spin-orbit coupling in a field along ``c``: ``32'``.
SELENIUM_IN_A_FIELD = (CASES / "se-trigonal-soc.in").read_text().replace(
    "nosym = .true., noinv = .true.,",
    "starting_magnetization(1) = 0.01, angle1(1) = 0.0, B_field(3) = 0.02,")

#: fcc nickel with the moment along z, ``nosym`` taken out, at 25 Ry rather than
#: the file's 60 (the group does not depend on the cutoff): 13 of 64 points.
NICKEL = (CASES / "ni-soc-nosym.in").read_text().replace(
    " nosym = .true.,", "").replace("ecutwfc = 60.0", "ecutwfc = 25.0")


def _calculation(text: str) -> Calculation:
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    return Calculation(system, pseudos)


class _Elements:
    """A stand-in for ``VelocityOperator``: the "wavefunctions" are the matrix elements.

    The store handed to the assembly is ``(nspin, nk, 12, nb, nb)``: the three
    first derivatives ``<n|dH/dk_a|m>``, then the nine second ones.
    """

    def __init__(self, calculation, *args, kcart=None, **kwargs):
        self.kcart = (np.zeros((int(calculation.system.kpoints.nk), 3))
                      if kcart is None else kcart)

    def tangent_elements(self, psi, energies=None, sequential=False):
        return jnp.moveaxis(psi[:, :, :3], 2, 0)

    def matrix_elements(self, psi, sequential=False):
        return jnp.moveaxis(psi[:, :, :3], 2, 0)

    def second_matrix_elements(self, psi, sequential=False):
        nspin, nk, nb = psi.shape[0], psi.shape[1], psi.shape[-1]
        second = psi[:, :, 3:].reshape(nspin, nk, 3, 3, nb, nb)
        return jnp.moveaxis(second, (2, 3), (0, 1))


@pytest.fixture
def synthetic(monkeypatch):
    """Every velocity sum's matrix elements come from the store, and no potential is built."""
    from defuqumat.response import conductivity, photocurrent, shg

    for module in (conductivity, photocurrent, shg):
        monkeypatch.setattr(module, "VelocityOperator", _Elements)
    monkeypatch.setattr(Calculation, "local_terms", lambda self, *args, **kwargs: None)


@pytest.fixture(scope="module")
def selenium():
    """The wedge and the whole set of ``32'``, with states that respect it.

    ``nb = 22``: the 18 valence electrons of the spinor run fill 18 bands, and
    four are empty above a gap of about 0.15 Ry. Neighbouring bands are 0.05 Ry apart,
    above every degeneracy tolerance the sums use, so no pair is dropped.
    """
    calculation = _calculation(SELENIUM_IN_A_FIELD)
    system = calculation.system
    group = wedge_group(system, quantity="probe", magnetic=True)
    assert group.order == 6 and int(np.sum(group.antiunitary)) == 3
    # no inversion, so a rank-3 polar tensor survives the average
    assert not np.any(np.all(np.isclose(group.rotations, -np.eye(3)), axis=(1, 2)))

    rng = np.random.default_rng(11)
    nwedge, nocc, nb = 2, int(round(float(calculation.nelec))), 22
    general = rng.uniform(-0.5, 0.5, size=(nwedge, 3))
    cart = np.asarray(system.cell.k_to_cartesian(general))
    signs = np.where(group.antiunitary, -1.0, 1.0)
    images = (signs[:, None, None] * np.einsum("sij,kj->ski", group.rotations, cart))

    def kset(points, reduced):
        return for_spin(KPoints.from_cartesian(points, np.ones(len(points)),
                                               precision=system.kpoints.precision,
                                               reduced=reduced), system.nspin)

    wedge = calculation.at_kpoints(kset(cart, True))
    whole = calculation.at_kpoints(kset(images.reshape(-1, 3), False))
    assert wedge_group(wedge.system, quantity="probe", magnetic=True).order == 6
    assert wedge_group(whole.system, quantity="probe", magnetic=True) is None

    energies = np.concatenate([
        -1.0 + 0.05 * np.arange(nocc)[None] + rng.uniform(-0.005, 0.005, (nwedge, nocc)),
        0.0 + 0.05 * np.arange(nb - nocc)[None] + rng.uniform(-0.005, 0.005, (nwedge, nb - nocc)),
    ], axis=1)

    def hermitian(*shape):
        x = rng.normal(size=shape + (nb, nb)) + 1j * rng.normal(size=shape + (nb, nb))
        return 0.25 * (x + np.conj(np.swapaxes(x, -1, -2)))

    first = hermitian(nwedge, 3)
    second = hermitian(nwedge, 3, 3)
    second = 0.5 * (second + np.swapaxes(second, 1, 2))  # d2H/dk_a dk_b

    whole_first, whole_second, whole_energies = [], [], []
    for rotation, anti in zip(group.rotations, group.antiunitary):
        v, w = (-np.conj(first), np.conj(second)) if anti else (first, second)
        whole_first.append(np.einsum("ab,kbnm->kanm", rotation, v))
        whole_second.append(np.einsum("ac,bd,kcdnm->kabnm", rotation, rotation, w))
        whole_energies.append(energies)

    def store(v, w):
        k = v.shape[0]
        return np.concatenate([v, w.reshape(k, 9, nb, nb)], axis=1)[None]

    return SimpleNamespace(
        group=group,
        wedge=(wedge, store(first, second), energies[None]),
        whole=(whole, store(np.concatenate(whole_first), np.concatenate(whole_second)),
               np.concatenate(whole_energies)[None]),
    )


def _relative(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def test_the_conductivity_on_a_magnetic_wedge_is_its_whole_orbit_hall_part_included(
        selenium, synthetic):
    """``sigma_ab`` of the wedge, completed with the transpose, is the whole set's.

    The anti-unitary operations of ``32'`` are twofold axes across the field,
    which reverse the axial vector of the Hall part, so an average that skips
    the transpose on them leaves no Hall part at all. The whole set's own Hall
    part is checked to be large, so that failure could not hide.
    """
    from defuqumat.response.conductivity import optical_conductivity

    options = dict(fermi_energy=-0.05, window=1.2, nw=7, broadening=0.05)
    results = [optical_conductivity(c, psi, e, None, **options)
               for c, psi, e in (selenium.wedge, selenium.whole)]
    wedge, whole = (np.asarray(r.interband) for r in results)
    hall = 0.5 * (whole - np.swapaxes(whole, -1, -2))
    assert np.max(np.abs(hall)) > 0.05 * np.max(np.abs(whole))
    assert _relative(wedge, whole) < 1e-10
    assert _relative(np.asarray(results[0].sigma), np.asarray(results[1].sigma)) < 1e-10


def test_shg_on_a_magnetic_wedge_is_its_whole_orbit(selenium, synthetic):
    """``chi^abc`` of the wedge, from ``A`` and ``B`` completed apart, is the whole set's.

    The whole set's sum is the plain one, each image's coefficients built from
    its own carried-over velocities, with no real part, no ``A`` and ``B`` and
    no average; so the split, the sign of ``B`` on the anti-unitary half and the
    way ``B`` is built are each checked against something they do not share.
    """
    from defuqumat.response import shg

    assert shg._magnetic(selenium.group)
    options = dict(window=0.8, nw=5, broadening=0.02)
    wedge, whole = (shg.second_harmonic(c, psi, e, None, **options)
                    for c, psi, e in (selenium.wedge, selenium.whole))
    assert np.max(np.abs(whole.chi)) > 0.0
    assert _relative(wedge.chi, whole.chi) < 1e-10
    assert _relative(wedge.sigma_ii, whole.sigma_ii) < 1e-10


def test_the_shift_current_on_a_magnetic_wedge_is_its_whole_orbit(selenium, synthetic):
    """``sigma^abc`` of the wedge, a plain rotation average, is the whole set's.

    The integrand is even under ``theta R`` (``v -> -R conj(v)``, ``w -> R R
    conj(w)``), so the anti-unitary image is the rotation alone; taking it odd,
    as an injection current's would be, misses the whole tensor.
    """
    from defuqumat.response.photocurrent import shift_current

    options = dict(window=1.2, nw=7, broadening=0.05)
    wedge, whole = (shift_current(c, psi, e, None, **options)
                    for c, psi, e in (selenium.wedge, selenium.whole))
    assert np.max(np.abs(whole.sigma)) > 0.0
    assert _relative(wedge.sigma, whole.sigma) < 1e-10


_WAVES = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, -1, 2], [2, 1, -1]])
_AMPLITUDES = np.random.default_rng(5).normal(size=(4, len(_WAVES)))
_PHASES = np.random.default_rng(6).uniform(0.0, 2.0 * np.pi, size=(4, len(_WAVES)))


def _field(points, nenergies):
    """``(4, nE, npoints)``: a lattice-periodic ``(n, m_x, m_y, m_z)`` of no symmetry."""
    argument = 2.0 * np.pi * np.asarray(points) @ _WAVES.T  # (npoints, nwaves)
    values = np.einsum("cj,pcj->cp", _AMPLITUDES,
                       np.cos(argument[:, None, :] + _PHASES[None]))
    scale = 1.0 + 0.5 * np.arange(nenergies)
    return values[:, None, :] * scale[None, :, None]


def test_the_spectrum_on_a_magnetic_wedge_is_a_field_the_magnetic_group_leaves_invariant(
        monkeypatch):
    """``run_sts`` on nickel's wedge: the charge is invariant, ``m`` turns as an axial vector.

    The sampled states are replaced by a periodic field of no symmetry, and the
    tip is put on one general point ``r`` and its 16 images ``g(r)``. The completed
    spectrum must then satisfy ``n(g r) = n(r)`` and ``m(g r) = d_g R_g m(r)``,
    with ``d_g = det(R_g) (-1)^t_rev``, for every operation of ``4/mm'm'``:
    taking the images of the unitary half only breaks the first under the
    anti-unitary operations, and not turning ``m`` back breaks the second. The
    value at ``r`` is also checked against the explicit average.
    """
    import defuqumat.workflows.stm as stm
    import defuqumat.workflows.transport as transport
    from defuqumat.workflows.transport import WholeGridStates

    calculation = _calculation(NICKEL)
    system = calculation.system
    group = wedge_group(system, quantity="probe", magnetic=True)
    assert system.kpoints.nk == 13 and group.order == 16
    assert int(np.sum(group.antiunitary)) == 8

    def sampled(geometry, wavefunctions, eigenvalues, points, *, energies, nspin_mag,
                **kwargs):
        assert nspin_mag == 4
        return _field(points, len(energies)), np.ones(len(energies))

    monkeypatch.setattr(stm, "sample_spectrum", sampled)
    monkeypatch.setattr(transport, "_geometry", lambda calculation: None)

    start = np.array([0.13, 0.27, 0.41])
    crystal, shifts = np.asarray(group.crystal), np.asarray(group.translations)
    orbit = np.einsum("i,sij->sj", start, crystal) + shifts  # g(r) = c M + t
    assert len({tuple(np.round(np.mod(p, 1.0), 8)) for p in orbit}) == 16
    states = WholeGridStates(
        calculation=calculation, eigenvalues=np.zeros((1, system.kpoints.nk, 4)),
        wavefunctions=None, fermi_energy=0.0)
    energies = np.array([-0.02, 0.0, 0.02])
    # the tip at r, then at its 16 images g(r) in group order
    spectrum = stm.run_sts(system, calculation.pseudos, SimpleNamespace(),
                           energies=energies, tip=np.vstack([start, orbit]), states=states)
    channels = np.asarray(spectrum.values_by_spin)  # (4, nE, 17)

    rotations = np.asarray(group.rotations)
    signs = np.sign(np.linalg.det(rotations)) * np.where(group.antiunitary, -1.0, 1.0)
    charge, moment = channels[0], channels[1:]
    raw = _field(orbit, len(energies))  # the wedge's own value at each g(r)
    # not empty: the completed magnetization keeps a part of the raw field's size
    assert np.max(np.abs(moment)) > 1e-2 * np.max(np.abs(raw[1:]))

    assert np.allclose(charge[:, 1:], charge[:, :1], rtol=0, atol=1e-12)
    turned = np.einsum("s,sab,bE->asE", signs, rotations, moment[:, :, 0])
    assert np.allclose(np.moveaxis(moment[:, :, 1:], 1, 2), turned, rtol=0, atol=1e-12)

    expected_moment = np.einsum("s,sba,bEs->aE", signs, rotations, raw[1:]) / 16
    assert np.allclose(charge[:, 0], raw[0].mean(axis=1), rtol=0, atol=1e-12)
    assert np.allclose(moment[:, :, 0], expected_moment, rtol=0, atol=1e-12)
