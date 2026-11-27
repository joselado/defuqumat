"""A moved cell runs its SCF on the constructor's routes, not the strain derivative's.

`OPEN.md` Part XXIII item 15. ``at_cell`` is ``at_strain`` at a concrete
deformation, and ``at_strain`` chooses its augmentation charge for a tape: in
memory mode the exact scanned table, which evaluates the radial transforms of
``Q_ij`` inside every chunk of ``charge()`` and ``integrals()``. A variable-cell
step after the first then paid those transforms twice an SCF iteration at a
``|G|`` that does not change, and built its projector core whole where the
constructor builds it in k-chunks. ``at_cell`` now builds both as the
constructor does, while a strain derivative keeps the scanned table.

The radial transforms are counted as *executions* (a debug callback in front of
the kernel), not as Python calls: the kernel sits inside a compiled scan, which
is traced once and run at every call.
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import defuqumat.pseudo.augmentation as augmentation
import defuqumat.scf.driver as driver
from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.system.builder import build_system

pytestmark = pytest.mark.unit

#: Ultrasoft silicon on the whole 2x2x2 grid, eight k-points.
CELL = """
&control
  calculation = 'scf'
/
&system
  ibrav = 2, celldm(1) = 10.2, nat = 2, ntyp = 1,
  ecutwfc = 12.0, ecutrho = 96.0, nosym = .true.
/
ATOMIC_SPECIES
 Si 28.086 Si.pz-n-rrkjus_psl.0.1.UPF
ATOMIC_POSITIONS alat
 Si 0.00 0.00 0.00
 Si 0.26 0.24 0.25
K_POINTS automatic
 2 2 2 0 0 0
"""


@pytest.fixture
def radial_evaluations(monkeypatch):
    """A counter of the radial kernel's executions, read after an effects barrier."""
    count = [0]
    original = augmentation._qrad_kernel

    def bump():
        count[0] += 1

    def counted(q, r, weights, functions, prefactor, l):
        jax.debug.callback(bump)
        return original(q, r, weights, functions, prefactor, l=l)

    monkeypatch.setattr(augmentation, "_qrad_kernel", counted)

    def read():
        jax.effects_barrier()
        return count[0]

    return read


#: A compression with a shear in it.
DEFORMATION = np.eye(3) + np.array([[-0.02, 0.01, 0.0], [0.01, -0.01, 0.0],
                                    [0.0, 0.0, 0.005]])


@pytest.fixture
def base(pseudo_dir, monkeypatch):
    """A memory-mode calculation whose projector core is built a k-point at a time.

    The core's chunk is made one k-point, so that a moved core is built in
    eight pieces and each has to be handed its own row of ``kcart``.
    """
    monkeypatch.setattr(driver, "CORE_CHUNK_BYTES", 1)
    system = build_system(parse_pw_input(CELL))
    pseudos = tuple(read_upf(pseudo_dir / s.pseudo_file) for s in system.structure.species)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = driver.Calculation(system, pseudos, memory_mode="memory")
    assert base.memory_mode == "memory"
    return base


def _moved(base):
    return base.at_cell(jnp.asarray(np.asarray(base.system.cell.at) @ DEFORMATION.T))


@pytest.fixture
def moved(base):
    """``base`` moved to a compressed, sheared cell."""
    return _moved(base)


def _exercise(charge, ngm):
    """``charge()`` and ``integrals()`` once, on a symmetric ``becsum`` and a potential."""
    rng = np.random.default_rng(1)
    becsum = []
    for atoms, nh in zip(charge.species_atoms, charge.nh_species):
        b = rng.normal(size=(len(atoms), nh, nh))
        becsum.append(jnp.asarray(b + np.swapaxes(b, 1, 2)))
    potential = jnp.asarray(rng.normal(size=ngm) + 1j * rng.normal(size=ngm))
    return charge.charge(tuple(becsum)), charge.integrals(potential)


def test_a_moved_cell_evaluates_no_radial_transform_in_its_iterations(
        moved, radial_evaluations):
    ngm = moved.basis.dense.ngm
    start = radial_evaluations()
    rho, integrals = _exercise(moved.augmentation, ngm)
    assert radial_evaluations() == start, (
        "charge() and integrals() of a moved cell evaluated the radial transforms")

    # The guard can fire: the strain derivative's table evaluates them, and
    # agrees with the stored one to round-off.
    strained = moved.at_strain(jnp.zeros((3, 3)))
    start = radial_evaluations()
    rho_exact, integrals_exact = _exercise(strained.augmentation, ngm)
    assert radial_evaluations() > start, "memory mode's strain derivative must stay scanned"
    np.testing.assert_allclose(np.asarray(rho), np.asarray(rho_exact),
                               rtol=0, atol=1e-13 * float(np.abs(rho).max()))
    for got, want in zip(integrals, integrals_exact):
        np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=0,
                                   atol=1e-12 * float(np.abs(want).max()))


def test_a_moved_core_is_chunked_and_at_the_moved_k_points(base, monkeypatch):
    """Built a k-point at a time, each at its own row of the moved cell's ``kcart``."""
    rows = []
    original = driver.build_projector_core

    def recorded(*args, **kwargs):
        rows.append(args[4].nk)  # the plane-wave basis this piece is built on
        return original(*args, **kwargs)

    monkeypatch.setattr(driver, "build_projector_core", recorded)
    moved = _moved(base)
    assert rows == [1] * base.system.kpoints.nk, f"the moved core was built as {rows}"

    whole = moved.at_strain(jnp.zeros((3, 3))).projector_core
    np.testing.assert_allclose(np.asarray(moved.projector_core.columns),
                               np.asarray(whole.columns), rtol=0, atol=1e-13)
    np.testing.assert_allclose(np.asarray(moved.projector_core.kg),
                               np.asarray(whole.kg), rtol=0, atol=1e-13)


def test_a_moved_cell_builds_its_hubbard_projectors_at_its_own_k_points():
    """``at_cell`` moves the k-points ``at_positions`` rebuilds ``wfcU`` from.

    A vc-relax step is ``base.at_cell(at).at_positions(positions)``, and
    ``at_positions`` builds the Hubbard projectors from ``basis_kpoints`` with no
    ``kcart``. Before 2026-10-03 that list was left at the starting cell's
    Cartesian k-points, so a DFT+U step's SCF, energy and force saw projectors
    1.82e-2 off (on a largest entry of 0.944, at a 3 per cent expansion of this
    cell) while the stress, which passes ``kcart``, saw the right ones. No SCF.
    """
    from pathlib import Path

    from defuqumat import Calculator

    root = Path(__file__).resolve().parents[2]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calculator = Calculator.from_file(
            root / "tests" / "data" / "qe" / "ni-ldau-stress.in",
            pseudo_dir=root / "tests" / "data" / "pseudo", announce=False)
    base = calculator.calculation
    assert base.wfcU is not None, "the cell must carry a U"
    moved = base.at_cell(1.03 * np.asarray(base.system.cell.at))
    np.testing.assert_allclose(
        np.asarray(moved.basis_kpoints.cartesian(moved.system.cell)),
        np.asarray(moved._kcart), rtol=0, atol=1e-12)
    rebuilt = moved.at_positions(moved.system.structure.positions)
    assert np.abs(np.asarray(rebuilt.wfcU) - np.asarray(moved.wfcU)).max() < 1e-12


def _scaled_spiral_calculation(pseudo_dir, scale: float, **options):
    """``o-chain-spiral-us.in`` with ``alat`` times ``scale`` and both cutoffs over ``scale^2``.

    Every sphere -- the two wavefunction spheres, the resident one and the
    laboratory one ``|G - q| < G_rho`` -- keeps its Miller indices, so a fresh
    calculation at the scaled cell is what ``at_cell`` to that cell must give.
    """
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    text = (root / "tests" / "data" / "qe" / "o-chain-spiral-us.in").read_text()
    for old, value in (("celldm(1) = 12.0", f"celldm(1) = {12.0 * scale!r}"),
                       ("ecutwfc = 25.0", f"ecutwfc = {25.0 / scale ** 2!r}"),
                       ("ecutrho = 200.0", f"ecutrho = {200.0 / scale ** 2!r}")):
        assert old in text
        text = text.replace(old, value)
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(pseudo_dir / s.pseudo_file) for s in system.structure.species)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return driver.Calculation(system, pseudos, **options)


def test_a_moved_spiral_cell_stores_its_displaced_table(pseudo_dir, radial_evaluations):
    """``at_cell`` builds a spiral's displaced table ``Q_ij(G - q)`` as the constructor does.

    The same rule as the resident table above, for the transverse pair of an
    ultrasoft spiral (``at_strain``'s ``scanned = ... and not _moving``): in
    memory mode the moved cell's displaced table is stored, so its ``charge()``
    and ``integrals()`` evaluate no radial transform in the SCF iterations,
    while the strain derivative's table at the moved cell is the scanned one
    and does (the guard can fire). Both equal the table of a fresh calculation
    at the scaled cell, compared by box index. Dropping ``and not _moving``
    gives the same numbers to round-off, so only the count sees it: measured,
    that mutation passed every other fast test (``notes/incompat/spiral-forces.md``,
    fix round). No SCF.
    """
    base = _scaled_spiral_calculation(pseudo_dir, 1.0, memory_mode="memory")
    assert base.memory_mode == "memory" and base.cross_augmentation is not None
    fresh = _scaled_spiral_calculation(pseudo_dir, 1.02, memory_mode="memory")
    moved = base.at_cell(jnp.asarray(fresh.system.cell.at))

    nh = int(base.projectors.qq.shape[-1])
    rng = np.random.default_rng(3)
    pair = rng.normal(size=(1, nh, nh)) + 1j * rng.normal(size=(1, nh, nh))
    becsum = (jnp.asarray(pair + np.swapaxes(pair, -1, -2)),)
    ngm = base.spiral_dense.ngm
    potential = jnp.asarray(rng.normal(size=ngm) + 1j * rng.normal(size=ngm))

    def exercise(table):
        return np.asarray(table.charge(becsum)), [np.asarray(x) for x in table.integrals(potential)]

    start = radial_evaluations()
    rho, integrals = exercise(moved.cross_augmentation)
    assert radial_evaluations() == start, (
        "charge() and integrals() of a moved spiral's displaced table evaluated "
        "the radial transforms")

    strained = moved.at_strain(jnp.zeros((3, 3)))
    start = radial_evaluations()
    rho_exact, integrals_exact = exercise(strained.cross_augmentation)
    assert radial_evaluations() > start, (
        "memory mode's strain derivative must keep the scanned displaced table")
    scale = float(np.abs(rho).max())
    assert np.abs(rho - rho_exact).max() < 1e-13 * scale
    for got, want in zip(integrals, integrals_exact):
        assert np.abs(got - want).max() < 1e-12 * float(np.abs(want).max())

    mine = np.asarray(moved.spiral_dense.fft_index)
    theirs = np.asarray(fresh.spiral_dense.fft_index)
    np.testing.assert_array_equal(np.sort(mine), np.sort(theirs))
    expected = np.asarray(fresh.cross_augmentation.charge(becsum))[np.argsort(theirs)]
    assert np.abs(rho[np.argsort(mine)] - expected).max() < 1e-10 * scale
