"""P11's fast checks: the strain map, the symmetrisation, and what is refused.

Everything here runs on a two-atom silicon cell without an SCF -- the state
handed to the functional is whatever ``starting_wavefunctions`` produced, which
is not a solution of anything. That is deliberate: the identities checked below
are properties of the *machinery* (a deformation is applied consistently, the
gradient is symmetric, the compiled kernel is invalidated when it must be) and
none of them needs a converged density. The physics is in
``tests/regression/test_stress.py``.
"""

from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from defuqumat.forces.energy import FrozenState
from defuqumat.io.pwin import read_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.scf import Calculation
from defuqumat.stress import Stress, compute_stress, format_stress, stress_methods
from defuqumat.stress.energy import strained_energy, strained_energy_terms
from defuqumat.system import build_system
from defuqumat.system.symmetry import symmetrize_matrix
from defuqumat.units import RY_TO_KBAR

pytestmark = pytest.mark.unit

CASES = Path(__file__).resolve().parents[1] / "data" / "qe"


@lru_cache(maxsize=None)
def _silicon(pseudo_dir: Path):
    """The displaced two-atom cell, with a state that is not a solution of anything.

    The state is whatever ``starting_wavefunctions`` produced, and the weights
    are the k-point weights: not a solution, which is the point. Every identity
    below is a property of the strain map or of the gradient and holds at any
    state at all.
    """
    system = build_system(read_pw_input(CASES / "si2-nc-stress.in"))
    pseudos = tuple(read_upf(pseudo_dir / s.pseudo_file) for s in system.structure.species)
    calculation = Calculation(system, pseudos)

    nbnd = 4
    rho = calculation.starting_density()
    potential = calculation.potential(rho)
    hamiltonians = calculation.hamiltonian(potential.v_scf)
    psi = calculation.starting_wavefunctions(hamiltonians, nbnd)
    nk = system.kpoints.nk
    state = FrozenState(
        wavefunctions=psi,
        weights=jnp.asarray(np.tile(np.asarray(system.kpoints.weights)[:, None],
                                    (1, nbnd))[None]),
        eigenvalues=jnp.zeros((1, nk, nbnd)),
    )
    return calculation, state


def test_zero_strain_leaves_everything_alone(pseudo_dir):
    """``at_strain(0)`` must reproduce the calculation it was called on.

    The arrays are rebuilt from scratch rather than shared, so this is a real
    check that the rebuild path agrees with the original setup -- the radial
    transforms, the projectors, the Ewald sum and the local potential all come
    out of different code than they went in.
    """
    calculation, _ = _silicon(pseudo_dir)
    same = calculation.at_strain(jnp.zeros((3, 3)))

    assert np.asarray(same.system.cell.at) == pytest.approx(
        np.asarray(calculation.system.cell.at), abs=1e-14
    )
    assert np.asarray(same.kinetic) == pytest.approx(np.asarray(calculation.kinetic), abs=1e-12)
    assert np.asarray(same.vltot) == pytest.approx(np.asarray(calculation.vltot), abs=1e-12)
    assert float(same.ewald) == pytest.approx(float(calculation.ewald), abs=1e-12)
    assert np.asarray(same.projectors.vkb) == pytest.approx(
        np.asarray(calculation.projectors.vkb), abs=1e-12
    )


def test_isotropic_strain_scales_the_volume(pseudo_dir):
    """``h -> (1 + e) h`` must give ``Omega (1 + e)^3``, and move the atoms with it."""
    calculation, _ = _silicon(pseudo_dir)
    e = 0.01
    strained = calculation.at_strain(e * jnp.eye(3))

    assert float(strained.system.cell.volume) == pytest.approx(
        float(calculation.system.cell.volume) * (1.0 + e) ** 3, rel=1e-12
    )
    # The atoms are carried in crystal coordinates: their fractional positions
    # do not move, so a uniform dilation is the whole of the change.
    crystal_before = np.asarray(
        calculation.system.structure.positions_crystal(calculation.system.cell)
    )
    crystal_after = np.asarray(
        strained.system.structure.positions_crystal(strained.system.cell)
    )
    assert crystal_after == pytest.approx(crystal_before, abs=1e-12)


def test_shear_transposes_the_way_the_lattice_vectors_do(pseudo_dir):
    """``a_i -> (1 + eps) a_i``, which for row-stored vectors is a right ``D^T``.

    The transpose is invisible for a symmetric strain and wrong for every
    antisymmetric one, so the check uses a strain with a single off-diagonal
    entry.
    """
    calculation, _ = _silicon(pseudo_dir)
    strain = np.zeros((3, 3))
    strain[0, 2] = 0.05
    strained = calculation.at_strain(jnp.asarray(strain))

    at = np.asarray(calculation.system.cell.at)
    expected = np.einsum("ab,ib->ia", np.eye(3) + strain, at)
    assert np.asarray(strained.system.cell.at) == pytest.approx(expected, abs=1e-12)


def test_the_k_points_follow_the_reciprocal_cell(pseudo_dir):
    """A strain moves ``k`` as it moves ``G``: fixed in crystal coordinates.

    ``KPoints.coords`` are cartesian in ``2 pi / alat`` and ``alat`` is static,
    so the natural-looking ``kpoints.cartesian(strained_cell)`` returns the
    *unstrained* k-points. Nothing errors when that happens and it is exactly
    zero at Gamma, so it is checked here on a grid that has no k = 0 direction
    to hide in.
    """
    calculation, _ = _silicon(pseudo_dir)
    strain = jnp.asarray(np.diag([0.03, 0.0, 0.0]))
    strained = calculation.at_strain(strain)

    before = np.asarray(calculation.system.kpoints.crystal(calculation.system.cell))
    # The k-list itself is unchanged -- crystal coordinates are the invariant;
    # what must move is |k+G|^2, and it must move by the amount the new
    # reciprocal cell says.
    kcart = before @ np.asarray(strained.system.cell.bg)
    gcart = np.asarray(calculation.basis.smooth.cartesian(strained.system.cell))
    indices = np.asarray(calculation.basis.planewaves.indices)
    mask = np.asarray(calculation.basis.planewaves.mask)
    expected = np.sum((kcart[:, None, :] + gcart[indices]) ** 2, axis=-1) * mask
    assert np.asarray(strained.kinetic) == pytest.approx(expected, abs=1e-12)
    # ... and it must actually have moved.
    assert np.abs(np.asarray(strained.kinetic) - np.asarray(calculation.kinetic)).max() > 1e-3


def test_the_gradient_is_symmetric(pseudo_dir):
    """Rotational invariance: ``dE/d(eps)`` is symmetric whatever the crystal is.

    A rigid rotation of the cell cannot change the energy, so the antisymmetric
    part of the strain derivative is identically zero -- and unlike the
    point-group argument this holds for a structure with no symmetry and an
    unconverged density, which makes it a check on the gradient itself.
    """
    calculation, state = _silicon(pseudo_dir)
    gradient = np.asarray(
        jax.grad(lambda eps: strained_energy(calculation, eps, state))(jnp.zeros((3, 3)))
    )
    assert np.abs(gradient - gradient.T).max() < 1e-10


def test_the_energy_terms_sum_to_the_energy(pseudo_dir):
    """``strained_energy_terms`` is a decomposition, not a second expression."""
    calculation, state = _silicon(pseudo_dir)
    strain = jnp.asarray(np.diag([0.01, -0.005, 0.0]))
    terms = strained_energy_terms(calculation, strain, state)
    total = strained_energy(calculation, strain, state)
    assert float(sum(terms.values())) == pytest.approx(float(total), abs=1e-10)


def test_finite_difference_of_the_frozen_energy(pseudo_dir):
    """The gradient against a central difference of the very function it differentiates.

    This is the exact check, and it is separate from the one against a
    re-converged SCF: at frozen state there is no stationarity to rely on and no
    Pulay stress to account for, so any disagreement here is a bug in the
    gradient rather than physics.
    """
    calculation, state = _silicon(pseudo_dir)
    gradient = np.asarray(
        jax.grad(lambda eps: strained_energy(calculation, eps, state))(jnp.zeros((3, 3)))
    )

    step = 1e-5
    for a, b in ((0, 0), (1, 2)):
        delta = np.zeros((3, 3))
        delta[a, b] = step
        plus = float(strained_energy(calculation, jnp.asarray(delta), state))
        minus = float(strained_energy(calculation, jnp.asarray(-delta), state))
        assert (plus - minus) / (2.0 * step) == pytest.approx(
            gradient[a, b], rel=1e-5, abs=1e-8
        )


def test_symmetrize_matrix_projects_onto_the_allowed_subspace(pseudo_dir):
    """``symmatrix`` on cubic silicon: any tensor becomes a multiple of the identity."""
    system = build_system(read_pw_input(CASES / "si2-nc-relax.in"))
    import equinox as eqx

    positions = np.array(system.structure.positions)
    positions[1] = np.array([0.25, 0.25, 0.25]) * float(system.cell.alat)
    system = eqx.tree_at(lambda s: s.structure.positions, system, jnp.asarray(positions))
    symmetries = system.symmetry_group()
    assert symmetries.nsym == 48

    rng = np.random.default_rng(0)
    arbitrary = rng.normal(size=(3, 3))
    arbitrary = 0.5 * (arbitrary + arbitrary.T)
    averaged = symmetrize_matrix(arbitrary, system.cell, symmetries)

    assert np.abs(averaged - np.eye(3) * np.trace(averaged) / 3.0).max() < 1e-12
    # The trace is what a point-group average cannot change.
    assert np.trace(averaged) == pytest.approx(np.trace(arbitrary), abs=1e-12)


def test_symmetrize_matrix_is_idempotent(pseudo_dir):
    calculation, _ = _silicon(pseudo_dir)
    rng = np.random.default_rng(1)
    arbitrary = rng.normal(size=(3, 3))
    once = symmetrize_matrix(arbitrary, calculation.system.cell, calculation.symmetries)
    twice = symmetrize_matrix(once, calculation.system.cell, calculation.symmetries)
    assert twice == pytest.approx(once, abs=1e-12)


def test_pressure_and_kbar_are_the_conversion_and_nothing_else():
    tensor = np.diag([1.0, 2.0, 3.0]) * 1e-4
    stress = Stress(tensor=tensor, method="autodiff")
    assert stress.pressure == pytest.approx(2e-4)
    assert stress.pressure_kbar == pytest.approx(2e-4 * RY_TO_KBAR)
    assert stress.kbar == pytest.approx(tensor * RY_TO_KBAR)
    # QE's own number, so that nothing quietly redefines the unit.
    assert RY_TO_KBAR == pytest.approx(147105.07, abs=0.01)


def test_format_stress_prints_qes_layout():
    tensor = np.diag([1.0, 1.0, 1.0]) * -2.054e-4
    text = format_stress(Stress(tensor=tensor, method="autodiff"))
    assert "total   stress  (Ry/bohr**3)" in text
    assert "P=" in text
    assert len(text.splitlines()) == 4


def test_the_registry_has_the_default(pseudo_dir):
    assert "autodiff" in stress_methods()


def test_analytic_total_is_refused_by_name(pseudo_dir):
    """No ``stres_us``, so no analytic total -- and it says which routine is missing."""
    calculation, state = _silicon(pseudo_dir)
    with pytest.raises(NotImplementedError, match="stres_us"):
        compute_stress(calculation, state, method="analytic")


def _scaled_spiral(scale: float) -> str:
    """``o-chain-spiral-us.in`` with ``alat`` times ``scale`` and both cutoffs over ``scale^2``.

    The atoms are in crystal coordinates and ``spiral_q`` in lattice ones, so
    this is the isotropic strain ``scale - 1`` of the cell, and every sphere --
    the two wavefunction spheres, the resident one and the laboratory one
    ``|G - q| < G_rho`` -- keeps the same Miller indices, since every ``|G|``
    and ``G_cut`` scale alike.
    """
    text = (CASES / "o-chain-spiral-us.in").read_text()
    for old, value in (("celldm(1) = 12.0", f"celldm(1) = {12.0 * scale!r}"),
                       ("ecutwfc = 25.0", f"ecutwfc = {25.0 / scale ** 2!r}"),
                       ("ecutrho = 200.0", f"ecutrho = {200.0 / scale ** 2!r}")):
        assert old in text
        text = text.replace(old, value)
    return text


def test_an_augmented_spiral_strains_its_displaced_table(pseudo_dir):
    """Under a strain the displaced table ``Q_ij(G - q)`` follows ``G - q``.

    The transverse augmentation charge of an ultrasoft spiral is the transform
    of ``Q_ij(G - q) e^{-i (G - q).tau}`` on the laboratory sphere, and a strain
    moves both ``G`` and ``q`` (held in lattice coordinates). Three things,
    with no SCF: at zero strain ``at_strain`` gives the constructor's charge;
    at an isotropic strain of one per cent it gives the charge of a fresh
    calculation built at the strained cell (:func:`_scaled_spiral`), which
    shares no code with the strain path beyond the table's assembly; and the
    unstrained table -- what ``copy.copy`` carried before the rebuild -- misses
    that charge by four orders more than the identity allows. The force and the
    stress on a two-atom chain against its supercell are in
    ``notes/incompat/spiral-forces.md``.
    """
    from defuqumat.io.pwin import parse_pw_input

    def calculation_of(text):
        system = build_system(parse_pw_input(text))
        pseudos = tuple(read_upf(pseudo_dir / s.pseudo_file)
                        for s in system.structure.species)
        return Calculation(system, pseudos)

    calculation = calculation_of(_scaled_spiral(1.0))
    assert calculation.cross_augmentation is not None
    nh = int(calculation.projectors.qq.shape[-1])
    rng = np.random.default_rng(7)
    pair = rng.normal(size=(1, nh, nh)) + 1j * rng.normal(size=(1, nh, nh))
    becsum = (jnp.asarray(pair + np.swapaxes(pair, -1, -2)),)

    def transverse(calc):
        return np.asarray(calc.cross_augmentation.charge(becsum))

    reference = transverse(calculation)
    same = transverse(calculation.at_strain(jnp.zeros((3, 3))))
    np.testing.assert_allclose(same, reference, rtol=0, atol=1e-12 * np.abs(reference).max())

    eps = 0.01
    fresh = calculation_of(_scaled_spiral(1.0 + eps))
    assert fresh.basis.dense.grid == calculation.basis.dense.grid
    # The same G-vectors, in an order that may differ where two have the same
    # ``|G - q|`` to round-off: compared in the order of their box index.
    mine = np.asarray(calculation.spiral_dense.fft_index)
    theirs = np.asarray(fresh.spiral_dense.fft_index)
    np.testing.assert_array_equal(np.sort(mine), np.sort(theirs))
    expected = transverse(fresh)[np.argsort(theirs)]
    strained = transverse(calculation.at_strain(eps * jnp.eye(3)))[np.argsort(mine)]
    reference = reference[np.argsort(mine)]
    scale = np.abs(expected).max()
    assert np.abs(strained - expected).max() < 1e-10 * scale
    # The table the strain used to carry unchanged, which a stress would have
    # differentiated at zero in silence.
    assert np.abs(reference - expected).max() > 1e-6 * scale


def test_the_strained_displaced_table_has_the_derivative_of_its_values(pseudo_dir):
    """A traced strain through ``at_strain`` gives the tangent of the concrete ones.

    The stress is a reverse pass through :meth:`~defuqumat.scf.driver.Calculation.at_strain`
    with the strain traced, which the test above never does: it calls the
    method with a concrete strain. Here the transverse augmentation charge of
    the ultrasoft spiral is pushed forward along a shear plus a stretch, in
    memory mode, where the displaced table is the scanned one, and held against
    a central difference of the same charge at two concrete strains. A traced
    ``q`` that reached the host (``|shift|`` read for the knots, the defect the
    ``shift_extent`` forwarding fixed) raises here, and a table that does not
    follow the strain at all fails the scale check. It is a consistency check
    of the tangent against the values, so a wrong but smooth shift (the
    unstrained ``spiral_qcart``, or ``q @ bg.T``) passes it; the two
    fresh-cell tests around it are what catch those. No SCF.
    """
    from defuqumat.io.pwin import parse_pw_input

    system = build_system(parse_pw_input(_scaled_spiral(1.0)))
    pseudos = tuple(read_upf(pseudo_dir / s.pseudo_file) for s in system.structure.species)
    calculation = Calculation(system, pseudos, memory_mode="memory")
    assert calculation.cross_augmentation is not None
    nh = int(calculation.projectors.qq.shape[-1])
    rng = np.random.default_rng(11)
    pair = rng.normal(size=(1, nh, nh)) + 1j * rng.normal(size=(1, nh, nh))
    becsum = (jnp.asarray(pair + np.swapaxes(pair, -1, -2)),)
    direction = jnp.asarray([[0.3, 0.2, -0.1], [0.2, -0.4, 0.5], [-0.1, 0.5, 1.0]])

    def charge(t):
        return calculation.at_strain(t * direction).cross_augmentation.charge(becsum)

    _, tangent = jax.jvp(charge, (jnp.asarray(0.0),), (jnp.asarray(1.0),))
    h = 1.0e-4
    difference = (np.asarray(charge(jnp.asarray(h))) - np.asarray(charge(jnp.asarray(-h)))) / (2 * h)
    scale = np.abs(difference).max()
    assert scale > 1e-3
    assert np.abs(np.asarray(tangent) - difference).max() < 1e-6 * scale


def test_a_sheared_spiral_strains_its_displaced_table_as_a_fresh_cell(pseudo_dir):
    """A shear, not only a stretch: the strained table is a fresh calculation's.

    The isotropic test above cannot see the order of ``q @ bg``: on the
    orthorhombic chain with ``q`` along ``b3`` the reciprocal cell stays
    diagonal under an isotropic strain, and ``q @ bg.T`` gives the same shift
    (measured: that transposition passed every fast test). Here the two-oxygen
    chain is strained by a shear plus a stretch and held against a calculation
    built from scratch at the strained cell (``ibrav = 0``, the atoms carried in
    crystal coordinates), compared on the G-vectors the two laboratory spheres
    share, since the transverse charge at one ``G`` depends on that ``G``, on
    ``q`` and on the atoms alone. No SCF.
    """
    from defuqumat.io.pwin import parse_pw_input

    text = (CASES / "o2-chain-spiral-us.in").read_text()

    def calculation_of(source):
        system = build_system(parse_pw_input(source))
        pseudos = tuple(read_upf(pseudo_dir / s.pseudo_file)
                        for s in system.structure.species)
        return Calculation(system, pseudos)

    calculation = calculation_of(text)
    strain = 0.01 * np.array([[0.3, 0.2, -0.1], [0.2, -0.4, 0.5], [-0.1, 0.5, 1.0]])
    deformation = np.eye(3) + strain
    at = np.asarray(calculation.system.cell.at) @ deformation.T
    positions = np.asarray(calculation.system.structure.positions) @ deformation.T
    header = "ibrav = 6, celldm(1) = 9.0, celldm(3) = 0.57777777777778,"
    assert header in text
    sheared = text.replace(header, "ibrav = 0,")
    start = sheared.index("ATOMIC_POSITIONS bohr")
    end = sheared.index("K_POINTS")
    sheared = (sheared[:start]
               + "CELL_PARAMETERS bohr\n"
               + "".join(f" {x:.15f} {y:.15f} {z:.15f}\n" for x, y, z in at)
               + "ATOMIC_POSITIONS bohr\n"
               + "".join(f" O {x:.15f} {y:.15f} {z:.15f}\n" for x, y, z in positions)
               + sheared[end:])
    fresh = calculation_of(sheared)
    assert fresh.basis.dense.grid == calculation.basis.dense.grid

    # ``qq`` is over every projector of the cell, two atoms of one species.
    nh = int(calculation.projectors.qq.shape[-1]) // 2
    rng = np.random.default_rng(5)
    pair = rng.normal(size=(2, nh, nh)) + 1j * rng.normal(size=(2, nh, nh))
    becsum = (jnp.asarray(pair + np.swapaxes(pair, -1, -2)),)
    mine = np.asarray(calculation.spiral_dense.fft_index)
    theirs = np.asarray(fresh.spiral_dense.fft_index)
    common, in_mine, in_theirs = np.intersect1d(mine, theirs, return_indices=True)
    assert len(common) > 0.99 * len(mine)
    strained = np.asarray(calculation.at_strain(jnp.asarray(strain))
                          .cross_augmentation.charge(becsum))[in_mine]
    expected = np.asarray(fresh.cross_augmentation.charge(becsum))[in_theirs]
    unstrained = np.asarray(calculation.cross_augmentation.charge(becsum))[in_mine]
    scale = np.abs(expected).max()
    assert np.abs(strained - expected).max() < 1e-10 * scale
    assert np.abs(unstrained - expected).max() > 1e-6 * scale


def test_a_moved_spiral_cell_keeps_both_spheres(pseudo_dir):
    """``at_cell`` on a spiral: the shifted list, ``q`` and ``|k +- q/2 + G|^2`` at the new cell.

    Against a fresh calculation built at the scaled cell with both cutoffs
    scaled (:func:`_scaled_spiral`), which has the same spheres. ``at_cell``
    used to put the unshifted list on ``basis_kpoints``, from which the next
    ``at_positions`` builds ``wfcU``: half the rows, at ``k`` for both
    components. The whole moved calculation against the fresh one -- energy,
    force, stress and the SCF from scratch, with DFT+U -- is
    ``notes/incompat/spiral-forces-harness/atcell.py``.
    """
    from defuqumat.io.pwin import parse_pw_input

    def calculation_of(text):
        system = build_system(parse_pw_input(text))
        pseudos = tuple(read_upf(pseudo_dir / s.pseudo_file)
                        for s in system.structure.species)
        return Calculation(system, pseudos)

    calculation = calculation_of(_scaled_spiral(1.0))
    scale = 1.02
    fresh = calculation_of(_scaled_spiral(scale))
    moved = calculation.at_cell(jnp.asarray(fresh.system.cell.at))

    def in_bohr(calc, kpoints):
        return np.asarray(kpoints.coords) * float(calc.system.cell.tpiba)

    assert moved.basis_kpoints.nk == 2 * moved.system.kpoints.nk
    np.testing.assert_allclose(in_bohr(moved, moved.basis_kpoints),
                               in_bohr(fresh, fresh.basis_kpoints), rtol=0, atol=1e-12)
    np.testing.assert_allclose(moved.spiral_qcart, fresh.spiral_qcart, rtol=0, atol=1e-13)
    mask = np.asarray(calculation.basis.planewaves.mask)
    for row in range(mask.shape[0]):
        np.testing.assert_allclose(
            np.sort(np.asarray(moved.kinetic)[row][mask[row]]),
            np.sort(np.asarray(fresh.kinetic)[row][np.asarray(fresh.basis.planewaves.mask)[row]]),
            rtol=1e-12, atol=1e-12)


def test_a_norm_conserving_spiral_strains_both_spheres(pseudo_dir):
    """Under a strain the two spheres stay at ``k + q/2`` and ``k - q/2``.

    ``q`` is held in lattice coordinates, so an isotropic strain ``eps``
    scales every ``|k +- q/2 + G|^2`` by ``(1 + eps)^-2``, and at zero strain
    the rebuilt table is the unstrained one: the two halves are not swapped and
    neither loses its shift.
    """
    system = build_system(read_pw_input(CASES / "h-chain-spiral.in"))
    pseudos = tuple(read_upf(pseudo_dir / s.pseudo_file) for s in system.structure.species)
    calculation = Calculation(system, pseudos)
    assert calculation.spiral
    mask = np.asarray(calculation.basis.planewaves.mask)
    same = np.asarray(calculation.at_strain(jnp.zeros((3, 3))).kinetic)
    np.testing.assert_allclose(same[mask], np.asarray(calculation.kinetic)[mask],
                               rtol=1e-13, atol=1e-13)
    eps = 0.01
    strained = np.asarray(calculation.at_strain(eps * jnp.eye(3)).kinetic)
    np.testing.assert_allclose(strained[mask],
                               np.asarray(calculation.kinetic)[mask] / (1 + eps) ** 2,
                               rtol=1e-12, atol=1e-12)


def test_the_decomposition_is_refused_on_a_pool_store_before_the_total(pseudo_dir):
    """``terms=True`` is one ``jacfwd`` over every k-point, which a pool does not hold.

    It failed with a TypeError inside the jit, after the total had been paid
    for (audit 2026-11-20b #25). The total on the same pool store, one pool
    holding every row, still runs and is the whole set's.
    """
    from defuqumat.parallel import PoolStore

    calculation, state = _silicon(pseudo_dir)
    whole = np.asarray(state.wavefunctions)
    nk = whole.shape[1]
    pooled = FrozenState(
        wavefunctions=PoolStore(whole, np.arange(nk), nk),
        weights=state.weights, eigenvalues=state.eigenvalues,
    )
    with pytest.raises(NotImplementedError, match=r"terms=True\) is not available with k-point pools"):
        compute_stress(calculation, pooled, terms=True)

    np.testing.assert_allclose(compute_stress(calculation, pooled).tensor,
                               compute_stress(calculation, state).tensor,
                               rtol=0, atol=1e-14)
