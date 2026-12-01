"""The plane-wave side of the force theorem (``defuqumat/workflows/exchange.py``): the
overlap of the two channels, the refusals, the basis bounds and the facade.

The magnet of these tests is not a physics case. Silicon at ``nspin = 2`` with no moment
gives two channels that hold the same states up to the rotation each solve leaves inside a
multiplet, so ``S(R)`` must be the identity: a set against itself could not fail on the
band indexing between the channels or on rule D4, and this case can. Silicon held at a
moment by ``tot_magnetization`` gives two channels that differ, for the basis bound. The
first run on a real magnet is FeO, in the slow file ``tests/regression/test_exchange_feo.py``.
"""

from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
import pytest

import defuqumat  # noqa: F401
from defuqumat.workflows.exchange import (
    ExchangeBasisError,
    exchange_from_wannier,
    require_an_exchange_regime,
    spin_overlap,
)

PSEUDO = Path(__file__).resolve().parents[1] / "data" / "pseudo"
PROJECTIONS = ["f=0,0,0:sp3", "f=-0.75,0.25,0.25:sp3"]   # the second site one cell away


@pytest.fixture(autouse=True)
def _drop_compiled_code():
    yield
    jax.clear_caches()


def _silicon(extra):
    from defuqumat import Calculator

    return Calculator.from_keywords(
        lattice="fcc", a=5.398, pseudos={"Si": "Si.pz-vbc.UPF"},
        atoms=[("Si", (0, 0, 0)), ("Si", (0.25, 0.25, 0.25))], pseudo_dir=PSEUDO,
        ecut=163.3, kmesh=(2, 2, 2), spin="collinear", smearing=0.1, nbands=12,
        announce=False, qe={"system": {"nosym": True, **extra}})


@pytest.fixture(scope="module")
def unpolarized():
    """The down channel is solved to a looser threshold, so that its states are not the up
    ones bit for bit: inside the triplet at Gamma they are turned by 2.3e-4."""
    calc = _silicon({"starting_magnetization(1)": 0.0})
    result = calc.get_scf(conv_thr=1e-11)
    assert result.converged
    sets = [calc.get_wannier(8, PROJECTIONS, spin=s, num_bands=8, keep_states=True,
                             engine_options=dict(num_iter=0), conv_thr=thr)
            for s, thr in ((0, 1e-10), (1, 1e-6))]
    return calc, result, sets


def test_the_overlap_of_two_equal_channels_is_the_identity(unpolarized):
    """``S(R) = delta_R0 1`` to the threshold of the solve, with a site in another cell;
    the functions of that site carry ``function_cells`` (1, 0, 0) or its image."""
    _, _, (up, down) = unpolarized
    assert np.any(up.function_cells)
    s = spin_overlap(up, down)
    grid = [tuple(g) for g in np.rint(up.kpoints * up.divisions).astype(int) % up.divisions]
    origin = grid.index((0, 0, 0))
    eye = np.zeros_like(s)
    eye[origin] = np.eye(8)
    # measured: 8.5e-8 (one sample); 1.2e-15 with both channels at 1e-10, bit-identical
    assert np.abs(s - eye).max() < 1e-6
    rotation = np.asarray(up.states.overlap_with(down.states, 0, 0))[1:4, 1:4]
    assert np.abs(rotation - np.diag(np.diag(rotation))).max() > 1e-5
    # the guard: the bands of the down set read in the reverse order (1.35)
    import dataclasses
    reversed_bands = dataclasses.replace(down, u_matrix=down.u_matrix[:, ::-1, :])
    assert np.abs(spin_overlap(up, reversed_bands) - eye).max() > 0.5


def test_a_site_with_no_moment_is_refused(unpolarized):
    """The unpolarized cell has no moment: no atom can be a site."""
    calc, result, (up, down) = unpolarized
    with pytest.raises(ValueError, match="min_moment"):
        exchange_from_wannier(up, down, fermi_energy=result.fermi_energy,
                              degauss=calc.system.degauss, smearing=calc.system.smearing,
                              sites=[0, 1], max_band_distance=None)


def test_the_sets_must_be_the_two_channels_with_their_states(unpolarized):
    calc, result, (up, down) = unpolarized
    with pytest.raises(ValueError, match="same channel"):
        exchange_from_wannier(up, up, fermi_energy=result.fermi_energy,
                              degauss=calc.system.degauss, smearing=calc.system.smearing,
                              max_band_distance=None)
    bare = calc.get_wannier(8, PROJECTIONS, spin=1, num_bands=8,
                            engine_options=dict(num_iter=0))
    with pytest.raises(ValueError, match="keep_states"):
        spin_overlap(up, bare)


@pytest.fixture(scope="module")
def held():
    calc = _silicon({"starting_magnetization(1)": 0.5, "tot_magnetization": 0.4})
    result = calc.get_scf(conv_thr=1e-11)
    assert result.converged
    sets = [calc.get_wannier(8, PROJECTIONS, spin=s, num_bands=8, keep_states=True,
                             engine_options=dict(num_iter=0)) for s in (0, 1)]
    return calc, result, sets


def test_a_basis_above_a_bound_is_refused_with_its_numbers(held):
    """The bound on the overlap, made tight: the error names the number, the bound and the
    keyword, and the same call with the bound raised runs and records it."""
    calc, result, (up, down) = held
    level = float(result.fermi_energy_up)
    with pytest.raises(ExchangeBasisError, match="overlap of the up and the down"):
        exchange_from_wannier(up, down, fermi_energy=level, degauss=calc.system.degauss,
                              smearing=calc.system.smearing, max_overlap_distance=0.0,
                              max_offsite_splitting=np.inf, min_moment=0.0,
                              max_band_distance=None)
    # the moment check comes first, so the bound is reached only with it relaxed
    r = exchange_from_wannier(up, down, fermi_energy=level, degauss=calc.system.degauss,
                              smearing=calc.system.smearing, max_overlap_distance=np.inf,
                              max_offsite_splitting=np.inf, min_moment=0.0,
                              max_band_distance=None)
    assert r.bounds["overlap_distance"] == np.inf
    assert np.all(r.overlap_distance > 0)
    assert np.abs(r.closure.sum(axis=1) - 1.0).max() < 1e-8
    # silicon has no ligand: no ligand share and no warning about it
    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        exchange_from_wannier(up, down, fermi_energy=level, degauss=calc.system.degauss,
                              smearing=calc.system.smearing, min_moment=0.0, max_band_distance=None)
    assert not [w for w in caught if "ligand share" in str(w.message)]
    assert not np.any(r.model.ligand_share)
    # one block turned alone = the bonds + what no site turns, identically, for both vertices
    assert r.vertex == "bond"
    for result in (r, exchange_from_wannier(up, down, fermi_energy=level, degauss=calc.system.degauss,
                                            smearing=calc.system.smearing, min_moment=0.0,
                                            max_band_distance=None, vertex="onsite")):
        balance = result.torque_balance()
        scale = np.abs(balance["one_block"]).max()
        assert np.abs(balance["one_block"] - balance["bonds"] - balance["remainder"]).max() < 1e-8 * scale


def test_the_interpolated_sum_on_the_wannier_mesh_is_the_direct_one(held):
    """``kmesh`` equal to the Wannier mesh goes through the interpolation of ``H(R)`` with
    its Wigner-Seitz images and finds the level again at the model's count: it must give
    the direct sum's ``J`` to 1e-10 relative."""
    calc, result, (up, down) = held
    common = dict(fermi_energy=float(result.fermi_energy_up), degauss=calc.system.degauss,
                  smearing=calc.system.smearing, max_overlap_distance=np.inf,
                  max_offsite_splitting=np.inf, min_moment=0.0, max_band_distance=None)
    direct = exchange_from_wannier(up, down, **common)
    again = exchange_from_wannier(up, down, kmesh=up.divisions, **common)
    scale = np.abs(direct.couplings).max()
    # measured: 0.0, the level found again to the bit (one sample)
    assert np.abs(again.couplings - direct.couplings).max() < 1e-10 * scale
    assert again.fermi_energy == pytest.approx(direct.fermi_energy, abs=1e-10)


def test_the_band_distance_is_not_skipped_silently(held):
    """eta_2 is the bound in force: without direct bands the call is refused unless the
    bound is lifted by name."""
    calc, result, (up, down) = held
    with pytest.raises(ValueError, match="max_band_distance=None"):
        exchange_from_wannier(up, down, fermi_energy=float(result.fermi_energy_up),
                              degauss=calc.system.degauss, smearing=calc.system.smearing,
                              min_moment=0.0)


def test_a_minimisation_is_refused_by_name(unpolarized):
    """``num_iter > 0`` turns the two channels apart, and no number in force sees it: refused
    before any Wannier run unless ``accept_minimisation=True``."""
    calc, _, _ = unpolarized
    with pytest.raises(ExchangeBasisError, match="accept_minimisation=True"):
        calc.get_exchange(8, PROJECTIONS, num_bands=8, engine_options=dict(num_iter=50))


def test_two_fermi_levels_are_refused_by_the_facade(held):
    calc, _, _ = held
    with pytest.raises(NotImplementedError, match="two Fermi levels"):
        calc.get_exchange(8, PROJECTIONS, num_bands=8, band_check_points=0)


def _fake(**system):
    base = dict(nspin=2, lspinorb=False, noncolin=False, spiral_q=None,
                constrained_magnetization="none", use_spinflip=False)
    base.update(system)
    base.setdefault("two_fermi_energies", False)
    base.setdefault("occupations", "smearing")
    return SimpleNamespace(system=SimpleNamespace(**base), spiral=False, magnetic_field=None)


@pytest.mark.parametrize("change, match", [
    (dict(spiral_q=(0.1, 0, 0)), "spin spiral"),
    (dict(lspinorb=True, noncolin=True), "spin-orbit coupling"),
    (dict(noncolin=True), "noncollinear reference"),
    (dict(nspin=1), "nspin = 2"),
    (dict(constrained_magnetization="total"), "constrained moment"),
])
def test_each_refusal_fires_before_any_state(change, match):
    with pytest.raises((ValueError, NotImplementedError), match=match):
        require_an_exchange_regime(_fake(**change), ["Si:sp3"])


def test_a_field_and_the_automatic_projections_are_refused():
    fake = _fake()
    fake.magnetic_field = object()
    with pytest.raises(NotImplementedError, match="magnetic field"):
        require_an_exchange_regime(fake, ["Si:sp3"])
    for projections in ("auto", "scdm"):
        with pytest.raises(NotImplementedError, match="trial orbitals on atoms"):
            require_an_exchange_regime(_fake(), projections)


def test_a_group_that_swaps_the_spins_is_refused():
    fake = _fake(spin_flip=True, nosym=False,
                 symmetry_group=lambda nosym: SimpleNamespace(spin_flip=True))
    with pytest.raises(NotImplementedError, match="use_spinflip"):
        require_an_exchange_regime(fake, ["Si:sp3"])


# ---------------------------------------------------------------------------------------
# the second read of 2026-11-30 (notes/spin-orbital/stage5/REVIEW.md)


_OPEN = dict(max_overlap_distance=np.inf, max_offsite_splitting=np.inf, min_moment=0.0)


def _direct_on_the_mesh(calc, result, w):
    """A fixed-density solve at the points of the Wannier mesh, ``(2, nk, nbnd)`` Ry from the
    lowest band, as ``run_exchange`` builds it for its random points."""
    from defuqumat.system.kpoints import KPoints
    from defuqumat.workflows.nscf import fixed_density_bands

    points = np.asarray(w.kpoints, dtype=float)
    kpoints = KPoints.from_crystal(points, np.full(len(points), 1.0 / len(points)),
                                   calc.system.cell, precision=calc.system.kpoints.precision)
    _, _, energies = fixed_density_bands(calc.system, calc.pseudos, result.density,
                                         kpoints=kpoints, nbnd=18, conv_thr=1e-10)
    return points, np.asarray(energies, dtype=float)


def _excluded_sets(calc, result, num_bands, frozen):
    """The held silicon's two channels with the four valence bands excluded, eight sp3
    functions, projection only."""
    from defuqumat.units import RY_TO_EV

    extra = {}
    if frozen:
        extra["dis_froz"] = (None, float(result.fermi_energy_up) * RY_TO_EV + 3.5)
    return [calc.get_wannier(8, PROJECTIONS, spin=s, num_bands=num_bands,
                             exclude_bands=(1, 2, 3, 4), keep_states=True, symmetry=False,
                             engine_options=dict(num_iter=0, dis_num_iter=0), **extra)
            for s in (0, 1)]


@pytest.fixture(scope="module")
def full_rank(held):
    """Bands 5 to 14 with a frozen window: the basis of the band check, of full rank."""
    calc, result, _ = held
    return _excluded_sets(calc, result, 10, frozen=True)


def test_the_band_check_reads_the_kept_bands_under_exclude_bands(held, full_rank):
    """Finding 2. The four valence bands excluded, eight sp3 functions on bands 5 to 14
    (both cuts open at every mesh point), projection only with a frozen window up to
    ``E_F + 3.5`` eV, so that the model's bands that ``eta_2`` weighs are the kept bands on
    the mesh: ``eta_2`` taken at the mesh points is the solver's distance only. The columns
    of the direct solve must be the kept bands from 5; the old offset took them from 2 and
    read the band spacing. The basis passes every bound in force."""
    calc, result, _ = held
    up, down = full_rank
    assert up.excluded_bands == (1, 2, 3, 4) and up.solved_bands == 14
    r = exchange_from_wannier(up, down, fermi_energy=float(result.fermi_energy_up),
                              degauss=calc.system.degauss, smearing=calc.system.smearing,
                              direct_bands=_direct_on_the_mesh(calc, result, up),
                              max_band_distance=1e-3, sites=[0, 1], **_OPEN)
    # measured (REVIEW-FIXES.md): 8.0e-15 and 4.9e-15 eV; the old columns 6.81 and 7.09 eV
    assert max(r.band_distance) < 1e-4, r.band_distance
    assert r.imaginary < 1e-6 * np.abs(r.couplings).max()


def test_a_projection_that_lacks_rank_is_refused(held, full_rank):
    """Finding 1 of the read of the fixes: eight sp3 functions on bands 5 to 12 alone lack
    rank (a kept level the trial orbitals cannot reach), so the Loewdin step fills that
    direction from the noise of the solve and ``J`` carries an imaginary part of 3.6e-3 of
    its size. The bound on ``projection_rank`` refuses it before the sum, with the point and
    the number; bands 5 to 14 have full rank and pass (the test above)."""
    calc, result, _ = held
    up, down = _excluded_sets(calc, result, 8, frozen=False)
    # measured: see the fix log of REVIEW.md
    assert up.projection_rank < 1e-6
    assert min(w.projection_rank for w in full_rank) > 1e-2
    with pytest.raises(ExchangeBasisError, match="lacks rank at k"):
        exchange_from_wannier(up, down, fermi_energy=float(result.fermi_energy_up),
                              degauss=calc.system.degauss, smearing=calc.system.smearing,
                              max_band_distance=None, sites=[0, 1], **_OPEN)


def test_the_columns_of_the_direct_solve():
    """Finding 4 of the read of the fixes, the column choice on stand-in sets: an excluded
    band among the columns makes them not contiguous, and kept bands under the model
    (``below > 0``) move their start; a count under the model that changes with k gives
    ``None``."""
    from defuqumat.workflows.exchange import _direct_columns

    def stand_in(kept_energies, excluded, num_wann, solved):
        e = np.asarray(kept_energies, dtype=float)
        return SimpleNamespace(eigenvalues=e, kpoints=np.zeros((len(e), 3)),
                               excluded_bands=tuple(excluded), num_bands=e.shape[1],
                               num_wann=num_wann, solved_bands=solved)

    # solved bands 1 to 7, band 4 excluded; kept 1, 2, 3, 5, 6, 7; the model holds the
    # kept bands from the second on (one kept band under it)
    w = stand_in([[-5.0, 0.0, 1.0, 2.0, 3.0, 4.0]] * 2, (4,), 4, 7)
    model = np.array([[0.0, 1.0, 2.0, 3.0]] * 2)
    assert _direct_columns(w, model).tolist() == [1, 2, 4, 5]
    # no kept band under the model
    assert _direct_columns(w, np.array([[-5.0, 0.0, 1.0, 2.0]] * 2)).tolist() == [0, 1, 2, 4]
    # one point with a kept band under the model, one without
    assert _direct_columns(w, np.array([[0.0, 1.0, 2.0, 3.0], [-5.0, 0.0, 1.0, 2.0]])) is None


@pytest.fixture(scope="module")
def split_cells(held):
    """The held silicon on a Wannier mesh of 3 x 2 x 2 with the s of atom 0 at the origin and its p
    one cell away, so that the block of atom 0 has elements ``H(R = t_m - t_n)`` with
    ``t_m != t_n``, and the gauge phases ``exp(2 pi i k.t)`` are not real (on a mesh of 2
    they are +-1, and ``D = D^+``)."""
    calc, result, _ = held
    projections = ["f=0,0,0:s", "f=1,0,0:p", "f=-0.75,0.25,0.25:sp3"]
    sets = [calc.get_wannier(8, projections, spin=s, num_bands=8, divisions=(3, 2, 2),
                             keep_states=True, engine_options=dict(num_iter=0))
            for s in (0, 1)]
    return calc, result, sets


def test_the_turned_blocks_are_the_onsite_blocks_of_the_sets(held, split_cells):
    """Finding 5. ``Delta_a`` of the model, the block that the sum turns, is
    ``up.onsite(a) - down.onsite(a)``, which ``WannierFunctions.onsite`` reads from the
    hoppings at ``R = t_m - t_n`` by its own code: on the held sets, and on a set whose atom
    0 has its functions in two cells on a mesh of 3 x 2 x 2, where the home gauge and the sign of
    ``D`` are seen."""
    for calc, result, (up, down) in (held, split_cells):
        r = exchange_from_wannier(up, down, fermi_energy=float(result.fermi_energy_up),
                                  degauss=calc.system.degauss, smearing=calc.system.smearing,
                                  max_band_distance=None, sites=[0, 1], **_OPEN)
        for i, a in enumerate(r.sites):
            delta = up.onsite(a).matrix - down.onsite(a).matrix
            # measured: 2.5e-17 to 4.9e-17 Ry against max |Delta| 1.4e-2 (one sample each)
            assert np.abs(r.model.deltas[i] - delta).max() < 1e-12 * np.abs(delta).max()
    up = split_cells[2][0]
    assert up.function_cells[:4].tolist() == [[0, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0]]
    # the s-p elements of atom 0, read at R = -a1, are not zero, so the check sees them
    # (measured: 1.07e-2 Ry at most on the mesh of 3 x 2 x 2)
    assert np.abs(up.onsite(0).matrix[0, 1:]).max() > 1e-5


def test_a_smearing_width_with_no_name_is_refused(held):
    """Finding 8: ``degauss > 0`` with ``smearing=None`` is refused by name, not by an
    attribute error of the occupation code."""
    calc, result, (up, down) = held
    with pytest.raises(ValueError, match="no smearing name"):
        exchange_from_wannier(up, down, fermi_energy=float(result.fermi_energy_up),
                              degauss=calc.system.degauss, smearing=None,
                              max_band_distance=None, **_OPEN)


class _NoSCF(RuntimeError):
    pass


def _never_solved(calc, monkeypatch):
    """A calculator with no cached state whose SCF counts its calls and stops."""
    calls = []

    def get_scf(*args, **kwargs):
        calls.append(kwargs)
        raise _NoSCF("the SCF was entered")

    assert calc._scf is None
    monkeypatch.setattr(calc, "get_scf", get_scf)
    return calls


def test_a_minimisation_is_refused_before_the_scf(monkeypatch):
    """Finding 6: the ``num_iter`` refusal needs only the arguments, so it fires with no state
    cached and the SCF never entered; ``accept_minimisation=True`` passes the guard and
    reaches the SCF."""
    calc = _silicon({"starting_magnetization(1)": 0.5})
    calls = _never_solved(calc, monkeypatch)
    with pytest.raises(ExchangeBasisError, match="accept_minimisation=True"):
        calc.get_exchange(8, PROJECTIONS, num_bands=8, engine_options=dict(num_iter=50))
    assert calls == []
    with pytest.raises(_NoSCF):
        calc.get_exchange(8, PROJECTIONS, num_bands=8, engine_options=dict(num_iter=50),
                          accept_minimisation=True)
    assert len(calls) == 1


def _feo(**extra):
    """FeO of the guide under ``nosym``, U = 4.3 eV on Fe 3d, built and never run (at a low
    cutoff and one k-point, since only the guard reads it)."""
    from defuqumat import Calculator
    from defuqumat.units import RY_TO_EV

    system = {"starting_magnetization(1)": 0.0, "starting_magnetization(2)": 0.5,
              "starting_magnetization(3)": -0.5, "hubbard_occ(2,1)": 6.0,
              "hubbard_occ(3,1)": 6.0, "nosym": True}
    penalty = extra.pop("tensor_moment_penalty", None)
    if penalty is not None:
        system["tensor_moment_penalty"] = penalty
    return Calculator.from_keywords(
        lattice=8.19 * 0.529177210903 * np.array([[0.5, 0.5, 1.0], [0.5, 1.0, 0.5],
                                                  [1.0, 0.5, 0.5]]),
        atoms=[("O", (0.25,) * 3), ("O", (0.75,) * 3), ("Fe1", (0, 0, 0)), ("Fe2", (0.5,) * 3)],
        pseudos={"O": "O.pz-rrkjus.UPF", "Fe1": "Fe.pz-nd-rrkjus.UPF",
                 "Fe2": "Fe.pz-nd-rrkjus.UPF"}, pseudo_dir=PSEUDO,
        ecut=20.0 * RY_TO_EV, ecutrho=120.0 * RY_TO_EV, kmesh=(1, 1, 1),
        nbands=20, smearing=0.01 * RY_TO_EV, spin="collinear",
        hubbard={"U": {"Fe1-3d": 4.3, "Fe2-3d": 4.3}}, announce=False,
        qe={"system": system, "electrons": {"mixing_mode": "plain", "mixing_beta": 0.3}},
        **extra)


def test_a_held_orbital_order_is_refused_before_the_scf(monkeypatch):
    """Finding 4 (the user's decision of 2026-11-30): a state held by a ``TENSOR_MOMENTS``
    row or by ``with_orbital_constraint`` is refused before the SCF, with the reason of the
    real-time route; the same FeO without a constraint passes the guard."""
    from defuqumat.hubbard.orbitals import OrbitalBasis

    projections = ["Fe1:s;d", "Fe2:s;d", "O:p"]
    free = _feo()
    require_an_exchange_regime(free.calculation, projections)
    cubic = np.diag([1.0, 0.0, 0.0, 1.0, 0.0])
    basis = OrbitalBasis.from_calculation(free, reference={2: cubic, 3: cubic})
    held_by_doublet = free.with_orbital_constraint(basis, {2: (0, np.radians(25.0))},
                                                   penalty=0.7)
    held_by_card = _feo(tensor_moments=[("Fe1-3d", 2, 0, 2, 0, 0.5)],
                        tensor_moment_penalty=20.0)
    for calc in (held_by_doublet, held_by_card):
        assert calc.calculation.hubbard.constraints is not None
        calls = _never_solved(calc, monkeypatch)
        with pytest.raises(NotImplementedError, match="held by a constraint on the occupation"):
            calc.get_exchange(18, projections, num_bands=24)
        assert calls == []


def test_the_middle_of_the_gap_without_a_smearing():
    """Finding 6, and finding 2 of the read of the fixes: ``_gap_middle`` on stand-in sets.
    Fixed occupations fill ``spin_electron_counts(nelec, tot_magnetization)`` bands per
    channel, so an excluded band below, above or among the kept ones has a known filling;
    a held moment whose occupied states overlap the empty ones, and a count that is not
    whole, are refused. Tetrahedra take the pooled count and refuse a metal and an excluded
    band among the kept ones (also before the SCF, in the guard)."""
    from defuqumat.workflows.exchange import _gap_middle

    def sets(up, down, excluded=()):
        def one(e):
            e = np.asarray(e, dtype=float)
            return SimpleNamespace(eigenvalues=e, kpoints=np.zeros((len(e), 3)),
                                   excluded_bands=tuple(excluded), num_bands=e.shape[1],
                                   solved_bands=e.shape[1] + len(excluded))
        return one(up), one(down)

    def run(nelec, moment=None, occupations="fixed"):
        return SimpleNamespace(nelec=nelec, system=SimpleNamespace(
            occupations=occupations, tot_magnetization=moment))

    up = [[0.0, 1.0, 2.0, 3.0, 10.0, 11.0], [0.1, 1.1, 2.1, 3.1, 10.1, 11.1]]
    down = [[0.5, 1.5, 2.5, 3.5, 10.5, 11.5], [0.6, 1.6, 2.6, 3.6, 10.6, 11.6]]
    assert _gap_middle(run(8.0, 0.0), *sets(up, down)) == pytest.approx(6.8)
    # band 1 excluded below the set is full in both channels; band 7 above it is empty
    assert _gap_middle(run(10.0, 0.0), *sets(up, down, excluded=(1,))) == pytest.approx(6.8)
    assert _gap_middle(run(8.0, 0.0), *sets(up, down, excluded=(7,))) == pytest.approx(6.8)
    # band 3 excluded among the kept ones is full: the kept bands 1, 2, 4 are occupied
    assert _gap_middle(run(8.0, 0.0), *sets(up, down, excluded=(3,))) == pytest.approx(2.8)
    # a held moment of 2: 5 up and 3 down. A splitting smaller than the gap is refused ...
    with pytest.raises(NotImplementedError, match="constrained moment"):
        _gap_middle(run(8.0, 2.0), *sets(up, down))
    # ... and one larger than it is the run's occupations
    split_up = [[0.0, 1.0, 2.0, 3.0, 4.0, 11.0]] * 2
    split_dn = [[0.5, 1.5, 2.5, 10.5, 11.5, 12.5]] * 2
    assert _gap_middle(run(8.0, 2.0), *sets(split_up, split_dn)) == pytest.approx(7.25)
    with pytest.raises(NotImplementedError, match="not whole"):
        _gap_middle(run(8.5, 0.0), *sets(up, down))
    # tetrahedra: the insulator passes, a metal and a band among the kept ones are refused
    assert _gap_middle(run(8.0, None, "tetrahedra"), *sets(up, down)) == pytest.approx(6.8)
    metal_up = [[0.0, 1.0, 10.0], [0.0, 3.0, 10.0]]
    metal_dn = [[0.5, 1.5, 10.5], [0.5, 3.5, 10.5]]
    with pytest.raises(NotImplementedError, match="on a metal"):
        _gap_middle(run(3.0, None, "tetrahedra"), *sets(metal_up, metal_dn))
    with pytest.raises(NotImplementedError, match="excluded band among the kept"):
        _gap_middle(run(8.0, None, "tetrahedra"), *sets(up, down, excluded=(3,)))
    with pytest.raises(NotImplementedError, match="excluded band among the kept"):
        require_an_exchange_regime(_fake(occupations="tetrahedra"), ["Si:sp3"],
                                   exclude_bands=(3,), num_bands=6)
    require_an_exchange_regime(_fake(occupations="tetrahedra"), ["Si:sp3"],
                               exclude_bands=(1,), num_bands=6)
    require_an_exchange_regime(_fake(), ["Si:sp3"], exclude_bands=(3,), num_bands=6)


def test_a_result_with_no_model_has_no_vertex(held, tmp_path):
    """Finding 8: ``vertex`` is ``None`` when the result holds no model, not ``"onsite"``."""
    import dataclasses

    calc, result, (up, down) = held
    r = exchange_from_wannier(up, down, fermi_energy=float(result.fermi_energy_up),
                              degauss=calc.system.degauss, smearing=calc.system.smearing,
                              max_band_distance=None, **_OPEN)
    assert r.vertex == "bond"
    bare = dataclasses.replace(r, model=None)
    assert bare.vertex is None
    bare.write(tmp_path / "bonds.txt")
    assert "# vertex: not recorded" in (tmp_path / "bonds.txt").read_text()
    # num_iter = None is projection only, not a TypeError
    require_an_exchange_regime(_fake(), ["Si:sp3"], dict(num_iter=None))
