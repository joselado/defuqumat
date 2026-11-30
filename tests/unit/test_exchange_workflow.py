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
