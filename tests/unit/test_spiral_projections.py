"""The atomic projections of a spin spiral, without an SCF (P203).

A spiral state is ``(U_up e^{i(k+q/2).r}, U_dn e^{i(k-q/2).r})``, so its up
component is projected on the orbitals of the sphere of ``k + q/2`` and its
down component on those of ``k - q/2``. Written in the commensurate supercell,
the same state is an ordinary spinor, and its projection on the orbitals of the
atom in cell ``R`` is the spiral's: the same ``|c_up|^2`` and ``|c_dn|^2`` in
every cell (times ``1/N``), and the cross block ``conj(c_up) c_dn`` turned by
``exp(-i q.R)``. The identities here are taken on random states, embedded in the
supercell's sphere by their ``k + G`` vectors, so the two sides share no code
beyond the orbital builder, and each identity has an arm that must miss.

The wedge of the spin space group, the curves and everything that needs a ground
state are ``tests/regression/test_spiral_pdos.py`` (slow). The plan, the
inventory and the measured numbers are ``notes/incompat/pdos-spiral-soc.md``.
"""

import copy
import functools
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from defuqumat.io.pwin import parse_pw_input
from defuqumat.projwfc.projections import (
    atomic_orbitals, atomic_projections, calculation_channels, spin_columns,
)
from defuqumat.pseudo import read_upf
from defuqumat.scf.driver import Calculation
from defuqumat.system.builder import build_system
from defuqumat.system.kpoints import KPoints

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]
PSEUDO = ROOT / "data" / "pseudo"
QE = ROOT / "data" / "qe"

#: The pairs of a spiral at ``q = b3/4`` and its four-cell supercell. Both atoms
#: of each chain are off the origin, so the structure factor of each sphere is
#: in play; the oxygen pair carries ``S`` (ultrasoft, and PAW by the swap). The
#: oxygen cutoffs are lowered on both sides, chosen for cost: the embedding is
#: an identity at any cutoff.
CHEAP = (("ecutwfc = 25.0, ecutrho = 200.0", "ecutwfc = 15.0, ecutrho = 120.0"),)
PAIRS = {
    "h2": ("h2-chain-spiral.in", "h2-chain-4cell.in", ()),
    "o2-us": ("o2-chain-spiral-us.in", "o2-chain-4cell-us.in", CHEAP),
    "o2-paw": ("o2-chain-spiral-us.in", "o2-chain-4cell-us.in",
               CHEAP + (("O.pz-rrkjus.UPF", "O.pz-kjpaw.UPF"),)),
}


@pytest.fixture(autouse=True)
def _clear_compiled():
    yield
    jax.clear_caches()


def _text(name, swaps=(), edit=None):
    text = (QE / name).read_text()
    for old, new in swaps:
        assert old in text, old
        text = text.replace(old, new)
    if edit:
        text = edit(text)
    return text


def _calculation_from(text, **options):
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    return Calculation(system, pseudos, **options)


@functools.lru_cache(maxsize=2)
def _pair(name):
    spiral_in, supercell_in, swap = PAIRS[name]
    return (_calculation_from(_text(spiral_in, swap)),
            _calculation_from(_text(supercell_in, swap)))


def _random_states(calc, nbnd=5, seed=0):
    """``(nk, nbnd, 2 npwx)`` normalised random spinors on a spiral's two spheres."""
    nk = calc.system.kpoints.nk
    mask = np.asarray(calc.basis.planewaves.mask)  # (2 nk, npwx) for a spiral
    rng = np.random.default_rng(seed)
    npwx = calc.basis.planewaves.npwx
    psi = (rng.standard_normal((nk, nbnd, 2 * npwx))
           + 1j * rng.standard_normal((nk, nbnd, 2 * npwx)))
    spheres = np.concatenate([mask[:nk], mask[nk:]], axis=1) if calc.spiral \
        else np.concatenate([mask, mask], axis=1)
    psi = psi * spheres[:, None, :]
    return psi / np.linalg.norm(psi, axis=-1, keepdims=True)


def _embed(spiral, supercell, psi):
    """The spiral's states written on the supercell's one k-point, by ``k + G``."""
    nk = spiral.system.kpoints.nk
    npwx = spiral.basis.planewaves.npwx
    kpg = np.asarray(spiral.basis.planewaves.kplusg(
        spiral.basis.smooth, spiral.basis_kpoints, spiral.system.cell))
    kpg_sc = np.asarray(supercell.basis.planewaves.kplusg(
        supercell.basis.smooth, supercell.basis_kpoints, supercell.system.cell))
    mask = np.asarray(spiral.basis.planewaves.mask)
    mask_sc = np.asarray(supercell.basis.planewaves.mask)
    assert kpg_sc.shape[0] == 1, "one supercell k-point expected"
    npwx_sc = supercell.basis.planewaves.npwx
    key = lambda v: tuple(np.round(v * 1.0e6).astype(np.int64))
    where = {key(v): i for i, v in enumerate(kpg_sc[0]) if mask_sc[0, i]}
    nb = psi.shape[1]
    out = np.zeros((nk * nb, 2 * npwx_sc), complex)
    for ik in range(nk):
        for half, row in ((0, ik), (1, nk + ik)):
            for ig in np.flatnonzero(mask[row]):
                out[ik * nb:(ik + 1) * nb, half * npwx_sc + where[key(kpg[row, ig])]] = \
                    psi[ik, :, half * npwx + ig]
    np.testing.assert_allclose(np.linalg.norm(out, axis=-1), 1.0, atol=1e-12)
    return out


def _columns(spiral, supercell):
    """For each supercell atom ``R nat + a``: the (spiral, supercell) up and down columns."""
    nat = spiral.system.structure.nat
    ch = calculation_channels(spiral)
    ch_sc = calculation_channels(supercell)
    pairs = []
    for c in ch:
        for a_sc in range(supercell.system.structure.nat):
            cell, a = divmod(a_sc, nat)
            if a != c.atom:
                continue
            match = next(d for d in ch_sc if d.atom == a_sc and d.s_z == c.s_z
                         and (d.wfc, d.l, d.m) == (c.wfc, c.l, c.m))
            pairs.append((cell, c, match))
    return pairs


def _spliced_by_hand(calc, kind, exchange=False, no_s=False):
    """The spiral's orbitals built and spliced here, with the two wrong arms."""
    from defuqumat.hubbard.projectors import build_atomic_projectors

    nk = calc.system.kpoints.nk
    npwx = calc.basis.planewaves.npwx
    overlap = (lambda psi, ik: psi) if no_s else calc._spinor_overlap
    built = np.asarray(build_atomic_projectors(
        calc.pseudos, calc.system.structure, calc.system.cell, calc.basis.smooth,
        calc.basis.planewaves, calc.basis_kpoints, overlap, kind=kind,
        noncolin=True, spinor_basis="updown"))
    up, down = (built[nk:], built[:nk]) if exchange else (built[:nk], built[nk:])
    return np.concatenate([up[:, :npwx], down[:, npwx:]], axis=1)


@pytest.mark.parametrize("kind", ["ortho-atomic", "atomic"])
@pytest.mark.parametrize("name", [
    "h2", "o2-us", pytest.param("o2-paw", marks=pytest.mark.slow)])
def test_a_spiral_state_projects_as_its_supercell_embedding(name, kind):
    """``N |c_sc|^2 = |c|^2`` on both spins and every cell, through the public route.

    Random spinors are conical, so both diagonal blocks are exercised. Two arms on
    the spiral side must miss: the orbitals of the other sphere for each component
    (the rows of the splice exchanged), and ``S = 1`` on the augmented datasets,
    since the embedding cannot tell ``S`` absent on both sides from ``S`` applied.
    """
    spiral, supercell = _pair(name)
    assert spiral.spiral and not supercell.spiral and not spiral.use_symmetry
    nk = spiral.system.kpoints.nk
    n = supercell.system.structure.nat // spiral.system.structure.nat
    psi = _random_states(spiral)
    psi_sc = _embed(spiral, supercell, psi)
    weights = atomic_projections(spiral, jnp.asarray(psi)[None], kind=kind)[0]
    weights_sc = atomic_projections(supercell, jnp.asarray(psi_sc)[None, None],
                                    kind=kind)[0, 0]  # (ncol_sc, nk nb)
    nb = psi.shape[1]
    largest = weights.max()
    worst = 0.0
    arms = {"other sphere": _spliced_by_hand(spiral, kind, exchange=True)}
    if spiral.is_ultrasoft:
        arms["S = 1"] = _spliced_by_hand(spiral, kind, no_s=True)
    misses = dict.fromkeys(arms, 0.0)
    wrong = {arm: np.abs(np.einsum("kgi,kbg->kib", phi.conj(), psi)) ** 2
             for arm, phi in arms.items()}
    for cell, c, d in _columns(spiral, supercell):
        for ik in range(nk):
            sc = n * weights_sc[d.index, ik * nb:(ik + 1) * nb]
            worst = max(worst, np.abs(sc - weights[ik, c.index]).max())
            for arm in arms:
                misses[arm] = max(misses[arm], np.abs(sc - wrong[arm][ik, c.index]).max())
    # Measured 1.4e-16 to 2.6e-17 of a largest 4.5e-3 (ortho-atomic).
    print(f"{name} {kind}: worst {worst:.2e} of {largest:.2e}, arms", misses)
    assert worst < 1e-13 * max(1.0, largest / 1e-3)
    for arm, miss in misses.items():
        assert miss > 1e-2 * largest, (arm, miss, largest)
    # The orbitals the public route projects on are the splice by hand.
    np.testing.assert_allclose(np.asarray(atomic_orbitals(spiral, kind)),
                               _spliced_by_hand(spiral, kind), atol=1e-14)


@pytest.mark.parametrize("name, swaps", [
    ("h2-chain-spiral.in", ()),
    pytest.param("o2-chain-spiral-us.in", CHEAP, marks=pytest.mark.slow),
], ids=["h2", "o2-us"])
def test_a_zero_spiral_projects_as_the_plain_noncollinear_run(name, swaps):
    """At ``q = 0`` the two spheres are the plain one, so the projections are too.

    Weak by design (a mix-up of rows cannot show on identical spheres), and it is
    the one check ``norm-atomic`` gets, whose normalisation depends on the cell.
    """
    zero = _text(name, swaps).replace("spiral_q(3) = 0.25", "spiral_q(3) = 0.0")
    plain = _text(name, swaps).replace(
        "    spiral_q(1) = 0.0, spiral_q(2) = 0.0, spiral_q(3) = 0.25\n", "")
    spiral, ordinary = _calculation_from(zero), _calculation_from(plain)
    assert spiral.spiral and not ordinary.spiral
    nk = spiral.system.kpoints.nk
    np.testing.assert_array_equal(np.asarray(spiral.basis.planewaves.mask)[:nk],
                                  np.asarray(ordinary.basis.planewaves.mask))
    psi = jnp.asarray(_random_states(ordinary))[None]
    for kind in ("ortho-atomic", "atomic", "norm-atomic"):
        np.testing.assert_allclose(
            atomic_projections(spiral, psi, kind=kind),
            atomic_projections(ordinary, psi, kind=kind), atol=1e-13)


def test_blocks_and_a_host_store_give_the_whole_build(monkeypatch):
    """Memory mode builds a spiral's orbitals a block of k-points at a time.

    A host (numpy) store, blocks of one, two and three k-points (three pads its
    last block with a repeat), against the whole build. The number of blocks is
    asserted, or one whole block would pass in silence.
    """
    import defuqumat.projwfc.projections as projections

    spiral, _ = _pair("h2")
    psi = _random_states(spiral)[None]
    whole = atomic_projections(spiral, jnp.asarray(psi))
    walked = copy.copy(spiral)
    walked.memory_mode = "memory"
    walked.k_batch = 1
    nk = spiral.system.kpoints.nk
    ncol = len(calculation_channels(spiral))
    per_k = 2 * spiral.basis.planewaves.npwx * ncol * 16 * 2
    seen = []
    original = walked.at_rows

    def counting(rows):
        seen.append(len(rows))
        return original(rows)

    walked.at_rows = counting
    for size, blocks in ((1, 4), (2, 2), (3, 2)):
        seen.clear()
        monkeypatch.setattr(projections, "PROJECTOR_BLOCK_BYTES", size * per_k)
        out = atomic_projections(walked, np.asarray(psi))
        assert len(seen) == blocks and all(n == size for n in seen), (size, seen)
        np.testing.assert_allclose(out, whole, atol=1e-14)
    assert nk == 4


def test_the_site_spin_from_a_streamed_store_is_the_whole_build(monkeypatch):
    """The site angular momenta of a spiral walk the k-points in blocks too.

    Each block is built on ``at_rows(rows)``, whose basis list is ``rows`` then
    ``nk + rows``, so the up and down orbitals are split at the block's own row
    count; split at the whole set's ``nk`` they would read the wrong sphere.
    """
    import types

    import defuqumat.projwfc.projections as projections
    from defuqumat.projwfc.angular_momentum import angular_momenta

    spiral, _ = _pair("h2")
    psi, _, wg = _random_pdos_inputs(spiral)
    whole = angular_momenta(spiral, types.SimpleNamespace(wavefunctions=psi, occupations=wg))
    walked = copy.copy(spiral)
    walked.memory_mode = "memory"
    walked.k_batch = 1
    rows_seen = []
    original = walked.at_rows
    walked.at_rows = lambda rows: (rows_seen.append(len(rows)), original(rows))[1]
    monkeypatch.setattr(projections, "PROJECTOR_BLOCK_BYTES", 1)
    out = angular_momenta(walked, types.SimpleNamespace(wavefunctions=np.asarray(psi),
                                                        occupations=wg))
    assert rows_seen == [1, 1, 1, 1]
    assert np.abs(whole.spin).max() > 1e-3
    np.testing.assert_allclose(out.spin, whole.spin, atol=1e-15)
    np.testing.assert_allclose(out.orbital, whole.orbital, atol=1e-15)


def test_the_labels_of_a_relativistic_spiral_follow_the_orbitals():
    """The j-averaged up/down labels, read off the walk the orbitals are built by.

    On the NiI chain (``soc_scale = 0``) the column count of the orbitals is the
    label count, and the labels are what the same files give after ``average_pp``
    in a run without ``lspinorb``. On a dataset with no ``j`` they are the plain
    noncollinear table.
    """
    from defuqumat.projwfc.channels import (
        _spinor_projection_channels, averaged_spinor_channels,
    )
    from defuqumat.pseudo.average import average_pp

    calc = _calculation_from(_text("nii-chain-spiral.in",
                                   (("ecutwfc = 34.0", "ecutwfc = 12.0"),)))
    assert calc.spiral and calc.system.lspinorb
    labels = calculation_channels(calc)
    assert all(c.j is None and c.s_z is not None for c in labels)
    orbitals = atomic_orbitals(calc)
    assert orbitals.shape[-1] == len(labels)
    scalar = tuple(average_pp(p) for p in calc.pseudos)
    reference = _spinor_projection_channels(scalar, calc.system.structure, False)
    assert labels == reference
    assert [c.wfc for c in labels if c.atom == 0 and c.m == 0 and c.s_z > 0] == [1, 2, 3, 4]

    plain, _ = _pair("o2-us")
    assert averaged_spinor_channels(plain.pseudos, plain.system.structure) == \
        _spinor_projection_channels(plain.pseudos, plain.system.structure, False)


def test_what_a_spiral_projection_still_refuses(monkeypatch):
    """A spin off-diagonal ``qq_so`` set by hand, and a KPM trace before the orbitals."""
    import defuqumat.projwfc.projections as projections
    from defuqumat.kpm.traces import run_kpm_pdos

    spiral, _ = _pair("o2-us")
    broken = copy.copy(spiral)
    qq = np.array(spiral.qq_so)
    qq[0, 1] = qq[0, 0]
    broken.qq_so = jnp.asarray(qq)
    with pytest.raises(NotImplementedError, match="diagonal in spin"):
        atomic_orbitals(broken)
    # The KPM PDOS of a norm-conserving spiral runs on the spliced orbitals
    # since P206; an augmented spiral is refused before ``atomic_orbitals``, so
    # the splice cannot reach a start block that has no S^(-1/2) on two spheres.
    calls = []
    monkeypatch.setattr(projections, "atomic_orbitals",
                        lambda *a, **k: calls.append(1))
    with pytest.raises(NotImplementedError, match="ultrasoft or PAW spin spiral"):
        run_kpm_pdos(spiral.system, spiral.pseudos, spiral.starting_density(),
                     calculation=spiral, spin_axis="z")
    assert not calls
    monkeypatch.undo()
    spliced = []
    monkeypatch.setattr(projections, "atomic_orbitals",
                        lambda *a, **k: spliced.append(1) or atomic_orbitals(*a, **k))
    h2, _ = _pair("h2")
    result = run_kpm_pdos(h2.system, h2.pseudos, h2.starting_density(), calculation=h2,
                          spin_axis="z", n_moments=8, fermi_energy=0.0)
    assert spliced and result.moments.shape[1] == len(calculation_channels(h2))


# --------------------------------------------------------------------------
# The spin components and the axis (stage 3 of the plan)
# --------------------------------------------------------------------------


def _cross(components):
    """``s_x + i s_y`` of a ``components="spin"`` array: ``2 conj(c_up) c_dn``."""
    return components[1] + 1j * components[2]


@pytest.mark.parametrize("name", ["h2", "o2-us"])
def test_the_turned_cross_block_is_the_supercell_s(name):
    """The cross block in the frame turned by ``q . tau`` is the same in every cell.

    Against the supercell's laboratory cross block times ``exp(2 pi i q . tau)``,
    ``tau`` the supercell atom's position in the spiral's crystal coordinates.
    The other sense of the turn and no turn must miss.
    """
    from defuqumat.projwfc.projections import spin_columns

    spiral, supercell = _pair(name)
    nk = spiral.system.kpoints.nk
    n = supercell.system.structure.nat // spiral.system.structure.nat
    psi = _random_states(spiral)
    psi_sc = _embed(spiral, supercell, psi)
    spin = atomic_projections(spiral, jnp.asarray(psi)[None], components="spin")
    spin_sc = atomic_projections(supercell, jnp.asarray(psi_sc)[None, None],
                                 components="spin")[:, 0]  # (4, nproj_sc, nk nb)
    q = np.asarray(spiral.system.spiral_q, float)
    tau_sc = np.asarray(spiral.system.cell.to_crystal(supercell.system.structure.positions))
    up_sc, _ = spin_columns(calculation_channels(supercell))
    up, down = spin_columns(calculation_channels(spiral))
    nb = psi.shape[1]
    largest = np.abs(_cross(spin)).max()
    worst, misses = 0.0, {"other sense": 0.0, "no turn": 0.0}
    for _cell, c, d in _columns(spiral, supercell):
        if c.s_z < 0:
            continue
        i = int(np.flatnonzero(up == c.index)[0])
        i_sc = int(np.flatnonzero(up_sc == d.index)[0])
        turn = np.exp(2j * np.pi * q @ tau_sc[d.atom])
        for ik in range(nk):
            lab = n * _cross(spin_sc)[i_sc, ik * nb:(ik + 1) * nb]
            mine = _cross(spin)[ik, i]
            worst = max(worst, np.abs(lab * turn - mine).max())
            misses["other sense"] = max(misses["other sense"],
                                        np.abs(lab * np.conj(turn) - mine).max())
            misses["no turn"] = max(misses["no turn"], np.abs(lab - mine).max())
    print(f"{name}: cross block worst {worst:.2e} of {largest:.2e}, arms", misses)
    assert worst < 1e-13 * max(1.0, largest / 1e-3)
    for arm, miss in misses.items():
        assert miss > 0.1 * largest, (arm, miss, largest)
    # the diagonal of the components is the weights' (n and s_z)
    weights = atomic_projections(spiral, jnp.asarray(psi)[None])[0]
    np.testing.assert_allclose(spin[0], weights[:, up] + weights[:, down], atol=1e-15)
    np.testing.assert_allclose(spin[3], weights[:, up] - weights[:, down], atol=1e-15)


def _random_pdos_inputs(calc, seed=1):
    psi = _random_states(calc, nbnd=5, seed=seed)
    nk = calc.system.kpoints.nk
    rng = np.random.default_rng(seed)
    eig = np.sort(rng.uniform(-0.5, 0.5, (1, nk, 5)), axis=-1)
    wk = np.asarray(calc.system.kpoints.weights)
    wg = 20.0 * rng.uniform(0.0, 1.0, (1, nk, 5)) * wk[None, :, None]
    return jnp.asarray(psi)[None], jnp.asarray(eig), wg


def test_the_z_axis_of_the_components_is_the_split():
    """``spin_axis = "z"`` through the components is the up/down split, curve for curve.

    The default of every validated noncollinear PDOS goes through the split; the
    other axes go through the components, and the two meet at ``z``. The default
    of a spiral is ``"local"`` and of a plain noncollinear run ``"z"``.
    """
    from defuqumat.workflows.pdos import project_states

    spiral, supercell = _pair("h2")
    psi, eig, wg = _random_pdos_inputs(spiral)
    options = dict(scheme="gaussian", degauss=0.02)
    split = project_states(spiral, psi, eig, wg, spin_axis="z", **options)
    through = project_states(spiral, psi, eig, wg, spin_axis=np.array([0.0, 0.0, 2.0]),
                             **options)
    assert split.spin_axis == "z" and through.spin_axis == "vector"
    np.testing.assert_allclose(through.pdos, split.pdos, atol=1e-13)
    np.testing.assert_allclose(through.charges.charges, split.charges.charges, atol=1e-14)
    local = project_states(spiral, psi, eig, wg, **options)
    assert local.spin_axis == "local"
    assert np.abs(local.pdos - split.pdos).max() > 1e-2 * np.abs(split.pdos).max()
    psi_sc = _embed(spiral, supercell, np.asarray(psi[0]))
    nb = psi_sc.shape[0]
    plain = project_states(supercell, jnp.asarray(psi_sc)[None, None],
                           jnp.linspace(-0.3, 0.3, nb)[None, None],
                           np.full((1, 1, nb), 0.1), **options)
    assert plain.spin_axis == "z"


def test_the_axis_of_a_spiral_pdos_is_named_in_its_files_and_its_label(tmp_path):
    """The files of a ``'local'`` PDOS say the axis; ``'z'`` with other axes is refused.

    ``write_pdos`` keeps ``projwfc.x``'s columns and adds the axis after the
    column names of the header line, only where the axis is not ``z``. The
    total of a spinor run without spin-orbit coupling is ``partialdos_nc``'s
    ``dos(E) pdosup(E) pdosdw(E)``: one total DOS and two projected channels
    (``write_pdos`` raised an IndexError on every such run before).
    """
    from defuqumat.io.output import write_pdos
    from defuqumat.workflows.pdos import project_states

    spiral, _ = _pair("h2")
    psi, eig, wg = _random_pdos_inputs(spiral)
    options = dict(scheme="gaussian", degauss=0.02)
    local = project_states(spiral, psi, eig, wg, **options)
    along_z = project_states(spiral, psi, eig, wg, spin_axis="z", **options)
    written = {}
    for name, pdos in (("local", local), ("z", along_z)):
        paths = write_pdos(tmp_path / name, pdos)
        written[name] = {path.name.split(".", 1)[1]: path.read_text().splitlines()
                         for path in paths}
    assert written["local"].keys() == written["z"].keys()
    assert written["z"]["pdos_tot"][0] == "# E (eV)  dos(E)   pdosup(E)  pdosdw(E)"
    assert len(written["z"]["pdos_tot"][1].split()) == 4
    for key, lines in written["local"].items():
        plain = written["z"][key]
        assert "spin axis" not in plain[0] and lines[0].startswith(plain[0])
        assert [len(line.split()) for line in lines[1:]] == \
            [len(line.split()) for line in plain[1:]]
        if key == "pdos_tot":
            assert lines[0].endswith("spin axis: local, per atom")
        else:
            atom = int(key.split("#")[1].split("(")[0]) - 1
            axis = local.spin_axes[atom]
            assert f"spin axis: local ({axis[0]:.6f}, {axis[1]:.6f}, {axis[2]:.6f})" \
                in lines[0]
    assert np.abs(local.spin_axes[:, :2]).max() > 0.1  # not z, so the note says something
    from defuqumat.io.qeref import read_pdos_file

    for key in written["local"]:
        energies, columns, names = read_pdos_file(tmp_path / f"local.{key}")
        _, plain_columns, plain_names = read_pdos_file(tmp_path / f"z.{key}")
        assert names == plain_names and columns.shape == plain_columns.shape
        assert not any("axis" in name for name in names)
    with pytest.raises(ValueError, match="spin_axis='z' with axes that are not"):
        project_states(spiral, psi, eig, wg, spin_axis="z", axes=local.spin_axes,
                       **options)
    given = project_states(spiral, psi, eig, wg, spin_axis="z",
                           axes=np.tile([0.0, 0.0, 1.0], (2, 1)), **options)
    assert given.spin_axis == "z"
    np.testing.assert_allclose(given.pdos_by_spin, along_z.pdos_by_spin, atol=1e-13)


@pytest.mark.parametrize("name", ["h2", "o2-us"])
def test_the_moment_of_the_components_is_twice_the_site_spin(name):
    """Two modules, one moment: the Löwdin moment of the components and ``2 <S>``.

    ``angular_momenta`` builds scalar orbitals and splices them itself, so the two
    share only the radial tables. The components are in the turned frame and
    ``<S>`` in the laboratory frame of the home cell, so the moment is turned back
    by ``-2 pi q . tau``; left in the turned frame it misses. And
    ``ProjectedDOS.spin_axes`` is parallel to ``<S>`` (the user's frame of
    2026-11-27).
    """
    import types

    from defuqumat.projwfc.angular_momentum import angular_momenta
    from defuqumat.workflows.pdos import project_states, site_moments, turned_to_laboratory

    spiral, _ = _pair(name)
    psi, eig, wg = _random_pdos_inputs(spiral)
    spin = atomic_projections(spiral, psi, components="spin")
    labels = [c for c in calculation_channels(spiral) if c.s_z > 0]
    nat = spiral.system.structure.nat
    turned = site_moments(spin, wg[0], labels, nat)
    lab = turned_to_laboratory(turned, spiral)
    moments = angular_momenta(spiral, types.SimpleNamespace(wavefunctions=psi,
                                                            occupations=wg))
    print(name, "2<S>", 2 * moments.spin, "lab", lab)
    np.testing.assert_allclose(lab, 2 * moments.spin, atol=1e-13)
    assert np.abs(turned - 2 * moments.spin).max() > 1e-2 * np.abs(lab).max()
    pdos = project_states(spiral, psi, eig, wg, scheme="gaussian", degauss=0.02)
    unit = moments.spin / np.linalg.norm(moments.spin, axis=1, keepdims=True)
    np.testing.assert_allclose(pdos.spin_axes, unit, atol=1e-12)


def test_a_lattice_vector_along_q_does_not_move_the_components():
    """The turning phase uses the stored position: moving an atom by ``c`` changes nothing.

    The orbitals of each sphere pick up ``exp(i (k +- q/2) . R)``, so the cross
    block picks up ``exp(-i q . R)``, and the turning phase at the moved position
    gives it back. A phase taken at the folded position would miss by
    ``|1 - exp(2 pi i q . R)| = 1.41`` of the cross block at ``q = b3/4``. The
    laboratory axis of the moved atom is the home one turned by ``-2 pi q . R``.
    """
    from defuqumat.workflows.pdos import project_states

    text = _text("h2-chain-spiral.in")
    c = 9.0 * 0.57777777777778
    moved = text.replace(" H 3.0000000000 1.0000000000 2.9000000000",
                         f" H 3.0000000000 1.0000000000 {2.9 - c:.10f}")
    assert moved != text
    home, shifted = _calculation_from(text), _calculation_from(moved)
    psi, eig, wg = _random_pdos_inputs(home)
    a = atomic_projections(home, psi, components="spin")
    b = atomic_projections(shifted, psi, components="spin")
    assert np.abs(_cross(a)).max() > 1e-3
    np.testing.assert_allclose(b, a, atol=1e-14)
    axes_home = project_states(home, psi, eig, wg, scheme="gaussian", degauss=0.02).spin_axes
    axes_moved = project_states(shifted, psi, eig, wg, scheme="gaussian",
                                degauss=0.02).spin_axes
    turn = 2.0 * np.pi * 0.25  # -2 pi q . R with R = -c
    rotation = np.array([[np.cos(turn), -np.sin(turn), 0.0],
                         [np.sin(turn), np.cos(turn), 0.0], [0.0, 0.0, 1.0]])
    np.testing.assert_allclose(axes_moved[0], axes_home[0], atol=1e-12)
    np.testing.assert_allclose(axes_moved[1], rotation @ axes_home[1], atol=1e-12)


def test_a_fixed_transverse_axis_is_refused_for_a_spiral():
    """A laboratory axis across ``z`` is not the same in every cell; ``+-z`` are."""
    from defuqumat.workflows.pdos import project_states

    spiral, _ = _pair("h2")
    psi, eig, wg = _random_pdos_inputs(spiral)
    options = dict(scheme="gaussian", degauss=0.02)
    with pytest.raises(ValueError, match="part across z"):
        project_states(spiral, psi, eig, wg, spin_axis=[1.0, 0.0, 0.0], **options)
    for axis in ([0.0, 0.0, 1.0], [0.0, 0.0, -1.0]):
        project_states(spiral, psi, eig, wg, spin_axis=axis, **options)
    with pytest.raises(ValueError, match="unknown spin_axis"):
        project_states(spiral, psi, eig, wg, spin_axis="x", **options)


def test_the_scalar_table_is_the_collinear_table_on_each_spin_half():
    """The spin space group's table, by construction: ``D^l`` on each half, nothing across.

    On the fcc spiral with a silicon ``p`` shell, where ``C3`` mixes the three
    ``p``. This kills the mutant that builds the ``"rotate"`` table for a spiral,
    without a diagonalisation.
    """
    from defuqumat.projwfc.channels import projection_channels
    from defuqumat.projwfc.projections import build_projection_symmetry, spin_columns

    text = (_text("h-fcc-spiral-scan.in")
            .replace("nosym = .true., noinv = .true.", "noinv = .true.")
            .replace("spiral_q(3) = 0.0", "spiral_q(3) = 0.125")
            .replace("angle1(1) = 90.0", "angle1(1) = 60.0")
            .replace(" H  1.008  H.pz-vbc.UPF", " Si 28.086 Si.pz-vbc.UPF")
            .replace("\n H ", "\n Si "))
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    group = system.symmetry_group()
    assert group.nsym == 6
    spinor = projection_channels(pseudos, system.structure, True, False)
    scalar = projection_channels(pseudos, system.structure, False, False)
    table = build_projection_symmetry(spinor, system.cell, system.structure, group,
                                      spin_rule="scalar")
    reference = build_projection_symmetry(scalar, system.cell, system.structure, group)
    rotate = build_projection_symmetry(spinor, system.cell, system.structure, group)
    up, down = spin_columns(spinor)
    rng = np.random.default_rng(3)
    amplitudes = (rng.standard_normal((len(spinor), 4))
                  + 1j * rng.standard_normal((len(spinor), 4)))
    images = np.asarray(table.images(jnp.asarray(amplitudes)))
    for half in (up, down):
        expected = np.asarray(reference.images(jnp.asarray(amplitudes[half])))
        np.testing.assert_allclose(images[:, half], expected, atol=1e-14)
    only_up = amplitudes.copy()
    only_up[down] = 0.0
    assert np.abs(np.asarray(table.images(jnp.asarray(only_up)))[:, down]).max() == 0.0
    assert np.abs(np.asarray(rotate.images(jnp.asarray(amplitudes))) - images).max() > 1e-2


def _zigzag_calculation():
    text = (ROOT / "unit" / "test_spiral_symmetry.py").read_text()
    start = text.index('ZIGZAG = """\\\n') + len('ZIGZAG = """\\\n')
    return _calculation_from(text[start:text.index('"""', start)])


def test_a_symmetrised_spiral_projects_with_the_scalar_table(monkeypatch):
    """The wiring: a spiral's wedge goes through ``spin_rule = "scalar"``.

    The wedge identity itself needs two diagonalisations and is in the slow file;
    this holds the call it rests on.
    """
    import defuqumat.projwfc.projections as projections

    calc = _zigzag_calculation()
    assert calc.use_symmetry and calc.symmetries.nsym == 4
    rules = []
    original = projections.build_projection_symmetry

    def recording(*args, **kwargs):
        rules.append(kwargs.get("spin_rule", "rotate"))
        return original(*args, **kwargs)

    monkeypatch.setattr(projections, "build_projection_symmetry", recording)
    psi = jnp.asarray(_random_states(calc, nbnd=2))[None]
    for components in ("weights", "spin"):
        out = atomic_projections(calc, psi, components=components)
        assert np.all(np.isfinite(out))
    assert rules == ["scalar", "scalar"]


def test_the_site_spin_of_a_spiral_is_completed_in_the_turned_frame():
    """``<S>`` of a spiral's wedge: permuted as a scalar in the frame turned by ``q . tau``.

    A pattern whose turned moments are equal on the two atoms of the zigzag chain
    is a fixed point of the group average, and the axial rule of an ordinary
    magnetic crystal is not: it moves the same pattern by most of its size.
    """
    from defuqumat.projwfc.angular_momentum import _symmetrise_axial
    from defuqumat.system.symmetry import atom_mapping, symmetrize_atom_cartesian_tensor
    from defuqumat.workflows.pdos import laboratory_to_turned, turned_to_laboratory

    calc = _zigzag_calculation()
    turned = np.array([[0.3, 0.1, 0.2], [0.3, 0.1, 0.2]])
    lab = turned_to_laboratory(turned, calc)
    assert np.abs(lab[0] - lab[1]).max() > 0.1  # q . tau differs on the two atoms
    orbital, charge = np.zeros((2, 3)), np.ones(2)
    _, spin, _ = _symmetrise_axial(orbital, lab, charge, calc)
    np.testing.assert_allclose(spin, lab, atol=1e-14)
    uneven = turned_to_laboratory(np.array([[0.3, 0.1, 0.2], [0.1, 0.0, 0.4]]), calc)
    _, averaged, _ = _symmetrise_axial(orbital, uneven, charge, calc)
    back = laboratory_to_turned(averaged, calc)
    np.testing.assert_allclose(back[0], back[1], atol=1e-14)
    np.testing.assert_allclose(back[0], [0.2, 0.05, 0.3], atol=1e-14)
    mapping = atom_mapping(calc.system.cell, calc.system.structure, calc.symmetries)
    axial = symmetrize_atom_cartesian_tensor(lab, calc.system.cell, calc.symmetries,
                                             mapping, axial=True)
    assert np.abs(axial - lab).max() > 0.1


def test_a_spin_space_group_table_refuses_what_it_was_not_written_for():
    """``|l j m_j>`` columns and a group with time-reversed operations."""
    from defuqumat.projwfc.channels import projection_channels
    from defuqumat.projwfc.projections import build_projection_symmetry

    calc = _calculation_from(_text("nii-chain-spiral.in",
                                   (("ecutwfc = 34.0", "ecutwfc = 12.0"),)))
    system = calc.system
    group = system.symmetry_group()
    relativistic = projection_channels(calc.pseudos, system.structure, True, True)
    with pytest.raises(ValueError, match="up/down columns"):
        build_projection_symmetry(relativistic, system.cell, system.structure, group,
                                  spin_rule="scalar")


# --------------------------------------------------------------------------
# The spin-orbit gaps (stage 5 of the plan)
# --------------------------------------------------------------------------


def _relativistic_pdos():
    """A ``ProjectedDOS`` with ``|l j m_j>`` labels, to read its bookkeeping."""
    from defuqumat.projwfc.channels import projection_channels
    from defuqumat.workflows.dos import DensityOfStates
    from defuqumat.workflows.pdos import ProjectedDOS

    calc = _calculation_from(_text("nii-chain-spiral.in",
                                   (("ecutwfc = 34.0", "ecutwfc = 12.0"),)))
    channels = projection_channels(calc.pseudos, calc.system.structure, True, True)
    energies = np.linspace(-1.0, 1.0, 11)
    pdos = 1.0 + np.arange(len(channels))[:, None] * np.ones(11)
    total = DensityOfStates(energies=energies, dos=pdos.sum(axis=0),
                            integrated=pdos.sum(axis=0), scheme="gaussian")
    return ProjectedDOS(energies=energies, pdos=pdos, integrated=pdos, channels=channels,
                        total=total, scheme="gaussian"), channels


def test_the_files_and_the_selection_of_a_spin_orbit_pdos():
    """``partialdos_nc``'s names under ``lspinorb``, one file per ``j``, and ``select(j, mj)``.

    The two ``j`` of a fully relativistic shell share ``wfc``, so a shell keyed on
    ``(atom, wfc)`` alone would write them into one file named without ``j``.
    """
    from defuqumat.io.output import pdos_file_name

    pdos, channels = _relativistic_pdos()
    nickel_p = [c for c in channels if c.atom == 0 and c.l == 1]
    assert {c.j for c in nickel_p} == {0.5, 1.5}
    names = {pdos_file_name("x", shell[0]) for shell in pdos.shells()}
    wfc = nickel_p[0].wfc if nickel_p[0].j == 1.5 else nickel_p[-1].wfc
    assert f"x.pdos_atm#1(Ni)_wfc#{wfc}(p_j1.5)" in names
    assert all("_j" in name for name in names)
    for shell in pdos.shells():
        assert len({c.j for c in shell}) == 1
        assert len(shell) == int(round(2 * shell[0].j + 1))
    picked = [c.index for c in channels if c.atom == 0 and c.l == 1 and c.j == 1.5
              and abs(c.mj - 0.5) < 1e-9]
    assert len(picked) == 1
    np.testing.assert_allclose(pdos.select(atom=0, l="p", j=1.5, mj=0.5),
                               pdos.pdos[picked[0]])
    every_j = [c.index for c in channels if c.atom == 0 and c.l == 1 and c.j == 0.5]
    np.testing.assert_allclose(pdos.select(atom=0, l="p", j=0.5),
                               pdos.pdos[every_j].sum(axis=0))


@pytest.mark.slow  # 10 to 13 s here, most of it the fully relativistic ultrasoft setup
def test_a_spinor_hubbard_run_projects():
    """A spin-orbit DFT+U calculation projects with no refusal (O14 of the plan)."""
    calc = _calculation_from(_text("bn-ldau-noncol.in", (
        ("ecutwfc = 35", "ecutwfc = 15"), ("ecutrho = 350.0", "ecutrho = 120.0"))))
    assert calc.system.lspinorb and calc.is_hubbard
    nk = calc.system.kpoints.nk
    npwx = calc.basis.planewaves.npwx
    mask = np.asarray(calc.basis.planewaves.mask)
    rng = np.random.default_rng(5)
    psi = rng.standard_normal((nk, 3, 2 * npwx)) + 1j * rng.standard_normal((nk, 3, 2 * npwx))
    psi *= np.concatenate([mask, mask], axis=1)[:, None, :]
    psi /= np.linalg.norm(psi, axis=-1, keepdims=True)
    weights = atomic_projections(calc, jnp.asarray(psi)[None])
    assert np.all(np.isfinite(weights)) and weights.max() > 1e-4
    assert weights.sum(axis=2).max() < 1.0 + 1e-8


# --------------------------------------------------------------------------
# Fat bands (the user's answer 3 of 2026-11-27)
# --------------------------------------------------------------------------


@pytest.mark.slow
def test_the_band_projections_of_a_spiral_along_a_path():
    """``get_band_projections``' route, at the starting density of the hydrogen spiral.

    The ground state is the starting density with its states, so no SCF is run.
    On the path, the weights are the plain projections of the path's states
    (no group average), resolved along the axes the ground state gives, which are
    :func:`project_states`' axes there; each band's weights sum to at most one.
    """
    import types

    from defuqumat.system.kpoints import KPoints
    from defuqumat.workflows.nscf import fixed_density_states
    from defuqumat.workflows.pdos import project_states, run_band_projections

    spiral, _ = _pair("h2")
    system, pseudos = spiral.system, spiral.pseudos
    density = spiral.starting_density()
    calc, _, eig, psi = fixed_density_states(system, pseudos, density, conv_thr=1e-8,
                                             calculation=spiral)
    wg, levels = calc.occupations(jnp.asarray(eig))
    ground = types.SimpleNamespace(density=density, wavefunctions=psi,
                                   occupations=np.asarray(wg)[0],
                                   fermi_energy=levels.get("fermi_energy"))
    path = KPoints.from_crystal([[0, 0, 0], [0, 0, 0.125], [0, 0, 0.375]],
                                [1.0, 1.0, 1.0], system.cell)
    fat = run_band_projections(system, pseudos, ground, path, conv_thr=1e-8,
                               calculation=calc)
    assert fat.weights.shape[:3] == (2, 3, len(fat.channels)) and fat.spin_axis == "local"
    pdos = project_states(calc, psi, eig, wg, scheme="gaussian", degauss=0.02)
    np.testing.assert_allclose(fat.spin_axes, pdos.spin_axes, atol=1e-10)
    total = fat.weights.sum(axis=(0, 2))
    assert total.max() < 1.0 + 1e-8 and total.min() > -1e-12  # measured 0.9988 and 3.7e-5
    along_z = run_band_projections(system, pseudos, ground, path, conv_thr=1e-8,
                                   calculation=calc, spin_axis="z")
    np.testing.assert_allclose(along_z.weights.sum(axis=0), fat.weights.sum(axis=0),
                               atol=1e-12)
    assert np.abs(along_z.weights - fat.weights).max() > 1e-3
    np.testing.assert_allclose(fat.select(atom=0).sum(axis=0) + fat.select(atom=1).sum(axis=0),
                               total, atol=1e-12)


def _zigzag_text(ecutwfc="8.0", grid="3 1 2", angle1="60.0", spiral=True, nbnd=4):
    """The zigzag chain of ``test_spiral_symmetry.py``, cut for cost.

    At ``3 1 2`` the wedge of the spin space group is 4 of 6 points, so the
    group is in use. Without the spiral it is an ordinary noncollinear magnet
    whose group (``{E, C2z|c/2, m_x|c/2, m_y}`` with the moment in the ``xz``
    plane) has operations that need time reversal.
    """
    text = (ROOT / "unit" / "test_spiral_symmetry.py").read_text()
    start = text.index('ZIGZAG = """\\\n') + len('ZIGZAG = """\\\n')
    text = text[start:text.index('"""', start)]
    text = (text.replace("ecutwfc = 25.0", f"ecutwfc = {ecutwfc}")
            .replace(" 3 3 4 0 0 0", f" {grid} 0 0 0")
            .replace("angle1(1) = 90.0", f"angle1(1) = {angle1}")
            .replace("nbnd = 8", f"nbnd = {nbnd}"))
    if not spiral:
        text = text.replace(
            "    spiral_q(1) = 0.0, spiral_q(2) = 0.0, spiral_q(3) = 0.25\n", "")
    return text


def _zigzag_path(cell):
    return KPoints.from_crystal([[0, 0, 0], [0.1, 0.0, 0.125], [0.2, 0.3, 0.375]],
                                [1.0, 1.0, 1.0], cell)


def _recording_solves(monkeypatch):
    """Every ``fixed_density_states`` that ``run_band_projections`` calls, kept."""
    import defuqumat.workflows.pdos as pdos

    seen = []
    original = pdos.fixed_density_states

    def recording(*args, **kwargs):
        out = original(*args, **kwargs)
        seen.append(out)
        return out

    monkeypatch.setattr(pdos, "fixed_density_states", recording)
    return seen


def test_a_symmetrised_spiral_is_solved_on_a_path_under_nosym():
    """A band path of a spiral run with symmetry is the same path under ``nosym``.

    The path is never reduced, so ``run_band_projections`` and ``run_bands``
    solve it under ``nosym`` at the SCF's density. Along ``z`` nothing of the
    SCF's states enters, and the weights and eigenvalues are those of the same
    input with ``nosym`` (measured 0.0 apart). The ``local`` axes come from the
    wedge's group-averaged states and are the slow
    ``test_spiral_pdos.py::test_the_fat_bands_of_a_symmetrised_spiral_are_the_whole_grid_s``.
    """
    import types

    from defuqumat.workflows.bands import run_bands
    from defuqumat.workflows.pdos import run_band_projections

    text = _zigzag_text()
    wedge = _calculation_from(text)
    whole = _calculation_from(text.replace(
        "    noncolin = .true.", "    noncolin = .true.\n    nosym = .true."))
    assert wedge.use_symmetry and wedge.system.kpoints.nk < whole.system.kpoints.nk
    density = wedge.starting_density()
    ground = types.SimpleNamespace(density=density, wavefunctions=None,
                                   occupations=None, fermi_energy=None)
    path = _zigzag_path(wedge.system.cell)
    fat = [run_band_projections(c.system, c.pseudos, ground, path, conv_thr=1e-9,
                                calculation=c, spin_axis="z") for c in (wedge, whole)]
    np.testing.assert_allclose(fat[0].eigenvalues, fat[1].eigenvalues, atol=1e-12)
    np.testing.assert_allclose(fat[0].weights, fat[1].weights, atol=1e-12)
    bands = run_bands(wedge.system, wedge.pseudos, density, path, conv_thr=1e-9,
                      calculation=wedge)
    np.testing.assert_allclose(bands.eigenvalues, fat[0].eigenvalues, atol=1e-12)
    # what a calculation = 'bands' input carries: the path on the system itself,
    # with neither kpoints nor a calculation handed over
    import equinox as eqx

    listed = eqx.tree_at(lambda s: s.kpoints, wedge.system, path)
    again = run_bands(listed, wedge.pseudos, density, conv_thr=1e-9)
    np.testing.assert_allclose(again.eigenvalues, fat[0].eigenvalues, atol=1e-12)


def test_a_path_whose_box_moves_under_nosym_is_refused():
    """The guard of the route above: at 15 Ry the zigzag chain's box is (30, 30, 30)
    with its screw and (30, 30, 25) without, so the SCF's density is not on it."""
    import types

    from defuqumat.workflows.bands import run_bands
    from defuqumat.workflows.pdos import run_band_projections

    wedge = _calculation_from(_zigzag_text(ecutwfc="15.0"))
    assert wedge.use_symmetry and tuple(wedge.basis.dense.grid) == (30, 30, 30)
    density = jnp.zeros((4,) + tuple(wedge.basis.dense.grid))
    ground = types.SimpleNamespace(density=density, wavefunctions=None,
                                   occupations=None, fermi_energy=None)
    path = _zigzag_path(wedge.system.cell)
    with pytest.raises(NotImplementedError, match="nosym gives this cell the FFT boxes"):
        run_bands(wedge.system, wedge.pseudos, density, path, calculation=wedge)
    with pytest.raises(NotImplementedError, match="nosym gives this cell the FFT boxes"):
        run_band_projections(wedge.system, wedge.pseudos, ground, path, spin_axis="z",
                             calculation=wedge)
    # with no calculation only the density's box is known, and only it is named
    with pytest.raises(NotImplementedError, match=r"dense FFT box \(30, 30, 25\) against "
                       r"the SCF's \(30, 30, 30\)"):
        run_bands(wedge.system, wedge.pseudos, density, path)
    # A q that only the identity keeps: the spin space group is not in use, the
    # path is built as it always was, on the crystal's box, and nothing refuses.
    from defuqumat.workflows.nscf import spiral_path_calculation

    with pytest.warns(RuntimeWarning, match="odd along x, y"):  # one q, no scan
        generic = _calculation_from(_zigzag_text(ecutwfc="15.0").replace(
            "spiral_q(1) = 0.0, spiral_q(2) = 0.0", "spiral_q(1) = 0.13, spiral_q(2) = 0.07"))
    assert not generic.use_symmetry and tuple(generic.basis.dense.grid) == (30, 30, 30)
    assert spiral_path_calculation(generic, generic.system, generic.pseudos, path,
                                   "default", density) is None
    assert spiral_path_calculation(None, generic.system, generic.pseudos, path,
                                   "default", density) is None


def test_the_band_projections_of_a_symmetric_magnet_are_its_states_projections(
        monkeypatch):
    """Every band on a path of a noncollinear magnet with symmetry, against its states.

    The zigzag chain without the spiral: the group is in use and has operations
    that need time reversal, so the transverse spin of a wedge is refused (V8),
    while on the path each state is read as it is. The states the route solved
    are kept and projected again here: along ``z`` through the up and down
    columns, along ``x`` by ``(n +- s_x)/2`` written out, band by band (the same
    states, so rule D4 does not enter). The two axes give the same spin sum and
    different halves (measured 0.091 apart). Under the mutants "up and down
    exchanged" and "the axis replaced by z" in ``run_band_projections`` this
    test fails.
    """
    import types

    from defuqumat.workflows.pdos import run_band_projections

    calc = _calculation_from(_zigzag_text(spiral=False))
    assert calc.use_symmetry and not calc.spiral
    assert np.any(calc.symmetries.t_rev_array())
    density = calc.starting_density()
    ground = types.SimpleNamespace(density=density, wavefunctions=None,
                                   occupations=None, fermi_energy=None)
    path = _zigzag_path(calc.system.cell)
    seen = _recording_solves(monkeypatch)
    along_z = run_band_projections(calc.system, calc.pseudos, ground, path,
                                   conv_thr=1e-9, calculation=calc, spin_axis="z")
    along_x = run_band_projections(calc.system, calc.pseudos, ground, path,
                                   conv_thr=1e-9, calculation=calc,
                                   spin_axis=(1.0, 0.0, 0.0))
    assert along_z.spin_axis == "z" and along_x.spin_axis == "vector"
    np.testing.assert_allclose(along_x.spin_axes, np.tile([1.0, 0.0, 0.0], (2, 1)))
    (moved_z, _, _, psi_z), (moved_x, _, _, psi_x) = seen
    assert moved_z.use_symmetry  # the path keeps the group; nothing is averaged
    weights = atomic_projections(moved_z, psi_z, symmetrize=False)[0]
    up, down = spin_columns(calculation_channels(moved_z))
    np.testing.assert_allclose(along_z.weights[0], weights[:, up], atol=1e-14)
    np.testing.assert_allclose(along_z.weights[1], weights[:, down], atol=1e-14)
    spin = atomic_projections(moved_x, psi_x, symmetrize=False, components="spin")
    np.testing.assert_allclose(along_x.weights[0], 0.5 * (spin[0] + spin[1]), atol=1e-14)
    np.testing.assert_allclose(along_x.weights[1], 0.5 * (spin[0] - spin[1]), atol=1e-14)
    np.testing.assert_allclose(
        _multiplet_sums(along_x.eigenvalues, along_x.weights.sum(axis=0),
                        along_z.eigenvalues),
        _multiplet_sums(along_z.eigenvalues, along_z.weights.sum(axis=0),
                        along_x.eigenvalues), atol=1e-8)
    assert np.abs(along_x.weights - along_z.weights).max() > 0.05  # measured 0.091
    # what the narrowed guard still refuses: the wedge, symmetrised or not, and
    # ``local``, whose axes come from the wedge's group average
    psi = jnp.asarray(_random_states(calc, nbnd=2))[None]
    for symmetrize in (True, False):
        with pytest.raises(NotImplementedError, match="not completed on a reduced"):
            atomic_projections(calc, psi, components="spin", symmetrize=symmetrize)
    occupied = types.SimpleNamespace(density=density, wavefunctions=psi,
                                     occupations=np.full((calc.system.kpoints.nk, 2), 0.1),
                                     fermi_energy=None)
    with pytest.raises(NotImplementedError, match="not completed on a reduced"):
        run_band_projections(calc.system, calc.pseudos, occupied, path,
                             calculation=calc, spin_axis="local")


def test_a_hand_built_wedge_of_a_magnet_is_refused_where_it_is_summed():
    """The PDOS along a transverse axis of a symmetric non-spiral magnet needs the whole mesh.

    The zigzag chain with two species turned apart (``angle1`` 60 and 120): its
    magnetic group is ``{E, T m_y}``, and the automatic ``2 1 4 1 0 1`` grid
    keeps 4 of 8 points with equal weights. Given as an explicit list, that
    wedge is not seen by ``is_reduced``, and a raw sum along ``y`` was wrong
    by 9.8e-4 in ``s_y`` per orbital against 1e-9 on the whole grid (measured,
    by the second review of P203). ``project_states`` refuses it; along ``z``
    and on the whole grid under ``nosym`` it runs. Random states, no SCF.
    """
    import equinox as eqx

    from defuqumat.system.kpoints import for_spin, is_reduced
    from defuqumat.workflows.pdos import project_states

    text = (_zigzag_text(spiral=False, grid="2 1 4")
            .replace("nat = 2, ntyp = 1", "nat = 2, ntyp = 2")
            .replace("    starting_magnetization(1) = 0.6\n",
                     "    starting_magnetization(1) = 0.6\n    starting_magnetization(2) = 0.6\n")
            .replace("    angle1(1) = 60.0\n", "    angle1(1) = 60.0\n    angle1(2) = 120.0\n")
            .replace(" H  1.008  H.pz-vbc.UPF", " H1  1.008  H.pz-vbc.UPF\n H2  1.008  H.pz-vbc.UPF")
            .replace(" H  0.06 0.0 0.0\n H -0.06 0.0 0.5", " H1  0.06 0.0 0.0\n H2 -0.06 0.0 0.5")
            .replace(" 2 1 4 0 0 0", " 2 1 4 1 0 1"))
    auto = _calculation_from(text)
    assert auto.use_symmetry and auto.system.kpoints.nk == 4
    cell = auto.system.cell
    points = np.asarray(auto.system.kpoints.crystal(cell))
    listed = for_spin(KPoints.from_crystal(points, np.ones(len(points)), cell),
                      auto.system.nspin)
    wedge = Calculation(eqx.tree_at(lambda s: s.kpoints, auto.system, listed), auto.pseudos)
    assert wedge.use_symmetry and wedge.system.kpoints.grid is None
    assert not is_reduced(wedge.system.kpoints)  # the hole the guard closes
    options = dict(scheme="gaussian", degauss=0.02)
    psi, eig, wg = _random_pdos_inputs(wedge)
    for symmetrize in (False, True):
        with pytest.raises(NotImplementedError, match="needs a k-set known to be the whole"):
            project_states(wedge, psi, eig, wg, symmetrize=symmetrize,
                           spin_axis=(0.0, 1.0, 0.0), **options)
    assert project_states(wedge, psi, eig, wg, spin_axis="z", **options).spin_axis == "z"
    whole = _calculation_from(text.replace(
        "    noncolin = .true.", "    noncolin = .true.\n    nosym = .true."))
    psi, eig, wg = _random_pdos_inputs(whole)
    along_y = project_states(whole, psi, eig, wg, spin_axis=(0.0, 1.0, 0.0), **options)
    assert along_y.spin_axis == "vector"


def _multiplet_sums(eigenvalues, weights, like, tol=1e-6):
    """``weights`` ``(nk, nproj, nbnd)`` summed over each degenerate multiplet
    of ``eigenvalues`` and spread back over its members (rule D4), checked to
    have the multiplets of ``like``."""
    eigenvalues, like = np.asarray(eigenvalues), np.asarray(like)
    out = np.array(weights, dtype=float)
    for k in range(eigenvalues.shape[0]):
        start = 0
        while start < eigenvalues.shape[1]:
            stop = start + 1
            while (stop < eigenvalues.shape[1]
                   and eigenvalues[k, stop] - eigenvalues[k, stop - 1] < tol):
                stop += 1
            assert np.abs(like[k, start:stop] - eigenvalues[k, start:stop]).max() < tol
            out[k, :, start:stop] = out[k, :, start:stop].mean(axis=1, keepdims=True)
            start = stop
    return out


def test_the_band_projections_of_a_plain_run_are_its_projections(monkeypatch):
    """A collinear chain with symmetry: every band on a path is its state's projection.

    The states the route solved on the path are kept and projected again here
    with no group average, band by band, every band compared. The zigzag
    chain's group is in use on the path's calculation. A group average of a
    path's own states would not show here: on eigenstates of a Hamiltonian
    with that symmetry it moves the weights by 2.1e-8 (measured), the
    eigensolver's floor, so the test reads the route's wiring (the band
    order, the columns, nothing integrated) and not the switch.
    """
    import types

    from defuqumat.workflows.pdos import run_band_projections

    text = (_zigzag_text(spiral=False)
            .replace("    noncolin = .true.\n", "")
            .replace("    starting_magnetization(1) = 0.6\n", "")
            .replace("    angle1(1) = 60.0\n", ""))
    calc = _calculation_from(text)
    assert calc.use_symmetry and calc.nspin == 1
    density = calc.starting_density()
    ground = types.SimpleNamespace(density=density, wavefunctions=None,
                                   occupations=None, fermi_energy=None)
    seen = _recording_solves(monkeypatch)
    fat = run_band_projections(calc.system, calc.pseudos, ground,
                               _zigzag_path(calc.system.cell), conv_thr=1e-9,
                               calculation=calc)
    assert fat.spin_axis is None and fat.spin_axes is None and fat.nspin == 1
    ((moved, _, eigenvalues, psi),) = seen
    np.testing.assert_allclose(fat.eigenvalues, np.asarray(eigenvalues)[0], atol=0.0)
    direct = atomic_projections(moved, psi, symmetrize=False)
    np.testing.assert_allclose(fat.weights, direct, atol=1e-14)
    assert moved.use_symmetry
