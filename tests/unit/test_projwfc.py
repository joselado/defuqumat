"""P8 (projwfc) unit checks: the channel table, the weighted schemes, the grid.

Nothing here runs an SCF. What is checked is what the projected density of
states *is* independently of any reference:

* a projection weight of one gives back the plain density of states, to
  round-off, in **both** scheme families -- which is the whole reason the
  weights go through the same registry rather than into a second implementation;
* the channel table is the pseudopotential's own orbitals, in ``ylmr2``'s ``m``
  order, with the labels ``partialdos`` builds its file names from;
* Bloechl's corrected weights are refused for a projection rather than being
  differentiated into a wrong answer;
* ``partialdos``'s energy grid is ``dos.f90``'s plus exactly one point.
"""

import numpy as np
import pytest

from defuqumat.projwfc.projections import PROJECTION_KINDS, atomic_projections
from defuqumat.projwfc.channels import (
    L_LABELS,
    M_LABELS,
    channel_table,
    projection_channels,
)
from defuqumat.pseudo import read_upf
from defuqumat.scf.tetrahedra import build_tetrahedra, tetrahedron_projected_dos
from defuqumat.system.kpoints import DEGSPIN, monkhorst_pack
from defuqumat.workflows.dos import compute_dos, energy_grid, get_dos_scheme
from defuqumat.workflows.pdos import lowdin_charges, partial_energy_grid

pytestmark = pytest.mark.unit


def _free_electron(n: int, nbnd: int = 1):
    points, weights = monkhorst_pack((n, n, n))
    bands = np.sum(points**2, axis=1)[:, None] + 0.3 * np.arange(nbnd)[None, :]
    return bands, weights * DEGSPIN


def _tetrahedra(kind: str, n: int):
    return build_tetrahedra(
        kind, (n, n, n), (0, 0, 0), np.eye(3, dtype=int)[None], np.eye(3),
        time_reversal=False,
    )


# --------------------------------------------------------------------------
# The identity the shared registry buys
# --------------------------------------------------------------------------


@pytest.mark.parametrize("scheme", ["gaussian", "mp", "cold", "fermi-dirac"])
def test_a_unit_projection_reproduces_the_smearing_dos(scheme):
    """``sum_p D_p = D`` when the projections sum to one, to round-off."""
    eigenvalues, weights = _free_electron(4, nbnd=3)
    energies = np.linspace(-0.2, 1.2, 61)
    projections = np.zeros(eigenvalues.shape + (4,))
    # Four channels sharing each band's weight unequally, summing to one.
    projections[..., :] = np.array([0.1, 0.2, 0.3, 0.4])

    plain = get_dos_scheme(scheme)(eigenvalues, weights, energies, degauss=0.05)
    projected = get_dos_scheme(scheme)(
        eigenvalues, weights, energies, degauss=0.05, projections=projections
    )
    for reference, weighted in zip(plain, projected):
        assert np.asarray(weighted).shape == (energies.size, 4)
        assert np.abs(np.asarray(weighted).sum(axis=1) - np.asarray(reference)).max() < 1e-12


@pytest.mark.parametrize("kind", ["linear", "optimized"])
def test_a_unit_projection_reproduces_the_tetrahedron_dos(kind):
    """The same identity for the tetrahedra, where it is less obvious.

    The projected version resolves the occupation weight *per corner* before it
    differentiates, where :func:`tetrahedron_dos` differentiates one occupied
    fraction. That the two agree with a unit weight is the statement that the
    corner weights sum to that fraction -- ``opt_tetra_weights_only`` against
    ``opt_tetra_dos_t``, which QE writes as two unrelated routines.
    """
    eigenvalues, weights = _free_electron(4, nbnd=2)
    tetrahedra = _tetrahedra(kind, 4)
    energies = np.linspace(0.0, 1.0, 41)
    projections = np.ones(eigenvalues.shape + (1,))

    dos, integrated = tetrahedron_projected_dos(
        tetrahedra, eigenvalues, weights, projections, energies
    )
    reference = compute_dos(
        eigenvalues, weights, energies,
        "tetrahedra-lin" if kind == "linear" else "tetrahedra-opt",
        tetrahedra=tetrahedra,
    )
    assert np.abs(np.asarray(dos)[:, 0] - reference.dos).max() < 1e-10
    assert np.abs(np.asarray(integrated)[:, 0] - reference.integrated).max() < 1e-10


def test_bloechls_weights_are_refused_for_a_projection():
    """``do_projwfc`` substitutes the linear method; nothing here guesses."""
    eigenvalues, weights = _free_electron(4)
    with pytest.raises(ValueError, match="Bloechl"):
        tetrahedron_projected_dos(
            _tetrahedra("bloechl", 4), eigenvalues, weights,
            np.ones(eigenvalues.shape + (1,)), np.linspace(0.0, 1.0, 5),
        )


def test_the_projected_grid_is_one_point_longer_than_the_dos_grid():
    """``partialdos`` loops ``0..ne``; ``dos.f90`` writes ``1..ndos``."""
    eigenvalues = np.array([[0.0, 0.5], [0.1, 0.7]])
    plain = energy_grid(eigenvalues, delta_e=0.01)
    projected = partial_energy_grid(eigenvalues, delta_e=0.01)
    assert projected.size == plain.size + 1
    assert np.abs(projected[: plain.size] - plain).max() < 1e-14
    assert projected[-1] == pytest.approx(plain[-1] + 0.01)


# --------------------------------------------------------------------------
# The channel table
# --------------------------------------------------------------------------


def test_silicons_channels_are_one_s_and_three_p_per_atom(pseudo_dir):
    from defuqumat.system.structure import Species, Structure

    pseudo = read_upf(pseudo_dir / "Si.pz-vbc.UPF")
    structure = Structure(
        positions=np.zeros((2, 3)),
        types=(0, 0),
        species=(Species("Si", 28.086, "Si.pz-vbc.UPF"),),
    )
    channels = projection_channels((pseudo,), structure)

    assert len(channels) == 8
    assert [c.m_label for c in channels[:4]] == ["s", "pz", "px", "py"]
    assert [c.atom for c in channels] == [0] * 4 + [1] * 4
    # ``wfc #`` is the orbital's index in the file, which is what a filpdos file
    # name carries: ``pdos_atm#1(Si)_wfc#2(p)``.
    assert [c.wfc for c in channels[:4]] == [1, 2, 2, 2]
    assert "state #   1" in channel_table(channels)


def test_the_m_labels_are_ylmr2s_order():
    """``print_lowdin``'s ``lm_label_global_frame``, letter for letter."""
    assert L_LABELS == ("s", "p", "d", "f")
    assert M_LABELS[1] == ("z", "x", "y")
    assert M_LABELS[2] == ("z2", "xz", "yz", "x2-y2", "xy")
    assert len(M_LABELS[3]) == 7


# --------------------------------------------------------------------------
# Löwdin charges
# --------------------------------------------------------------------------


def test_lowdin_charges_use_the_weights_that_carry_the_k_point_weight(pseudo_dir):
    """``print_proj`` multiplies by ``wg``, which is ``w_k f_kb`` and not ``f``."""
    from defuqumat.system.structure import Species, Structure

    pseudo = read_upf(pseudo_dir / "Si.pz-vbc.UPF")
    structure = Structure(
        positions=np.zeros((1, 3)),
        types=(0,),
        species=(Species("Si", 28.086, "Si.pz-vbc.UPF"),),
    )
    channels = projection_channels((pseudo,), structure)  # s, pz, px, py

    # Two k-points of unequal weight, one band, all of it on the s channel.
    projections = np.zeros((1, 2, 4, 1))
    projections[:, :, 0, :] = 1.0
    occupations = np.array([[[0.25], [0.75]]])

    charges = lowdin_charges(projections, occupations, channels, nat=1, nelec=1.0)
    assert charges.charges.shape == (1, 2)
    assert charges.charges[0, 0] == pytest.approx(1.0)  # s
    assert charges.charges[0, 1] == pytest.approx(0.0)  # p
    assert charges.spilling == pytest.approx(0.0)
    assert charges.total[0] == pytest.approx(1.0)


# --------------------------------------------------------------------------
# What is refused
# --------------------------------------------------------------------------


def _stub(nsym: int = 1, use_symmetry: bool = False, **system):
    """The smallest object :func:`atomic_projections` inspects before it works."""
    from types import SimpleNamespace

    return SimpleNamespace(
        system=SimpleNamespace(**system),
        use_symmetry=use_symmetry,
        symmetries=SimpleNamespace(nsym=nsym),
    )


@pytest.mark.parametrize("augmented", [False, True], ids=["nc", "us-paw"])
def test_a_symmetrised_magnetic_spin_orbit_projection_is_not_refused(augmented):
    """``sym_proj_so``'s ``domag`` branch is implemented, for every dataset.

    It was refused until 2026-11-27. The magnetic group average (no Kramers
    average, ``m_j -> -m_j`` under a time-reversed operation) is measured on
    nickel along z, (1,1,1) and (1,2,0)
    (``tests/regression/test_spinor_projection_symmetry.py``,
    ``notes/incompat/I17-mag.md``). The stub gets past every guard and fails
    later for want of a real calculation, which says no refusal stopped it.
    """
    calculation = _stub(noncolin=True, lspinorb=True, domag=True, nsym=16,
                        use_symmetry=True)
    calculation.is_ultrasoft = augmented
    with pytest.raises(Exception) as caught:
        atomic_projections(calculation, None)
    assert not isinstance(caught.value, NotImplementedError), caught.value


def test_a_symmetrised_nonmagnetic_spin_orbit_projection_is_not_refused():
    """The other half of the same guard: ``domag = False`` gets past it.

    It fails later for want of a real calculation -- an ``AttributeError`` on
    the stub -- which is what says no refusal stopped it.
    """
    with pytest.raises(Exception) as caught:
        atomic_projections(
            _stub(noncolin=True, lspinorb=True, domag=False, nsym=48,
                  use_symmetry=True), None
        )
    assert not isinstance(caught.value, NotImplementedError), caught.value


def test_the_spin_orbit_rotation_keeps_each_j_shell_to_itself(pseudo_dir):
    """``d_matrix_so``'s ``D^j`` as ``conj(M_j) (D^l x conj(U)) M_j^T``.

    A rotation commutes with ``J^2``, so between the two ``j = l +- 1/2``
    shells of one ``l`` the block has to vanish and each shell's own block has
    to be unitary. Both hold only if the SU(2) convention of
    ``spin_rotations`` and the complex-harmonic one of ``rot_ylm`` and
    ``spinor`` agree, which no ground state is needed to test. On fcc platinum's
    48 operations, ``l = 1, 2, 3``: ``conj(U)`` leaves a cross block of 1.1e-15;
    ``U``, ``U^T`` and ``U^dagger`` leave 0.99, so the check can tell them
    apart.
    """
    from pathlib import Path

    from defuqumat import Calculator
    from defuqumat.paw.symmetry import harmonic_rotations
    from defuqumat.pseudo.atomic import _spin_angle_matrix
    from defuqumat.system.symmetry import spin_rotations

    case = Path(__file__).resolve().parents[1] / "data" / "qe" / "pt-soc.in"
    # The system alone: the group is the input's, and building the plane-wave
    # basis to reach ``Calculation.symmetries`` would be most of the cost.
    system = Calculator.from_file(case, pseudo_dir=pseudo_dir).system
    symmetries = system.symmetry_group()
    assert symmetries.nsym == 48 and not system.domag
    rotations = harmonic_rotations(system.cell, symmetries, 3)
    spins = spin_rotations(system.cell, symmetries)

    def cross_and_unitarity(spin):
        cross = unitarity = 0.0
        for l in (1, 2, 3):
            width = 2 * l + 1
            a = np.einsum("sqp,snm->spmqn", spin, rotations[l]).reshape(
                symmetries.nsym, 2 * width, 2 * width)
            shells = [_spin_angle_matrix(l, j).reshape(-1, 2 * width)
                      for j in (l - 0.5, l + 0.5)]
            for i, left in enumerate(shells):
                for k, right in enumerate(shells):
                    block = np.einsum("ca,sab,db->scd", np.conj(left), a, right)
                    if i != k:
                        cross = max(cross, np.abs(block).max())
                        continue
                    product = np.einsum("scd,sed->sce", block, np.conj(block))
                    unitarity = max(unitarity, np.abs(
                        product - np.eye(len(left))).max())
        return cross, unitarity

    cross, unitarity = cross_and_unitarity(np.conj(spins))
    assert cross < 1.0e-12 and unitarity < 1.0e-12
    # The guard fires: the unconjugated spin matrix mixes the two shells.
    assert cross_and_unitarity(spins)[0] > 0.5


def test_a_time_reversed_operation_takes_the_m_j_partners_row(pseudo_dir):
    """``sym_proj_so``'s ``t_rev`` branch against the antiunitary operator
    built a second way.

    QE's rule is the row of ``-m_j`` in the *unitary* ``D^j`` of the spatial
    operation (``ind = 2 jj + 2 - ind0``, ``d_matrix_so`` reads ``sr`` alone).
    The second construction knows nothing of ``m_j``: an antiunitary ``theta``
    acts on the product basis ``|l m> |sigma>`` with ``spin_rotations``'s
    ``i sigma_y U*`` and conjugates the coefficients of whatever it acts on,
    so on the spin-angle functions it is ``M_j A' M_j^T``, with the same
    conjugation on both ``M_j`` where a unitary operation has
    ``conj(M_j) A M_j^T``. The two have to agree row by row up to one phase
    (``T |j m_j> = eta |j, -m_j>``, and ``|eta| = 1`` leaves every modulus
    alone), and the tables :func:`build_projection_symmetry` hands the
    projection have to be QE's rows.

    On nickel with its moment along (1,1,1): 12 operations, 6 time-reversed,
    dense ``D^j``. The controls fail: the unflipped row (the operation treated
    as unitary) and the unitary formula on ``i sigma_y U*``.
    """
    from pathlib import Path

    from defuqumat import Calculator
    from defuqumat.paw.symmetry import harmonic_rotations
    from defuqumat.projwfc.projections import build_projection_symmetry
    from defuqumat.pseudo.atomic import _spin_angle_matrix
    from defuqumat.system.symmetry import Symmetries, spin_rotations

    case = Path(__file__).resolve().parents[1] / "data" / "qe" / "ni-soc-111.in"
    calculator = Calculator.from_file(case, pseudo_dir=pseudo_dir)
    system = calculator.system
    symmetries = system.symmetry_group()
    t_rev = symmetries.t_rev_array() == 1
    assert system.domag and symmetries.nsym == 12 and t_rev.sum() == 6
    rotations = harmonic_rotations(system.cell, symmetries, 2)
    antiunitary = spin_rotations(system.cell, symmetries)  # i sigma_y U*
    unitary = spin_rotations(system.cell, Symmetries(
        rotations=symmetries.rotations, translations=symmetries.translations))

    def product(spin, l):
        width = 2 * l + 1
        return np.einsum("sqp,snm->spmqn", np.conj(spin), rotations[l]).reshape(
            symmetries.nsym, 2 * width, 2 * width)

    def row_overlap(left, right):
        """``min_r |<left_r|right_r>|``: one where the rows agree up to a phase."""
        return np.abs(np.einsum("rc,rc->r", np.conj(left), right)).min()

    worst = cross = 1.0
    unflipped = naive = 0.0
    for l in (0, 1, 2):
        for j in ((0.5,) if l == 0 else (l - 0.5, l + 0.5)):
            flat = _spin_angle_matrix(l, j).reshape(int(2 * j + 1), -1)
            qe = np.einsum("ca,sab,db->scd", np.conj(flat), product(unitary, l), flat)
            direct = np.einsum("ca,sab,db->scd", flat, product(antiunitary, l), flat)
            wrong = np.einsum("ca,sab,db->scd", np.conj(flat),
                              product(antiunitary, l), flat)
            for s in np.flatnonzero(t_rev):
                worst = min(worst, row_overlap(qe[s][::-1], direct[s]))
                unflipped = max(unflipped, 1.0 - row_overlap(qe[s], direct[s]))
                naive = max(naive, 1.0 - row_overlap(wrong[s], direct[s]))
            if l > 0:
                # The antiunitary operator commutes with J^2 too: no weight
                # leaks into the other j shell of the same l.
                other = _spin_angle_matrix(l, 2 * l - j).reshape(
                    int(2 * (2 * l - j) + 1), -1)
                leak = np.einsum("ca,sab,db->scd", flat, product(antiunitary, l),
                                 other)
                cross = min(cross, 1.0 - np.abs(leak[t_rev]).max())
    assert worst > 1.0 - 1.0e-12
    assert cross > 1.0 - 1.0e-12
    assert unflipped > 0.1 and naive > 0.1

    # The tables the projection contracts are QE's rows.
    channels = projection_channels(calculator.pseudos, system.structure,
                                   True, True)
    tables = build_projection_symmetry(
        channels, system.cell, system.structure, symmetries, domag=True)
    assert tables.partner is None and tables.nsym == 12
    coefficients = np.asarray(tables.coefficients)
    for channel in channels:
        flat = _spin_angle_matrix(channel.l, channel.j).reshape(
            int(2 * channel.j + 1), -1)
        size = flat.shape[0]
        qe = np.einsum("ca,sab,db->scd", np.conj(flat),
                       product(unitary, channel.l), flat)
        for s in range(symmetries.nsym):
            row = size - 1 - channel.m if t_rev[s] else channel.m
            assert np.allclose(coefficients[s, channel.index, :size], qe[s, row],
                               atol=1.0e-12)

    # A group with time-reversed operations belongs to a magnetic run; left at
    # ``domag=False`` the tables would carry the -m_j row and the nonmagnetic
    # Kramers average together, so that is an error.
    with pytest.raises(ValueError, match="domag=True"):
        build_projection_symmetry(
            channels, system.cell, system.structure, symmetries)


def test_a_time_reversed_operation_gathers_from_the_image_atom(pseudo_dir):
    """``sym_proj_so``'s ``nb = irt(isym, na)`` under ``t_rev = 1``, on two atoms.

    Time reversal moves no atom, so an operation that is a symmetry only with
    it gathers from the image of the spatial operation, the same ``irt`` as a
    unitary one. The check needs no ground state: put amplitudes on atom A
    only and symmetrise. Each ``D^j`` is unitary and the ``-m_j`` row is a
    permutation of the rows, so the weight a shell of atom B receives is
    ``||p_A||^2`` times the fraction of operations that send B to A, and A
    keeps the rest.

    On hcp cobalt with its moment along c (24 operations, 12 time-reversed, 6
    of those 12 and 6 of the unitary ones exchange the atoms) that fraction is
    1/2. Gathering from the column's own atom under the time-reversed
    operations gives 1/4, which the one-atom nickel test above cannot see.
    """
    from pathlib import Path

    import jax.numpy as jnp

    from defuqumat import Calculator
    from defuqumat.projwfc.projections import build_projection_symmetry
    from defuqumat.system.symmetry import atom_mapping

    case = Path(__file__).resolve().parents[1] / "data" / "qe" / "co-hcp-soc-z.in"
    calculator = Calculator.from_file(case, pseudo_dir=pseudo_dir)
    system = calculator.system
    symmetries = system.symmetry_group()
    t_rev = symmetries.t_rev_array() == 1
    swaps = atom_mapping(system.cell, system.structure, symmetries)[:, 1] == 0
    # Not a null: time-reversed operations do exchange the atoms here, and
    # gathering from the own atom under them would change the fraction.
    assert symmetries.nsym == 24 and t_rev.sum() == 12
    assert (swaps & t_rev).sum() == 6 and (swaps & ~t_rev).sum() == 6

    channels = projection_channels(calculator.pseudos, system.structure, True, True)
    tables = build_projection_symmetry(
        channels, system.cell, system.structure, symmetries, domag=True)
    rng = np.random.default_rng(7)
    proj0 = rng.normal(size=(len(channels), 3)) + 1j * rng.normal(size=(len(channels), 3))
    on_b = np.array([channel.atom == 1 for channel in channels])
    proj0[on_b] = 0.0
    out = np.asarray(tables.apply(jnp.asarray(proj0)))

    fraction = swaps.sum() / symmetries.nsym
    for channel in channels:
        if channel.atom != 0 or channel.m != 0:
            continue
        shell = (channel.wfc, channel.l, channel.j)
        in_a = [c.index for c in channels if c.atom == 0 and (c.wfc, c.l, c.j) == shell]
        in_b = [c.index for c in channels if c.atom == 1 and (c.wfc, c.l, c.j) == shell]
        norm = (np.abs(proj0[in_a]) ** 2).sum(axis=0)
        np.testing.assert_allclose(out[in_b].sum(axis=0), fraction * norm, rtol=1e-10)
        np.testing.assert_allclose(out[in_a].sum(axis=0), (1 - fraction) * norm,
                                   rtol=1e-10)


def test_a_noncollinear_projection_without_spin_orbit_is_no_longer_refused():
    """``partialdos_nc``'s ``nspin0 = 2`` layout is implemented (``OPEN.md`` E3).

    The orbitals for that branch always existed (``atomic_wfc_nc``, an up and a
    down copy of each harmonic) and the labels carried their ``s_z``; what was
    missing was routing such a run's columns into an up or a down *density of
    states*, which :func:`~defuqumat.workflows.pdos.split_spin_columns` now does.

    It gets past the refusal and fails later for want of a real calculation --
    an ``AttributeError`` on the stub -- which is what says no refusal stopped
    it. The physics is in ``tests/regression/test_noncollinear_pdos.py``, where
    the collinear limit checks it against an LSDA run.

    A *relativistic* dataset never reaches this branch: ``Calculation`` already
    refuses ``has_so`` without ``lspinorb`` where QE calls ``average_pp``.
    """
    with pytest.raises(Exception) as caught:
        atomic_projections(_stub(noncolin=True, lspinorb=False), None)
    assert not isinstance(caught.value, NotImplementedError), caught.value


def test_a_spinor_projection_is_not_refused_without_symmetry():
    """The guard must not fire on the path its own message recommends.

    It gets past the refusal and fails later for want of a real calculation --
    an ``AttributeError`` on the stub -- which is what says the refusal was not
    what stopped it.
    """
    with pytest.raises(Exception) as caught:
        atomic_projections(_stub(noncolin=True, lspinorb=True), None)
    assert not isinstance(caught.value, NotImplementedError)


def test_an_unknown_projector_set_is_refused():
    assert PROJECTION_KINDS[0] == "ortho-atomic"  # projwfc.x's only one
    with pytest.raises(ValueError, match="unknown projector set"):
        atomic_projections(_stub(noncolin=False), None, kind="wf")
