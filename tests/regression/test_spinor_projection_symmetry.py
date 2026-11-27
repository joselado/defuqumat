"""``sym_proj_nc``: the group average of a projection when the columns carry a
spin as well as an ``m``.

A noncollinear column without spin-orbit coupling is ``|l m> x |sigma>``, so a
point-group operation turns two things at once -- the real harmonics among
themselves and the spin frame the spinor is written in -- and the operator the
group average runs over is the tensor product ``D^l x conj(U)``. Averaging the
``m`` indices alone leaves the spin frame where it was, which is a smooth,
normalised, plausible projection of the wrong thing.

**What the test is.** The projection is a sum over the Brillouin zone, so a
reduced wedge and the closed grid have to give the same Loewdin charge in every
column, and the wedge only does if the average is over the right operator. The
closed grid is the reference and it shares nothing with the wedge but the
ground state: different k-points, different weights, no symmetrisation at all.

**Two cells, because neither can do the job alone, and that is the point.**

* ``h4-cycloid-90.in`` is four hydrogens with their moments turned 90 degrees
  from one another. Hydrogen carries an ``s`` shell only, so ``D^l`` is the
  number one and the *whole* symmetrisation is the spin factor. Without it the
  wedge misses the closed grid by 3.8e-4 electrons, which is exactly what no
  symmetrisation at all gives; with it, 4.1e-6.
* ``ni-noncol-111.in`` is nickel with its moment along a three-fold axis, and
  it exists because ``ni-ldau-noncol.in`` -- the same crystal with the moment
  along ``z`` -- **cannot tell any spin convention from any other**. Every one
  of that cell's operations turns the spin about ``z``, so its 2x2 matrix is
  diagonal, the phase factors out of a modulus, and the right matrix, its
  transpose, its conjugate and the identity all agree to the last digit. On the
  three-fold cell they do not: ``U``, ``U^T`` and ``U^dagger`` are wrong by
  3.9e-2, 2.1e-2 and 2.1e-2 electrons where ``conj(U)`` is 1.1e-5.

Only ``conj(U)`` passes both, which is what pins it, and it is what the
harmonic factor already does one index over: the contraction is on the *first*
index, so what multiplies the projection is ``D^T = D^{-1}``, the inverse
operation, and the spin factor has to be the inverse of the same operation.

**The spin-orbit case is the same operator in another basis.** Its columns are
``|j m_j>`` and ``sym_proj_so`` contracts ``d_matrix_so``'s ``D^j``, which is
``conj(M_j) (D^l x conj(U)) M_j^T`` with ``M_j`` the spin-angle map the orbitals
are built with; a nonmagnetic run averages each column with its Kramers partner
as well. It is checked on fcc platinum, ultrasoft and PAW, by the same wedge
against the closed grid, and the closed grid's columns against ``projwfc.x``'s
own (``lsym = .false.``).

**A magnetic spin-orbit run** (``sym_proj_so``'s ``domag`` branch) has no
Kramers average and, under an operation that is a symmetry only with time
reversal, takes the row of ``-m_j``. It is checked on fcc nickel with the
moment along z, (1,1,1) and (1,2,0), and on hcp cobalt along c, whose
time-reversed operations include ones that exchange the two atoms, by the
wedge against the closed grid (norm-conserving nickel, PAW nickel, ultrasoft
cobalt) and by the wedge against ``projwfc.x``'s own symmetrised wedge
(``lsym = .true.``), k-point by k-point. The ultrasoft nickel closed grid
diverges in ``pw.x`` and here alike, so that cell's check is ``projwfc.x``.
A compensated magnet, type-II nickel with opposite moments on one species
(a ``STARTING_MOMENTS`` card, which ``pw.x`` cannot read), is checked by the
wedge against the closed grid alone: there its time-reversed operations
exchange the two sublattices.
"""

from functools import lru_cache
from pathlib import Path

import jax
import numpy as np
import pytest

from defuqumat import Calculator
from defuqumat.projwfc.projections import atomic_projections, calculation_channels

pytestmark = [pytest.mark.regression, pytest.mark.slow]

CASES = Path(__file__).resolve().parents[1] / "data" / "qe"
PSEUDO = Path(__file__).resolve().parents[1] / "data" / "pseudo"


@pytest.fixture(autouse=True)
def _drop_compiled_code():
    """``CLAUDE.md``'s rule for a file that runs several cells: keep the
    results, drop the executables."""
    yield
    jax.clear_caches()


@lru_cache(maxsize=2)
def _converged(stem):
    calc = Calculator.from_file(CASES / stem, pseudo_dir=PSEUDO)
    return calc, calc.get_scf()


@lru_cache(maxsize=2)
def _converged_as_pwx(stem):
    """The same cell under ``pw.x``'s own noncollinear GGA, the Kubler form.

    A comparison with ``projwfc.x`` is a comparison with ``pw.x``'s ground state,
    and a magnetic spin-orbit state under this code's default ``'grad_m'`` is
    another functional's (``OPEN.md`` Part XXXIII item 3, ``PLAN.md`` P201): on
    these cells it moved the occupied eigenvalues by up to 6.8e-4 eV (nickel) and
    1.4e-2 eV (cobalt).
    """
    text = (CASES / stem).read_text()
    assert "noncolin = .true.," in text, stem
    text = text.replace("noncolin = .true.,",
                        "noncolin = .true., noncollinear_gga = 'kubler',")
    calc = Calculator.from_text(text, pseudo_dir=PSEUDO)
    return calc, calc.get_scf()


def _column_charges(calc, scf, symmetrize):
    """``sum_k sum_n f_nk |<phi_c|S|psi_nk>|^2``, one number per column.

    ``occupations`` already carries the k-point weight -- summing it over ``k``
    and ``n`` gives the electron count -- so the weights are not applied again
    here, which would square them.
    """
    projections = np.asarray(
        atomic_projections(calc.calculation, scf.wavefunctions,
                           symmetrize=symmetrize)
    )
    occupations = np.asarray(scf.occupations)
    if occupations.ndim == 2:
        occupations = occupations[None]
    return np.einsum("skcn,skn->c", projections, occupations)


#: ``(wedge, closed, what the symmetrisation has to reach, what dropping it
#: costs)``. The last two are measured, not chosen: see the module docstring.
PAIRS = (
    ("ni-noncol-111.in", "ni-noncol-111-nosym.in", 1.0e-4, 1.0e-2),
    ("h4-cycloid-90.in", "h4-cycloid-90-nosym.in", 1.0e-5, 1.0e-4),
)


@pytest.mark.parametrize("wedge, closed, tolerance, floor", PAIRS)
def test_the_wedge_reproduces_the_closed_grid(wedge, closed, tolerance, floor):
    calc_w, scf_w = _converged(wedge)
    calc_c, scf_c = _converged(closed)
    assert scf_w.converged and scf_c.converged
    # The two runs have to be the same ground state before their projections can
    # be compared at all.
    assert abs(scf_w.total_energy - scf_c.total_energy) < 1.0e-7

    symmetrised = _column_charges(calc_w, scf_w, symmetrize=True)
    reference = _column_charges(calc_c, scf_c, symmetrize=False)
    assert np.abs(symmetrised - reference).max() < tolerance

    # **And the guard has to fire.** A test that only checks the symmetrised
    # number passes on a cell where the symmetrisation does nothing, which is
    # how a group average over the wrong operator survives: the unsymmetrised
    # wedge must be measurably wrong on the same cell.
    raw = _column_charges(calc_w, scf_w, symmetrize=False)
    assert np.abs(raw - reference).max() > floor


def test_the_operator_is_unitary_per_operation():
    """``d_matrix_nc``'s own check, and it is cheap enough to keep.

    Each operation's ``D^l x conj(U)`` is a product of two unitary matrices, so
    the assembled coefficient block has to be unitary shell by shell. It is the
    one property that catches a mis-shaped gather without running anything.
    """
    from defuqumat.projwfc.projections import build_projection_symmetry

    calc, _ = _converged("ni-noncol-111.in")
    channels = calculation_channels(calc.calculation)
    symmetry = build_projection_symmetry(
        channels, calc.system.cell, calc.system.structure,
        calc.calculation.symmetries,
    )
    coefficients = np.asarray(symmetry.coefficients)  # (nsym, nwfc, mmax)
    assert np.iscomplexobj(coefficients)

    # One shell at a time -- ``(atom, wfc, l)``, not ``l`` alone, since two
    # shells of the same ``l`` are two gather blocks and stacking them is not a
    # square matrix.
    shells = {(c.atom, c.wfc, c.l) for c in channels}
    for atom, wfc, l in shells:
        columns = [c.index for c in channels
                   if (c.atom, c.wfc, c.l) == (atom, wfc, l)]
        block = coefficients[:, columns, : 2 * (2 * l + 1)]
        identity = np.eye(len(columns))
        for s in range(symmetry.nsym):
            product = block[s] @ block[s].conj().T
            assert np.abs(product - identity).max() < 1.0e-10


def _read_filproj(path):
    """``projwfc.x``'s ``filproj``: ``proj[nwfc, nbnd, nk]``, ten decimals."""
    lines = path.read_text().splitlines()
    index = 0
    while True:
        parts = lines[index].split()
        if len(parts) == 3 and all(p.lstrip("-").isdigit() for p in parts):
            natomwfc, nk, nbnd = map(int, parts)
            break
        index += 1
    index += 2
    proj = np.zeros((natomwfc, nbnd, nk))
    for column in range(natomwfc):
        index += 1
        for _ in range(nk * nbnd):
            ik, ibnd, value = lines[index].split()
            proj[column, int(ibnd) - 1, int(ik) - 1] = float(value)
            index += 1
    return proj


#: ``(wedge, closed, the stem of projwfc.x's files for the closed grid)``.
SPIN_ORBIT = (
    ("pt-soc.in", "pt-soc-nosym.in", "pt-soc"),
    pytest.param("pt-soc-paw.in", "pt-soc-paw-nosym.in", "pt-soc-paw",
                 id="pt-soc-paw"),
)


@pytest.mark.parametrize("wedge, closed, stem", SPIN_ORBIT)
def test_the_spin_orbit_wedge_reproduces_the_closed_grid(wedge, closed, stem):
    """``sym_proj_so``: the wedge's ``|j m_j>`` charges, column by column.

    Three numbers, each on the occupation-weighted column charge, which is blind
    to the rotation a degenerate eigensolver is free in (rule D4) where a single
    band's projection is not:

    * the symmetrised wedge against the closed grid of this code;
    * the symmetrised wedge against ``projwfc.x``'s columns on the closed grid,
      weighted with the closed run's occupations, which shares nothing with the
      wedge but the input;
    * the unsymmetrised wedge, which has to miss, or the first two prove nothing.

    The Kramers partner average is invisible here: platinum has inversion, so a
    Kramers pair at one ``k`` already carries equal ``m_j`` and ``-m_j`` weight
    once summed, and only a per-band projection could see it.
    """
    filproj = CASES / f"reference.{stem}.projwfc_up"
    calc_w, scf_w = _converged(wedge)
    assert calc_w.calculation.use_symmetry
    assert calc_w.calculation.symmetries.nsym == 48
    assert not calc_w.system.domag
    calc_c, scf_c = _converged(closed)
    assert scf_w.converged and scf_c.converged
    energy_gap = abs(scf_w.total_energy - scf_c.total_energy)
    assert energy_gap < 1.0e-6

    symmetrised = _column_charges(calc_w, scf_w, symmetrize=True)
    closed_grid = _column_charges(calc_c, scf_c, symmetrize=False)
    raw = _column_charges(calc_w, scf_w, symmetrize=False)

    occupations = np.asarray(scf_c.occupations).reshape(
        np.asarray(scf_c.eigenvalues).shape[-2:])  # (nk, nbnd)
    reference = np.einsum("cnk,kn->c", _read_filproj(filproj), occupations)

    against_closed = np.abs(symmetrised - closed_grid).max()
    against_qe = np.abs(symmetrised - reference).max()
    unsymmetrised = np.abs(raw - closed_grid).max()
    print(f"\n{stem}: |E_wedge - E_closed| = {energy_gap:.3e} Ry; columns: "
          f"wedge-closed {against_closed:.3e}, wedge-projwfc {against_qe:.3e}, "
          f"closed-projwfc {np.abs(closed_grid - reference).max():.3e}, "
          f"unsymmetrised {unsymmetrised:.3e}")
    # Measured on D22 (2026-10-16): wedge against closed grid 3.7e-7 (ultrasoft)
    # and 5.2e-9 (PAW) electrons; against projwfc.x 1.7e-6 and 2.2e-6, which is
    # the closed grid's own distance from projwfc.x (2.0e-6 and 2.2e-6); the
    # unsymmetrised wedge misses by 7.5e-2 on both.
    assert against_closed < 1.0e-5
    assert against_qe < 1.0e-5
    assert unsymmetrised > 1.0e-2


# --------------------------------------------------------------------------
# The magnetic spin-orbit run: sym_proj_so's domag branch
# --------------------------------------------------------------------------


class _Rule:
    """The projection under one of the time-reversal rules the controls need.

    ``"flip"`` is ``sym_proj_so``'s (the ``-m_j`` row); ``"unitary"`` treats a
    time-reversed operation as unitary, ``"naive"`` puts ``i sigma_y U*``
    through the unitary formula, ``"drop"`` leaves the operation out. The
    switch is private to ``build_projection_symmetry`` and is reached here by
    wrapping it, so no public keyword carries a wrong rule. ``"irt"`` is a
    mutation of the gather instead: QE's row, but a time-reversed operation
    draws on the column's own atom rather than on its image.
    """

    def __init__(self, rule):
        self.rule = rule

    def __enter__(self):
        import functools

        import defuqumat.projwfc.projections as projections

        self.module = projections
        self.original = projections.build_projection_symmetry
        self.mapping = projections.atom_mapping
        projections.build_projection_symmetry = functools.partial(
            self.original,
            _time_reversed="flip" if self.rule == "irt" else self.rule)
        if self.rule == "irt":
            original_mapping = self.mapping

            def own_atom(cell, structure, symmetries):
                mapping = np.array(original_mapping(cell, structure, symmetries))
                reversed_ = np.asarray(symmetries.t_rev_array()) == 1
                mapping[reversed_] = np.arange(mapping.shape[1])
                return mapping

            projections.atom_mapping = own_atom

    def __exit__(self, *exc):
        self.module.build_projection_symmetry = self.original
        self.module.atom_mapping = self.mapping


#: ``(wedge, closed, operations, time-reversed, the rules that must miss, by
#: how much)``. Along z every operation is diagonal in ``m_j`` once the
#: time-reversed ones take the ``-m_j`` row, so the group average changes no
#: column: dropping the time-reversed operations and not symmetrising at all
#: are nulls there, and only the row tells the rules apart. Along (1,1,1) the
#: matrices are dense and the unsymmetrised wedge misses too, while dropping
#: the time-reversed operations is still an exact null, at every k: the
#: two-fold axis (1,-1,0) with time reversal is in the group and sends z to
#: -z, and the part of the average the time-reversed operations carry is odd
#: under it, so it has no diagonal element in a basis quantized along z.
#: Along (1,2,0) the only time-reversed rotation is about z itself, and every
#: wrong rule misses (``notes/incompat/I17-mag.md``).
MAGNETIC = (
    ("ni-soc-z.in", "ni-soc-z-nosym.in", 16, 8, ("unitary", "naive"), 1.0e-2),
    ("ni-soc-111.in", "ni-soc-111-nosym.in", 12, 6, ("unitary", "naive", "raw"),
     1.0e-2),
    ("ni-soc-120.in", "ni-soc-120-nosym.in", 4, 2,
     ("unitary", "naive", "drop", "raw"), 1.0e-3),
    # The PAW dataset, where ``S`` carries ``qq_so``. Its closed grid takes 49
    # SCF iterations and 4.3 minutes on one core. The ultrasoft nickel twin is
    # not here: its closed grid did not converge in 100 iterations, in pw.x 7.5
    # as in this code, at ecutrho = 280 (pw.x finds |m| > n on 97 per cent of
    # the grid from the second iteration), so its check is projwfc.x's wedge
    # (the test below). The ultrasoft closed grid that does converge is
    # cobalt's.
    ("ni-soc-111-paw.in", "ni-soc-111-paw-nosym.in", 12, 6,
     ("unitary", "naive", "raw"), 1.0e-2),
    # Two atoms: hcp cobalt along c, where 6 of the 12 time-reversed operations
    # exchange the atoms. ``irt`` (QE's row, the column's own atom gathered)
    # misses by half of the unsymmetrised wedge, as it must when half the
    # time-reversed operations move the atom.
    ("co-hcp-soc-z.in", "co-hcp-soc-z-nosym.in", 24, 12,
     ("unitary", "naive", "irt", "raw"), 5.0e-3),
)


@pytest.mark.parametrize("wedge, closed, nsym, nrev, misses, by", MAGNETIC)
def test_the_magnetic_spin_orbit_wedge_reproduces_the_closed_grid(
        wedge, closed, nsym, nrev, misses, by):
    """``sym_proj_so``'s ``domag`` branch: the wedge's ``|j m_j>`` charges.

    The closed grid is ``nosym`` and ``noinv`` on the whole unshifted 4x4x4
    grid, which shares nothing with the group average. Every wrong rule that
    the cell can see has to miss by a thousand times the floor or more, or the
    agreement of the right one proves nothing.
    """
    calc_w, scf_w = _converged(wedge)
    symmetries = calc_w.calculation.symmetries
    assert calc_w.calculation.use_symmetry and calc_w.system.domag
    assert symmetries.nsym == nsym and symmetries.t_rev_array().sum() == nrev
    calc_c, scf_c = _converged(closed)
    assert scf_w.converged and scf_c.converged
    # Measured 4.5e-13 Ry (norm-conserving), 5.0e-9 (PAW), 3.3e-8 (cobalt).
    assert abs(scf_w.total_energy - scf_c.total_energy) < 1.0e-7
    moment_w = np.asarray(scf_w.magnetization_vector)
    moment_c = np.asarray(scf_c.magnetization_vector)
    assert np.linalg.norm(moment_w) > 0.5
    assert np.abs(moment_w - moment_c).max() < 1.0e-4

    reference = _column_charges(calc_c, scf_c, symmetrize=False)
    with _Rule("flip"):
        right = _column_charges(calc_w, scf_w, symmetrize=True)
    wrong = {"raw": _column_charges(calc_w, scf_w, symmetrize=False)}
    for rule in ("unitary", "naive", "drop", "irt"):
        with _Rule(rule):
            wrong[rule] = _column_charges(calc_w, scf_w, symmetrize=True)
    floor = np.abs(right - reference).max()
    missed = {rule: np.abs(q - reference).max() for rule, q in wrong.items()}
    print(f"\n{wedge}: wedge-closed {floor:.3e}; "
          + ", ".join(f"{rule} {value:.3e}" for rule, value in missed.items()))
    # Measured 2026-11-26 on the workstation (notes/incompat/I17-mag.md):
    # along z 3.7e-8 electrons, the unitary rule 6.8e-2 (half of the closed
    # grid's largest m_j against -m_j asymmetry, 0.137), the naive one 0.44;
    # along (1,1,1) 1.2e-6, the unitary rule 4.0e-2, the naive one 0.44, the
    # unsymmetrised wedge 1.6e-2; along (1,2,0) 1.4e-6, the unitary rule,
    # the dropped operations and the unsymmetrised wedge 6.5e-3 each, the
    # naive one 0.44; PAW 1.7e-6, 4.1e-2, 0.44, 1.8e-2; cobalt 1.6e-6, the
    # unitary rule 0.23, naive 0.43, the wrong atom 1.3e-2, unsymmetrised 2.5e-2.
    assert floor < 5.0e-6
    for rule in misses:
        assert missed[rule] > by, (rule, missed[rule])


def test_the_antiferromagnets_wedge_reproduces_the_closed_grid():
    """``sym_proj_so``'s ``domag`` branch on a compensated magnet.

    Type-II nickel along +-(1,1,1) (``ni2-afm-soc-111.in``), one species with
    opposite moments: the group is -3'm', 12 operations, 6 time-reversed, and
    three of those (the inversion and the two S6) exchange the two atoms, so
    the time-reversed operations carry a column to the sublattice of the
    opposite moment and to its ``-m_j`` row at once. The S6 ``D^j`` are dense
    in the basis quantized along z. The closed grid is ``nosym`` and ``noinv``
    on the whole unshifted 3x3x3 grid, and it shares nothing with the group
    average. No ``pw.x`` input can state this cell.

    The cell has to be live first: a staggered moment that collapsed would
    leave ``q(m_j) = q(-m_j)`` on both atoms and every rule right.
    """
    from defuqumat.system.symmetry import atom_mapping

    calc_w, scf_w = _converged("ni2-afm-soc-111.in")
    calculation = calc_w.calculation
    symmetries = calculation.symmetries
    assert calculation.use_symmetry and calc_w.system.domag
    t_rev = symmetries.t_rev_array() == 1
    swaps = atom_mapping(calc_w.system.cell, calc_w.system.structure,
                         symmetries)[:, 0] == 1
    assert symmetries.nsym == 12 and t_rev.sum() == 6
    assert (t_rev & swaps).sum() == 3 and (~t_rev & swaps).sum() == 3
    calc_c, scf_c = _converged("ni2-afm-soc-111-nosym.in")
    assert scf_w.converged and scf_c.converged
    # Measured 3.1e-11 Ry.
    assert abs(scf_w.total_energy - scf_c.total_energy) < 1.0e-7

    reference = _column_charges(calc_c, scf_c, symmetrize=False)
    channels = calculation_channels(calc_c.calculation)
    # Live: the projected <J_z>, sum_c m_j q_c over an atom's columns, is
    # +0.2940 and -0.2940 (measured), and the largest q(m_j) - q(-m_j) 0.121.
    mj = np.array([c.mj for c in channels])
    atom = np.array([c.atom for c in channels])
    jz = [float((mj * reference)[atom == a].sum()) for a in (0, 1)]
    assert jz[0] > 0.1 and jz[1] < -0.1 and abs(jz[0] + jz[1]) < 1.0e-3, jz
    shell = {}
    for c in channels:
        shell.setdefault((c.atom, c.wfc, c.l, c.j), c.index)
    partner = np.array([shell[(c.atom, c.wfc, c.l, c.j)] + int(round(2 * c.j)) - c.m
                        for c in channels])
    assert np.abs(reference - reference[partner]).max() > 5.0e-2

    with _Rule("flip"):
        right = _column_charges(calc_w, scf_w, symmetrize=True)
    wrong = {"raw": _column_charges(calc_w, scf_w, symmetrize=False)}
    for rule in ("unitary", "irt"):
        with _Rule(rule):
            wrong[rule] = _column_charges(calc_w, scf_w, symmetrize=True)
    floor = np.abs(right - reference).max()
    missed = {rule: np.abs(q - reference).max() for rule, q in wrong.items()}
    print(f"\nni2-afm-soc-111: wedge-closed {floor:.3e}; <J_z> {jz[0]:+.4f} "
          f"{jz[1]:+.4f}; " + ", ".join(f"{rule} {value:.3e}"
                                        for rule, value in missed.items()))
    # Measured 2026-11-27 with the verifier's harness (notes/incompat/
    # I17-mag-ver.md): 1.23e-5 electrons, the unitary rule 6.05e-2, the own
    # atom under time reversal 3.02e-2, unsymmetrised 7.46e-2. The floor is
    # wider than the ferromagnets' 5e-6: the closed grid's net moment drifts to
    # 1.4e-4 (zero by symmetry on the wedge) and its own q_A(m_j) - q_B(-m_j)
    # is 9.7e-6, so the bound is 3e-5.
    assert floor < 3.0e-5
    for rule in ("unitary", "irt", "raw"):
        assert missed[rule] > 1.0e-2, (rule, missed[rule])


def _star_order(calculation, points):
    """For each of ``projwfc.x``'s points, the wedge point of the same star.

    The two codes reduce a magnetic grid to wedges with the same stars and
    weights but not always the same representatives or the same order (along z
    three of thirteen points differ), and a symmetrised projection is the same
    at every point of a star, so the points are matched through the group.
    """
    from defuqumat.system.symmetry import cartesian_rotations

    cell = calculation.system.cell
    symmetries = calculation.symmetries
    rotations = cartesian_rotations(cell, symmetries)
    signs = np.where(symmetries.t_rev_array() == 1, -1.0, 1.0)
    ours = np.asarray(calculation.system.kpoints.coords)
    order = []
    for point in points:
        for i, k in enumerate(ours):
            images = np.einsum("s,sij,j->si", signs, rotations, k) - point
            crystal = np.asarray(cell.k_to_crystal(images))
            if np.any(np.abs(crystal - np.round(crystal)).max(axis=1) < 1.0e-6):
                order.append(i)
                break
    assert sorted(order) == list(range(len(ours))), order
    return order


#: ``(stem, bound on QE's rule, the wrong rules that must miss by 2e-2)``.
#: Under ``pw.x``'s Kubler GGA (``_converged_as_pwx``) the two codes' floor,
#: measured on D22 2026-11-27 (``notes/incompat/xxxiii3.md``), is 1.3e-5 (z),
#: 1.5e-6 (1,1,1), 1.3e-6 (1,2,0), 1.3e-6 (ultrasoft), 2.0e-6 (PAW) and 2.3e-6
#: (cobalt). Under the default ``'grad_m'`` it was 5.4e-4, 4.9e-4, 1.1e-4,
#: 7.6e-5, 1.6e-4 and 1.9e-3, which the old bounds of 1e-3 and 5e-3 absorbed.
AGAINST_PROJWFC = (
    ("ni-soc-z", 1.0e-4, ("unitary",)),
    ("ni-soc-111", 1.0e-4, ("unitary", "raw")),
    ("ni-soc-120", 1.0e-4, ("unitary", "drop", "raw")),
    ("ni-soc-111-us", 1.0e-4, ("unitary", "raw")),
    ("ni-soc-111-paw", 1.0e-4, ("unitary", "raw")),
    ("co-hcp-soc-z", 1.0e-4, ("unitary", "irt", "raw")),
)


@pytest.mark.parametrize("stem, bound, misses", AGAINST_PROJWFC,
                         ids=[case[0] for case in AGAINST_PROJWFC])
def test_the_magnetic_spin_orbit_wedge_matches_projwfcs_own(stem, bound, misses):
    """``projwfc.x`` with ``lsym = .true.`` on the same wedge, point by point.

    The quantity is each column's occupied sum at each k, ``sum_n f_nk
    |<phi_c|psi_nk>|^2`` with the filling ``f`` between 0 and 1: blind to how
    either eigensolver, and either code's last SCF digit, mixes the occupied
    bands, and not blind to the ``m_j`` rule. Band by band the two codes agree
    only to a few 1e-3, and along z, where the group average changes nothing,
    the same few 1e-3 is there, so that is the two Hamiltonians and not the
    symmetrisation. The per-``m_j`` curves of the ``pdos_atm`` files are
    compared where both codes' states are converged.
    """
    import re

    from defuqumat.units import RY_TO_EV

    calc, scf = _converged_as_pwx(f"{stem}.in")
    calculation = calc.calculation
    assert calculation.use_symmetry and calc.system.domag
    assert calculation.noncollinear_gga == "kubler"
    reference = _read_filproj(CASES / f"reference.{stem}.projwfc_up")
    stdout = (CASES / f"reference.projwfc.{stem}").read_text()
    points = np.array([[float(x) for x in m.groups()] for m in re.finditer(
        r"^ k =\s+(\S+)\s+(\S+)\s+(\S+)", stdout, re.M)])
    order = _star_order(calculation, points)

    states = np.asarray(scf.wavefunctions)
    states = states.reshape((1,) + states.shape[-3:])
    eigenvalues = np.asarray(scf.eigenvalues).reshape(states.shape[1], -1)
    weights = np.asarray(calculation.system.kpoints.weights)
    occupations = np.asarray(scf.occupations).reshape(eigenvalues.shape)  # wg
    filling = occupations / weights[:, None]
    # The window the numbers in the record were measured with: every band
    # carrying more than 1e-3 of the largest weight anywhere (cold smearing
    # gives slightly negative ones, hence the modulus).
    largest = np.abs(occupations).max(axis=0)
    occupied = int(np.count_nonzero(largest > 1.0e-3 * largest.max()))

    def worst(projections):
        ours = np.transpose(projections[0], (1, 2, 0))  # (nwfc, nbnd, nk)
        return max(np.abs((reference[:, :occupied, j] - ours[:, :occupied, i])
                          @ filling[i, :occupied]).max()
                   for j, i in enumerate(order))

    right = worst(np.asarray(atomic_projections(calculation, states)))
    missed = {"raw": worst(np.asarray(
        atomic_projections(calculation, states, symmetrize=False)))}
    for rule in ("unitary", "drop", "irt"):
        with _Rule(rule):
            missed[rule] = worst(np.asarray(atomic_projections(calculation, states)))
    print(f"\n{stem}: occupied sums per k against projwfc.x {right:.3e}; "
          + ", ".join(f"{rule} {value:.3e}" for rule, value in missed.items()))
    # Measured 2026-11-27 under 'kubler' (notes/incompat/xxxiii3.md): 1.3e-5
    # (z), 1.5e-6 (1,1,1), 1.3e-6 (1,2,0), 1.3e-6 (ultrasoft), 2.0e-6 (PAW),
    # 2.3e-6 (cobalt); under 'grad_m' (notes/incompat/I17-mag.md) 5.4e-4 to
    # 1.9e-3. The unitary rule 0.37, 0.15, 7.9e-2, 0.16, 0.16, 0.39 and the
    # wrong atom under time reversal on cobalt 9.5e-2, the same under both.
    assert right < bound
    for rule in misses:
        assert missed[rule] > 2.0e-2, (rule, missed[rule])

    # The curves: one file per (atom, wfc, l, j), one column per m_j, in
    # increasing m_j; the run's own cold smearing, as projwfc.x reads it.
    files = sorted(CASES.glob(f"reference.{stem}.pdos_atm*"))
    shells = {(c.atom, c.wfc) for c in calculation_channels(calculation)}
    assert len(files) == len(shells), (len(files), len(shells))
    energies = np.loadtxt(files[0])[:, 0]
    pdos = calc.get_pdos(scheme="cold", degauss=0.02, delta_e=0.05 / RY_TO_EV,
                         emin=energies[0] / RY_TO_EV, emax=energies[-1] / RY_TO_EV)
    edge = (eigenvalues[:, occupied:].min() - 5 * 0.02) * RY_TO_EV
    window = energies <= edge
    assert window.sum() > 150
    # The scale is the largest curve of the cell: a small file (cobalt's 4p)
    # carries the codes' eigenvalue floor on a peak of 0.12 states/eV.
    peak = max(np.loadtxt(path)[window, 2:].max() for path in files)
    for path in files:
        columns = np.loadtxt(path)[:, 2:].T
        letter, j = path.name.split("(")[-1].rstrip(")").split("_j")
        wfc = int(re.search(r"wfc#(\d+)", path.name).group(1))
        atom = int(re.search(r"atm#(\d+)", path.name).group(1)) - 1
        mine = sorted((c for c in pdos.channels if c.wfc == wfc and c.atom == atom
                       and c.l_label == letter and abs(c.j - float(j)) < 1.0e-6),
                      key=lambda c: c.mj)
        ours = np.array([np.asarray(pdos.pdos[c.index])[:energies.size]
                         for c in mine]) / RY_TO_EV
        assert ours.shape == columns.shape, path.name
        # The file prints three significant digits; measured at most 3.3e-3 of
        # the cell's largest curve on nickel and 7.0e-3 on cobalt, held at the
        # 2e-2 the platinum curves are held to.
        gap = np.abs(ours - columns)[:, window].max()
        assert gap < 2.0e-2 * peak, (path.name, gap)
