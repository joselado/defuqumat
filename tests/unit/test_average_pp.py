"""``average_pp``: a fully-relativistic dataset in a run without spin-orbit coupling.

Nothing here runs an SCF. The transform is checked against the file's own
arrays, read here with ``ElementTree`` rather than through the reader, and
against the arithmetic of ``PW/src/average_pp.f90`` written out by hand for the
ONCVPSP layout (``l = 0`` twice, then the ``(l, j = l - 1/2)``,
``(l, j = l + 1/2)`` pairs side by side). The comparison of the averaged run
with ``pw.x`` is ``tests/regression/test_average_pp.py``.

Each refusal that is left fires here: an ultrasoft and a PAW relativistic
dataset, a DFT+U run (on the relativistic species and on another one), and the
three shapes the Fortran would turn into a NaN or a wrong pairing.
"""

import dataclasses
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from defuqumat.io.pwin import read_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.pseudo.average import average_pp, datasets_for_run
from defuqumat.pseudo.projectors import projector_channels
from defuqumat.system.builder import build_system

pytestmark = pytest.mark.unit

PSEUDO = Path(__file__).resolve().parents[1] / "data" / "pseudo"

#: The four committed fully-relativistic norm-conserving datasets.
NORM_CONSERVING = [
    "I.rel-pbe-nc-dojo.UPF",
    "Ni.rel-pbe-nc-dojo.UPF",
    "Se.rel-pbe-nc-sg15.UPF",
    "Nb.rel-pbe-nc-sg15.UPF",
]


def _file_arrays(name: str):
    """``PP_BETA``, ``PP_DIJ``, ``PP_RELBETA`` straight from the XML."""
    root = ET.parse(PSEUDO / name).getroot()
    nonlocal_ = root.find("PP_NONLOCAL")
    betas = sorted((c for c in nonlocal_ if c.tag.startswith("PP_BETA.")),
                   key=lambda c: int(c.tag.split(".")[1]))
    beta = [np.array(c.text.split(), dtype=float) for c in betas]
    lll = [int(c.attrib["angular_momentum"]) for c in betas]
    n = len(beta)
    dij = np.array(nonlocal_.find("PP_DIJ").text.split(), dtype=float).reshape(n, n)
    rel = root.find("PP_SPIN_ORB")
    jjj = [float(rel.find(f"PP_RELBETA.{i + 1}").attrib["jjj"]) for i in range(n)]
    return beta, dij, lll, jjj


def _system(tmp_path, pseudo: str, *, lspinorb=False, hubbard: str | None = None,
            extra_species: str | None = None):
    """One atom in a cubic box, read through the input parser."""
    element = pseudo.split(".")[0]
    species = f" {element} 1.0 {pseudo}\n" + (extra_species or "")
    positions = f" {element} 0.0 0.0 0.0\n"
    ntyp = 1
    if extra_species:
        ntyp = 2
        positions += f" {extra_species.split()[0]} 0.5 0.5 0.5\n"
    spin = "noncolin = .true., lspinorb = .true.," if lspinorb else ""
    text = (
        "&control\n calculation = 'scf'\n/\n"
        f"&system\n ibrav = 1, celldm(1) = 10.0, nat = {ntyp}, ntyp = {ntyp},\n"
        f" ecutwfc = 20.0, occupations = 'smearing', degauss = 0.02, {spin}\n/\n"
        "&electrons\n/\n"
        f"ATOMIC_SPECIES\n{species}"
        f"ATOMIC_POSITIONS crystal\n{positions}"
        "K_POINTS automatic\n 1 1 1 0 0 0\n"
    )
    if hubbard:
        text += f"HUBBARD (atomic)\n {hubbard}\n"
    path = tmp_path / "averaged.in"
    path.write_text(text)
    return build_system(read_pw_input(path))


# --------------------------------------------------------------------------
# The transcription
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", NORM_CONSERVING)
def test_the_projectors_are_merged_with_sqrt_d_weights(name):
    """``beta_l = [(l+1) sqrt(D+/D) beta+ + l sqrt(D-/D) beta-]/(2l+1)``.

    ``D = [(l+1) D+ + l D-]/(2l+1)``, from the file's own arrays, pair by pair.
    """
    beta, dij, lll, jjj = _file_arrays(name)
    raw = read_upf(PSEUDO / name)
    averaged = average_pp(raw)

    expected_beta, expected_d, expected_l = [], [], []
    index = 0
    while index < len(beta):
        l = lll[index]
        if l == 0:
            expected_beta.append(beta[index])
            expected_d.append(dij[index, index])
            expected_l.append(0)
            index += 1
            continue
        a, b = index, index + 1
        assert lll[b] == l and {jjj[a] - l, jjj[b] - l} == {-0.5, 0.5}
        up, down = (a, b) if jjj[a] > l else (b, a)
        mean = ((l + 1) * dij[up, up] + l * dij[down, down]) / (2 * l + 1)
        expected_beta.append(
            ((l + 1) * np.sqrt(dij[up, up] / mean) * beta[up]
             + l * np.sqrt(dij[down, down] / mean) * beta[down]) / (2 * l + 1))
        expected_d.append(mean)
        expected_l.append(l)
        index += 2

    assert [p.l for p in averaged.projectors] == expected_l == [0, 0, 1, 1, 2, 2]
    assert all(p.j is None for p in averaged.projectors)
    np.testing.assert_allclose(averaged.dij, np.diag(expected_d), rtol=0, atol=1e-14)
    for got, want in zip(averaged.projectors, expected_beta):
        np.testing.assert_allclose(got.beta, want, rtol=0, atol=1e-14)
    assert not averaged.has_so
    assert averaged.header["has_so"] == "F"
    assert averaged.kkbeta == raw.kkbeta
    # The channels a run builds: 2 + 2*3 + 2*5, against 2 + 4*3 + 4*5 unaveraged.
    assert len(projector_channels(averaged)) == 18
    assert len(projector_channels(raw)) == 34


@pytest.mark.parametrize("name", ["I.rel-pbe-nc-dojo.UPF", "Ni.rel-pbe-nc-dojo.UPF"])
def test_the_orbitals_are_averaged_and_not_renormalised(name):
    """``chi_l = [(l+1) chi+ + l chi-]/(2l+1)`` from the *renormalised* chi.

    ``upf_check_atwfc_norm`` runs in ``readpp``, before ``setup`` calls
    ``average_pp``, and nothing normalises again. The occupation is the pair's
    sum here (``average_pp`` leaves ``oc`` at its old position, which only
    DFT+U reads, and DFT+U is refused).
    """
    raw = read_upf(PSEUDO / name)
    averaged = average_pp(raw)
    orbitals = list(raw.orbitals)
    expected = []
    index = 0
    while index < len(orbitals):
        o = orbitals[index]
        if o.l == 0:
            expected.append((0, o.chi, o.occupation))
            index += 1
            continue
        p = orbitals[index + 1]
        up, down = (o, p) if o.j > o.l else (p, o)
        expected.append((o.l, ((o.l + 1) * up.chi + o.l * down.chi) / (2 * o.l + 1),
                         up.occupation + down.occupation))
        index += 2
    assert len(averaged.orbitals) == len(expected)
    for got, (l, chi, occupation) in zip(averaged.orbitals, expected):
        assert got.l == l and got.j is None
        np.testing.assert_allclose(got.chi, chi, rtol=0, atol=1e-15)
        assert got.occupation == pytest.approx(occupation)
    # Ni: 3s, 3p, 3d, 4s; the valence charge is still 18.
    assert sum(o.occupation for o in averaged.orbitals) == pytest.approx(
        sum(o.occupation for o in raw.orbitals))


def test_which_orbitals_count_is_pw_x_s_stale_oc():
    """``average_pp`` leaves ``oc`` at its old index; only its sign is read.

    ``pw.x``'s merged orbital ``n`` keeps the file's ``oc(n)``, so whether it
    counts as an atomic wavefunction (``oc >= 0``) is decided by the *file's*
    orbital ``n``. With two of nickel's orbitals flagged unbound, ``pw.x``
    keeps the merged 3s, 3p and 4s and drops the 3d; this code keeps the same
    three, and the sizes are the shells' own where they can be.
    """
    raw = read_upf(PSEUDO / "Ni.rel-pbe-nc-dojo.UPF")
    orbitals = list(raw.orbitals)  # 3s, 3p(3/2), 3p(1/2), 3d(5/2), 3d(3/2), 4s
    orbitals[2] = dataclasses.replace(orbitals[2], occupation=-1.0)
    orbitals[5] = dataclasses.replace(orbitals[5], occupation=-1.0)
    flagged = dataclasses.replace(raw, orbitals=tuple(orbitals))
    stale = [o.occupation for o in orbitals[:4]]  # pw.x's oc(1:nwfc) after the merge
    averaged = average_pp(flagged)
    assert [o.l for o in averaged.orbitals] == [0, 1, 2, 0]
    assert [o.occupation >= 0.0 for o in averaged.orbitals] == [s >= 0.0 for s in stale]
    assert [o.occupation for o in averaged.orbitals] == [2.0, 0.0, -1.0, 0.0]


def test_the_projection_columns_are_the_ones_projwfc_x_builds():
    """``natomwfc`` of nickel: 10 collinear and 20 spinor columns, as ``projwfc.x``.

    ``reference.projwfc.ni-rel-lsda`` and ``reference.ni-rel-noncolin.projwfc_up``
    list 10 and 20 states, and that count is what the averaging decides: the
    file's six ``j`` orbitals would give 18 collinear columns, and both
    builders refuse them by name.
    """
    from defuqumat.projwfc.channels import projection_channels
    from defuqumat.system.structure import Species, Structure

    raw = read_upf(PSEUDO / "Ni.rel-pbe-nc-dojo.UPF")
    structure = Structure(
        positions=np.zeros((1, 3)), types=(0,),
        species=(Species(name="Ni", mass=58.69, pseudo_file="Ni.rel-pbe-nc-dojo.UPF"),),
    )
    averaged = average_pp(raw)
    qe = Path(__file__).resolve().parents[1] / "data" / "qe"
    collinear = (qe / "reference.projwfc.ni-rel-lsda").read_text()
    spinor = (qe / "reference.ni-rel-noncolin.projwfc_up").read_text()
    assert collinear.count("state #") == 10
    # filproj's "natomwfc nkstot nbnd" line
    natomwfc = next(int(line.split()[0]) for line in spinor.splitlines()
                    if len(line.split()) == 3 and all(p.isdigit() for p in line.split()))
    assert natomwfc == 20

    columns = projection_channels((averaged,), structure)
    assert len(columns) == 10
    assert [c.l for c in columns[::1]].count(2) == 5
    assert len(projection_channels((averaged,), structure, noncolin=True)) == 20
    # The file's six j orbitals would give 18 collinear columns; refused since
    # the verification of I123 (finding 5), as the spinor branch was.
    with pytest.raises(NotImplementedError, match="j-averaged dataset"):
        projection_channels((raw,), structure)
    with pytest.raises(NotImplementedError, match="j-averaged dataset"):
        projection_channels((raw,), structure, noncolin=True, lspinorb=False)


def test_one_averaged_object_per_file_and_the_file_back_with_lspinorb(tmp_path):
    """Memoised by identity, idempotent, and reversible through ``averaged_from``.

    A compiled path keys on the dataset's identity, so a fresh averaged object
    per ``Calculation`` would compile everything again; and a run with
    ``lspinorb`` handed the averaged dataset needs the file's ``j`` channels.
    """
    raw = read_upf(PSEUDO / "I.rel-pbe-nc-dojo.UPF")
    scalar = _system(tmp_path, "I.rel-pbe-nc-dojo.UPF")
    spinor = _system(tmp_path, "I.rel-pbe-nc-dojo.UPF", lspinorb=True)

    first, = datasets_for_run(scalar, (raw,))
    second, = datasets_for_run(scalar, (first,))
    assert first is second is average_pp(raw)
    assert first.averaged_from is raw
    back, = datasets_for_run(spinor, (first,))
    assert back is raw


def test_a_calculator_hands_the_averaged_dataset_on_and_the_file_to_a_spin_orbit_child(
        tmp_path):
    """``Calculator.pseudos`` is the run's; ``with_spin(lspinorb=True)`` gets the file's."""
    from defuqumat import Calculator

    raw = read_upf(PSEUDO / "I.rel-pbe-nc-dojo.UPF")
    calc = Calculator(_system(tmp_path, "I.rel-pbe-nc-dojo.UPF"), (raw,), announce=False)
    assert calc.pseudos[0] is average_pp(raw)
    child = calc.with_spin(4, lspinorb=True)
    assert child.pseudos[0] is raw


# --------------------------------------------------------------------------
# What is still refused
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", [
    "Pt.rel-pz-n-rrkjus.UPF",        # ultrasoft
    "Pt.rel-pbe-n-kjpaw_psl.0.1.UPF",  # PAW
])
def test_an_augmented_relativistic_dataset_is_refused_as_pw_x_refuses_it(tmp_path, name):
    """``average_pp.f90:33``: ``tvanp`` stops ``pw.x`` with the same pair."""
    from defuqumat.scf.driver import Calculation

    pseudo = read_upf(PSEUDO / name)
    assert pseudo.has_so and pseudo.is_ultrasoft
    system = _system(tmp_path, name)
    with pytest.raises(NotImplementedError, match="average_pp.f90:33"):
        Calculation(system, (pseudo,))
    with pytest.raises(NotImplementedError, match="fully-relativistic"):
        average_pp(pseudo)


@pytest.mark.parametrize("on_other_species", [False, True])
def test_dft_u_with_a_relativistic_dataset_is_refused(tmp_path, on_other_species):
    """``lda_plus_u`` is run-wide: a U on *another* species refuses as well."""
    from defuqumat.scf.driver import Calculation

    pseudo = read_upf(PSEUDO / "Ni.rel-pbe-nc-dojo.UPF")
    if on_other_species:
        other = read_upf(PSEUDO / "Se.pbe-nc-sg15.UPF")
        system = _system(tmp_path, "Ni.rel-pbe-nc-dojo.UPF", hubbard="U Se-4p 1.0",
                         extra_species=" Se 1.0 Se.pbe-nc-sg15.UPF\n")
        pseudos = (pseudo, other)
    else:
        system = _system(tmp_path, "Ni.rel-pbe-nc-dojo.UPF", hubbard="U Ni-3d 4.0")
        pseudos = (pseudo,)
    assert system.hubbard is not None
    with pytest.raises(NotImplementedError, match="DFT\\+U run without spin-orbit"):
        Calculation(system, pseudos)


def test_a_non_diagonal_d_is_refused():
    """``average_pp`` writes only the diagonal of ``dion`` and leaves the rest."""
    raw = read_upf(PSEUDO / "Se.rel-pbe-nc-sg15.UPF")
    dij = np.array(raw.dij)
    dij[2, 4] = dij[4, 2] = 0.1  # two l = 1, j = 1/2 projectors
    with pytest.raises(NotImplementedError, match="non-diagonal D"):
        average_pp(dataclasses.replace(raw, dij=dij))


def test_a_pair_of_opposite_sign_is_refused():
    """``sqrt(D+/D)`` is not real; ``pw.x`` would carry a NaN."""
    raw = read_upf(PSEUDO / "Se.rel-pbe-nc-sg15.UPF")
    dij = np.array(raw.dij)
    dij[3, 3] = -3.0 * dij[2, 2]
    with pytest.raises(NotImplementedError, match="not real"):
        average_pp(dataclasses.replace(raw, dij=dij))


def test_a_pair_that_is_not_adjacent_is_refused():
    """``wrong beta functions``: the partner of a ``j`` channel is the next entry."""
    raw = read_upf(PSEUDO / "Se.rel-pbe-nc-sg15.UPF")
    order = [0, 1, 2, 4, 3, 5, 6, 7, 8, 9]  # j = 1/2, 1/2, 3/2, 3/2 for l = 1
    projectors = tuple(raw.projectors[i] for i in order)
    dij = np.asarray(raw.dij)[np.ix_(order, order)]
    with pytest.raises(ValueError, match="wrong beta functions"):
        average_pp(dataclasses.replace(raw, projectors=projectors, dij=dij))


def test_the_old_guard_condition_now_averages_instead(tmp_path):
    """``nspin = 1``, no ``lspinorb``: the pair that used to raise now builds."""
    from defuqumat.scf.driver import Calculation

    raw = read_upf(PSEUDO / "Se.rel-pbe-nc-sg15.UPF")
    calculation = Calculation(_system(tmp_path, "Se.rel-pbe-nc-sg15.UPF"), (raw,))
    assert calculation.pseudos[0] is average_pp(raw)
    assert calculation.projectors.nkb == 18


# --------------------------------------------------------------------------
# The verification's findings (notes/incompat/I123-ver/)
# --------------------------------------------------------------------------


def test_a_file_average_pp_refuses_builds_a_calculator_and_refuses_at_the_run(tmp_path):
    """``refuse=False`` defers ``average_pp``'s own raises too (finding 1).

    A non-diagonal ``D`` is refused inside :func:`average_pp`, not by
    ``average_pp_refusal``; the facade still has to build, so that a derived
    calculator with ``lspinorb`` can be taken from it, and the run refuses.
    """
    from defuqumat.scf.driver import Calculation

    raw = read_upf(PSEUDO / "Se.rel-pbe-nc-sg15.UPF")
    dij = np.array(raw.dij)
    dij[2, 4] = dij[4, 2] = 0.1
    bent = dataclasses.replace(raw, dij=dij)
    system = _system(tmp_path, "Se.rel-pbe-nc-sg15.UPF")
    prepared, = datasets_for_run(system, (bent,), refuse=False)
    assert prepared is bent
    with pytest.raises(NotImplementedError, match="non-diagonal D"):
        datasets_for_run(system, (bent,))
    with pytest.raises(NotImplementedError, match="non-diagonal D"):
        Calculation(system, (bent,))


def test_a_changed_copy_of_an_averaged_dataset_keeps_its_change(tmp_path):
    """A ``dataclasses.replace`` copy is not swapped for the cached average (finding 2)."""
    raw = read_upf(PSEUDO / "I.rel-pbe-nc-dojo.UPF")
    scalar = _system(tmp_path, "I.rel-pbe-nc-dojo.UPF")
    averaged = average_pp(raw)
    changed = dataclasses.replace(averaged, vloc=np.asarray(averaged.vloc) * 1.01)
    kept, = datasets_for_run(scalar, (changed,))
    assert kept is changed


def test_the_collinear_labels_refuse_the_file_s_j_resolved_dataset(tmp_path):
    """Only the spinor branch had the guard (finding 5): 14 labels where projwfc.x has 8."""
    from defuqumat.projwfc.channels import projection_channels

    raw = read_upf(PSEUDO / "I.rel-pbe-nc-dojo.UPF")
    system = _system(tmp_path, "I.rel-pbe-nc-dojo.UPF")
    structure = system.structure
    with pytest.raises(NotImplementedError, match="j-averaged dataset"):
        projection_channels((raw,), structure, noncolin=False, lspinorb=False)
    averaged = average_pp(raw)
    labels = projection_channels((averaged,), structure, noncolin=False, lspinorb=False)
    assert len(labels) == sum(2 * o.l + 1 for o in averaged.orbitals if o.occupation >= 0.0)
