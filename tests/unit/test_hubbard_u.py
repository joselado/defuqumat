"""The linear-response U (``PLAN.md`` P219): the supercell inputs, the inversion, the card.

What is checked here without an SCF of an oxide:

* ``hubbard_matrix`` with the neutral background does not depend on the constant
  added before the inversion, and equals the difference of the pseudo-inverses
  of the two singular matrices, which is the paper's statement that the two
  singularities cancel; without the background it is the plain difference;
* the supercell plan of the FeO cell of the guide: the perturbed atom gets a
  species of its own, the k-mesh is divided by the supercell, and the input
  builds a system with the right atoms;
* the guard that a perturbed atom is alone in its orbit fires on silicon,
  whose two atoms inversion exchanges, and passes on the split cell;
* the matrices are filled by translation from one row per primitive atom;
* ``ALPHA`` with a finite ``U`` is refused at the card, and with the marker
  ``U`` it builds;
* the ``pw.x`` output reader takes the traces of the first iteration and of the
  end, on the benchmark of the test suite;
* one SCF test on AlAs (norm-conserving, 2x2x2): the energy is ``E_DFT + alpha
  Tr n``, so its slope in ``alpha`` is the occupation of the shell
  (Hellmann-Feynman, which shares nothing with the trace), the first
  iteration of a restart at ``alpha = 0`` gives back the ground state's traces,
  and a run with ``ALPHA`` from the atoms reaches the state of the restart;
* ``read_pw_outputs`` on the committed ``pw.x`` 7.5 runs of FeO gives their U.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from defuqumat.io.pwin import format_pw_input, parse_pw_input, read_pw_input
from defuqumat.system.builder import build_system
from defuqumat.workflows.hubbard_u import (
    HubbardResponse,
    ResponsePlan,
    _pw_blocks,
    hubbard_matrix,
    plan_response,
    require_alone_in_its_orbit,
)

ROOT = Path(__file__).resolve().parents[2]
FEO = ROOT / "docs" / "figures" / "dft-plus-u_feo" / "feo.in"
CASES = ROOT / "tests" / "data" / "qe"
PSEUDO = ROOT / "tests" / "data" / "pseudo"


def _singular_pair(size=4, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(size, size))
    chi0 = -(a @ a.T) - size * np.eye(size)
    chi = 0.2 * chi0 - 0.3 * np.eye(size)
    return chi0, chi


def _neutral(m):
    size = m.shape[0]
    out = np.zeros((size + 1, size + 1))
    out[:size, :size] = m
    out[:size, size] = -m.sum(axis=1)
    out[size, :size] = out[:size, size]
    out[size, size] = m.sum()
    return out


def _complement_inverse(m):
    """The inverse of ``m`` on the space orthogonal to the uniform vector."""
    size = m.shape[0]
    q, _ = np.linalg.qr(np.vstack([np.ones(size), np.eye(size)[:-1]]).T)
    basis = q[:, 1:]
    return basis @ np.linalg.inv(basis.T @ m @ basis) @ basis.T


def test_neutral_inversion_does_not_depend_on_the_shift():
    chi0, chi = _singular_pair()
    reference = hubbard_matrix(chi0, chi, "neutral", shift=0.01)
    for shift in (1e-3, 0.5, 7.0):
        assert np.max(np.abs(hubbard_matrix(chi0, chi, "neutral", shift=shift) - reference)) < 1e-9


def test_neutral_inversion_is_the_difference_of_the_two_complement_inverses():
    chi0, chi = _singular_pair(5, seed=3)
    expected = _complement_inverse(_neutral(chi0)) - _complement_inverse(_neutral(chi))
    assert np.max(np.abs(hubbard_matrix(chi0, chi, "neutral") - expected)) < 1e-9


def test_without_background_it_is_the_plain_difference():
    chi0, chi = _singular_pair()
    expected = np.linalg.inv(chi0) - np.linalg.inv(chi)
    assert np.max(np.abs(hubbard_matrix(chi0, chi, "no") - expected)) < 1e-12
    with pytest.raises(ValueError, match="neutral"):
        hubbard_matrix(chi0, chi, "uniform")


def test_format_reads_back_to_the_same_input():
    for name in ("alas-ldau.in", "feo-amf.in", "ni-ldau-j0.in"):
        pwin = read_pw_input(CASES / name)
        again = parse_pw_input(format_pw_input(pwin))
        assert again.namelists == pwin.namelists
        assert again.cards == pwin.cards


def test_the_feo_plan_splits_the_perturbed_atom():
    pwin = read_pw_input(FEO)
    one = plan_response(pwin, (1, 1, 1))
    # Fe1 and Fe2 are alone in the primitive cell: no split is needed
    assert one.perturbed_atoms == {2: (2, "Fe1", "3d"), 3: (3, "Fe2", "3d")}
    assert one.sites == (2, 3)
    two = plan_response(pwin, (2, 2, 2))
    assert two.perturbed_atoms == {2: (2, "Fe3", "3d"), 3: (3, "Fe4", "3d")}
    assert len(two.sites) == 16 and two.species_parent == (0, 1, 2, 1, 2)
    ground = parse_pw_input(two.ground)
    assert ground.card("K_POINTS").lines == ("1 1 1 0 0 0",)
    assert ground.get("system", "nbnd") == 160 and ground.get("system", "nat") == 32
    # the split species inherit the per-species variables of their parent
    assert ground.get("system", "starting_magnetization")[(4,)] == 0.5
    assert ground.get("system", "hubbard_occ")[(5, 1)] == 6.0
    text = two.perturbed(2, -0.05)
    card = parse_pw_input(text).card("HUBBARD")
    assert card.lines[-1] == "ALPHA Fe3-3d -0.05"
    assert all(line.startswith(("U ", "ALPHA ")) for line in card.lines)
    assert "U Fe1-3d 1e-08" in card.lines
    pw = parse_pw_input(two.perturbed(2, 0.1, pw=True, diago_thr_init=1e-9))
    assert pw.get("electrons", "startingpot") == "file"
    assert pw.get("electrons", "diago_thr_init") == 1e-9
    system = build_system(parse_pw_input(text))
    names = [system.structure.species[t].name for t in system.structure.types]
    assert names.count("Fe3") == 1 and names.count("Fe1") == 7 and names[2] == "Fe3"
    assert system.kpoints.nk == 1


def test_the_plan_refuses_what_it_cannot_repeat():
    pwin = read_pw_input(FEO)
    with pytest.raises(NotImplementedError, match="fold"):
        plan_response(pwin, (3, 1, 1))
    # at (1, 1, 1) nothing is folded, so a shifted mesh is the input's own
    shifted = parse_pw_input(format_pw_input(pwin).replace("2 2 2 0 0 0", "2 2 2 1 1 1"))
    assert parse_pw_input(plan_response(shifted, (1, 1, 1)).ground).card("K_POINTS").lines == (
        "2 2 2 1 1 1",)
    j0 = read_pw_input(CASES / "ni-ldau-j0.in")
    with pytest.raises(NotImplementedError, match="J0"):
        plan_response(j0, (1, 1, 1))


def _silicon(labels):
    text = f""" &control
    calculation = 'scf'
 /
 &system
    ibrav = 2, celldm(1) = 10.2, nat = 2, ntyp = {len(set(labels))}, ecutwfc = 8.0
 /
 &electrons
 /
ATOMIC_SPECIES
""" + "".join(f" {label} 28.086 Si.pz-vbc.UPF\n" for label in dict.fromkeys(labels)) + f"""ATOMIC_POSITIONS alat
 {labels[0]} 0.00 0.00 0.00
 {labels[1]} 0.25 0.25 0.25
K_POINTS automatic
 2 2 2 0 0 0
"""
    return build_system(parse_pw_input(text))


def test_the_orbit_guard_fires_and_passes():
    from defuqumat.pseudo.upf import read_upf
    from defuqumat.scf.driver import Calculation

    pseudo = read_upf(PSEUDO / "Si.pz-vbc.UPF")
    joined = Calculation(_silicon(("Si", "Si")), (pseudo,))
    with pytest.raises(ValueError, match="species of\n?\\s*its own|species of its own"):
        require_alone_in_its_orbit(joined, [0])
    split = Calculation(_silicon(("Si", "Si1")), (pseudo, pseudo))
    require_alone_in_its_orbit(split, [0, 1])


def test_the_matrices_are_filled_by_translation():
    # a chain of two cells with one site each: row (0, R=0) is measured, and
    # the site at R = 1 must get the same response with the roles exchanged
    plan = ResponsePlan(supercell=(2, 1, 1), ground="", species_parent=(0,),
                        sites=(0, 1), site_atom=(0, 0),
                        site_cell=((0, 0, 0), (1, 0, 0)),
                        perturbed_atoms={0: (0, "X", "3d")}, nspin=2)
    alphas = np.array([-0.1, 0.1])
    ground = np.array([7.0, 7.0])
    slope = np.array([-0.8, 0.3])
    bare = (ground + alphas[:, None] * slope)[None]
    screened = (ground + alphas[:, None] * 0.25 * slope)[None]
    response = HubbardResponse(plan=plan, alphas=alphas, perturbed=(0,), ground=ground,
                               bare=bare, screened=screened, background="no")
    assert np.allclose(response.chi0, [[-0.8, 0.3], [0.3, -0.8]])
    assert np.allclose(response.chi, 0.25 * response.chi0)
    assert max(response.residuals["bare"]) < 1e-12
    expected = np.linalg.inv(response.chi0) - np.linalg.inv(response.chi)
    assert response.u()[0] == pytest.approx(expected[0, 0])
    # the first iteration of a ground state converged to a finite threshold is
    # offset from it by its residual times chi0: the bare slope must not see it
    shifted = HubbardResponse(plan=plan, alphas=alphas, perturbed=(0,), ground=ground,
                              bare=bare + np.array([2e-4, -2e-4]), screened=screened)
    assert np.allclose(shifted.bare_slopes, response.bare_slopes, atol=1e-12)
    assert shifted.bare_offset == pytest.approx(2e-4)
    assert max(shifted.residuals["bare"]) < 1e-12


def test_alpha_with_a_finite_u_is_refused_at_the_card():
    text = read_pw_input(CASES / "alas-ldau.in")
    base = format_pw_input(text)
    with pytest.raises(NotImplementedError, match="hub_pot_fix"):
        build_system(parse_pw_input(base.replace("U As-4p 3.0", "U As-4p 3.0\n  ALPHA As-4p 0.1")))
    marked = base.replace("U As-4p 3.0", "U As-4p 1e-8\n  ALPHA As-4p 0.1")
    system = build_system(parse_pw_input(marked))
    assert system.hubbard is not None
    # J0 is refused with ALPHA; BETA is linear in ns, so hub_pot_fix changes nothing for it
    with pytest.raises(NotImplementedError, match="J0"):
        build_system(parse_pw_input(marked.replace("ALPHA As-4p 0.1", "ALPHA As-4p 0.1\n  J0 As-4p 0.5")))
    beta = build_system(parse_pw_input(marked.replace("ALPHA As-4p 0.1", "ALPHA As-4p 0.1\n  BETA As-4p 0.2")))
    assert beta.hubbard.parameters[0][6] == pytest.approx(0.2 / 13.605693122994, rel=1e-6)


def _qe_root():
    default = ROOT / "quantum_espresso" / "qe-7.5-ReleasePack" / "qe-7.5"
    return Path(os.environ.get("DEFUQUMAT_QE_ROOT", default))


def test_the_pw_reader_takes_the_first_iteration_and_the_end():
    path = _qe_root() / "test-suite" / "pw_lda+U" / "benchmark.out.git.inp=lda+U.in"
    if not path.exists():
        pytest.skip("the QE test suite is not here")
    first, last, energy = _pw_blocks(path.read_text())
    assert first == {2: 6.12367, 3: 6.12342}
    assert last == {2: 6.83603, 3: 6.83707}
    assert energy == pytest.approx(-174.47156021)


def _alas(alpha=None, mesh="2 2 2 0 0 0"):
    text = format_pw_input(read_pw_input(CASES / "alas-ldau.in"))
    card = "U As-4p 1e-8" + (f"\n  ALPHA As-4p {alpha!r}" if alpha else "")
    text = text.replace("U As-4p 3.0", card).replace("4 4 4 0 0 0", mesh)
    return build_system(parse_pw_input(text))


def test_alpha_on_alas_is_a_shift_whose_energy_slope_is_the_occupation():
    """``E(alpha) = E_DFT + alpha N``: the central difference of the energy in
    ``alpha`` is ``N`` of the ground state (Hellmann-Feynman, which shares no
    machinery with the trace), and a restart at ``alpha = 0`` gives back the
    ground state's traces at its first iteration (what the bare response reads)."""
    from defuqumat.pseudo.upf import read_upf
    from defuqumat.scf.driver import run_scf
    from defuqumat.units import RY_TO_EV

    pseudos = (read_upf(PSEUDO / "Al.pz-vbc.UPF"), read_upf(PSEUDO / "As.pz-bhs.UPF"))
    gs = run_scf(_alas(), pseudos, conv_thr=1e-12)
    n0 = 2.0 * float(np.real(np.einsum("snmm->", np.asarray(gs.ns))))
    again = run_scf(_alas(), pseudos, starting_from=gs, conv_thr=1e-12,
                    diago_thr_init=1e-11, max_iterations=1)
    first = 2.0 * float(np.sum(again.history[0]["hubbard_traces"]))
    print(f"N0 {n0:.10f}, first-iteration offset {first - n0:.2e}")
    assert abs(first - n0) < 1e-6   # measured -1.7e-7 at conv_thr = 1e-12
    energies = {a: run_scf(_alas(a), pseudos, starting_from=gs, conv_thr=1e-12,
                           diago_thr_init=1e-10).total_energy for a in (0.02, -0.02)}
    slope = (energies[0.02] - energies[-0.02]) / (0.04 / RY_TO_EV)
    print(f"dE/dalpha {slope:.10f}, minus N0 {slope - n0:.2e}")
    assert slope == pytest.approx(n0, abs=2e-5)   # measured -1.8e-6, the alpha^2 term
    # and the shift moves the occupation the right way: a higher potential empties
    shifted = run_scf(_alas(0.05), pseudos, starting_from=gs, conv_thr=1e-12,
                      diago_thr_init=1e-10)
    assert 2.0 * float(np.real(np.einsum("snmm->", np.asarray(shifted.ns)))) < n0
    # ALPHA from the atoms runs here (pw.x needs a restart): the same state
    cold = run_scf(_alas(0.05), pseudos, conv_thr=1e-12)
    print(f"cold minus restart: {cold.total_energy - shifted.total_energy:.2e} Ry")
    assert cold.total_energy == pytest.approx(shifted.total_energy, abs=1e-9)
    assert np.allclose(np.asarray(cold.ns), np.asarray(shifted.ns), atol=1e-6)


def test_the_pw_runs_of_feo_give_their_u():
    """``read_pw_outputs`` on the committed ``pw.x`` 7.5 runs of FeO (two irons): the
    format of 7.5, ``plan.json``, the fit and the inversion, end to end (D22, 2026-12-01)."""
    from defuqumat.workflows.hubbard_u import read_pw_outputs

    response = read_pw_outputs(ROOT / "tests" / "data" / "hubbard_u" / "feo-111")
    assert response.perturbed == (2, 3) and response.plan.sites == (2, 3)
    # the bare slope from the cubic: (4 D(0.05) - D(0.1)) / 3
    assert response.bare_fit == "cubic"
    assert response.bare_slopes[0, 0] == pytest.approx(-1.15265, abs=1e-5)
    assert response.screened_slopes[1, 1] == pytest.approx(-0.17006, abs=1e-5)
    assert response.u("neutral") == pytest.approx({2: 2.23611, 3: 2.23597}, abs=1e-5)
    assert response.u("no") == pytest.approx({2: 3.33851, 3: 3.33811}, abs=1e-5)
    assert response.bare_offset == pytest.approx(1.65e-4, abs=3e-5)


def test_a_moment_per_atom_is_repeated_with_its_atom():
    """``STARTING_MOMENTS`` (one row per atom) goes to every image in the order of the atoms."""
    from defuqumat.io.keywords import pw_input_text

    text = pw_input_text(
        lattice="sc", a=4.0, atoms=[("Fe", (0, 0, 0), 2.0), ("O", (0.5, 0.5, 0.5))],
        pseudos={"Fe": "Fe.pz-nd-rrkjus.UPF", "O": "O.pz-rrkjus.UPF"}, ecut=300.0,
        kmesh=(2, 2, 2), smearing=0.1, spin="collinear", hubbard={"U": {"Fe-3d": 4.0}})
    plan = plan_response(parse_pw_input(text), (2, 1, 1))
    ground = parse_pw_input(plan.ground)
    rows = [tuple(float(x) for x in line.split()) for line in ground.card("STARTING_MOMENTS").lines]
    assert rows == [(0.0, 0.0, 2.0), (0.0, 0.0, 0.0)] * 2
    labels = [line.split()[0] for line in ground.card("ATOMIC_POSITIONS").lines]
    assert labels == ["Fe1", "O", "Fe", "O"]
    assert ground.card("K_POINTS").lines == ("1 2 2 0 0 0",)


# ---------------------------------------------------------------------------
# The workflow itself, end to end on AlAs (nspin = 1, fixed occupations, the As
# 4p shell, one Hubbard site), and the two options that would take the first
# iteration away (the second read of P219, findings 1, 2 and 5).
# ---------------------------------------------------------------------------

def _alas_text(electrons=""):
    text = format_pw_input(read_pw_input(CASES / "alas-ldau.in"))
    text = text.replace("4 4 4 0 0 0", "2 2 2 0 0 0")
    return text.replace("    mixing_beta = 0.7\n", "    mixing_beta = 0.7\n" + electrons)


def _alas_u(electrons="", **options):
    import warnings

    from defuqumat import Calculator

    calc = Calculator.from_text(_alas_text(electrons), pseudo_dir=PSEUDO)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        response = calc.get_hubbard_u(supercell=(1, 1, 1), conv_thr=1e-12, **options)
    return response, [str(w.message) for w in caught]


@pytest.fixture(scope="module")
def alas_default():
    return _alas_u()[0]


def test_alas_end_to_end(alas_default):
    """The record's numbers here and in pw.x: chi0 -0.10020 (line; the cubic gives
    -0.10012), chi -0.07346, U without the background 3.6335 (pw.x 3.6285)."""
    r = alas_default
    assert r.bare_slopes[0, 0] == pytest.approx(-0.10016, abs=2e-4)
    assert r.screened_slopes[0, 0] == pytest.approx(-0.07345, abs=1e-4)
    assert r.u("no")[1] == pytest.approx(3.631, abs=2e-2)
    assert r.background == "neutral"
    # the bare line is the first iteration: far from the screened one
    assert r.bare_slopes[0, 0] < 1.2 * r.screened_slopes[0, 0]
    # one Hubbard site under the neutral background: a quarter of U, said by name
    with pytest.warns(RuntimeWarning, match="one Hubbard site"):
        quarter = r.u("neutral")[1]
    assert quarter == pytest.approx(r.u("no")[1] / 4, rel=1e-6)


def test_mixing_fixed_ns_in_the_input_does_not_reach_the_perturbed_runs(alas_default):
    """``mixing_fixed_ns`` resets the measured ns at the first iteration, which made
    every bare point the ground state and U 1e16 eV; the perturbed runs now ignore it."""
    r, said = _alas_u("    mixing_fixed_ns = 2\n")
    assert r.bare_slopes[0, 0] == pytest.approx(alas_default.bare_slopes[0, 0], abs=1e-6)
    assert r.u("no")[1] == pytest.approx(alas_default.u("no")[1], abs=1e-4)
    assert any("mixing_fixed_ns" in text for text in said)


def test_newton_krylov_does_not_reach_the_perturbed_runs(alas_default):
    """The Newton-Krylov solver converges before its first recorded iteration, which
    made bare equal to screened and U zero; the perturbed runs now mix."""
    r, said = _alas_u(scf_solver="newton-krylov")
    assert r.bare_slopes[0, 0] == pytest.approx(alas_default.bare_slopes[0, 0], abs=1e-5)
    assert r.u("no")[1] == pytest.approx(alas_default.u("no")[1], abs=1e-3)
    assert any("scf_solver" in text for text in said)


def test_the_first_iteration_guard_fires():
    from defuqumat.workflows.hubbard_u import require_a_first_iteration

    ground = np.array([5.53, 7.0])
    screened = ground - 0.05 * np.array([0.0735, 0.01])
    bare = ground - 0.05 * np.array([0.1, 0.02])
    require_a_first_iteration(bare, ground, screened, 0.05, 1)
    with pytest.raises(RuntimeError, match="ground state's"):
        require_a_first_iteration(ground + 1e-12, ground, screened, 0.05, 1)
    with pytest.raises(RuntimeError, match="converged run's"):
        require_a_first_iteration(screened, ground, screened, 0.05, 1)


def _chain_plan():
    n = 3
    cells = [(c, 0, 0) for c in range(n)]
    sites, site_atom, site_cell = [], [], []
    for ci, c in enumerate(cells):
        for a in (0, 1):
            sites.append(ci * 2 + a)
            site_atom.append(a)
            site_cell.append(c)
    return ResponsePlan(supercell=(n, 1, 1), ground="", species_parent=(0, 1),
                        sites=tuple(sites), site_atom=tuple(site_atom),
                        site_cell=tuple(site_cell),
                        perturbed_atoms={0: (0, "X1", "3d"), 1: (1, "X2", "3d")}, nspin=2)


def test_translation_fill_with_two_sublattices_and_three_cells():
    """With one site and n = 2, R and -R are the same image; here the response from
    one sublattice to the other is not even in R, so R' - R written R - R' fails."""
    plan = _chain_plan()
    n = 3
    f00 = {0: -1.0, 1: 0.2, 2: 0.2}
    f11 = {0: -0.9, 1: 0.15, 2: 0.15}
    f01 = {0: 0.5, 1: 0.3, 2: 0.07}
    f10 = {r: f01[(-r) % n] for r in range(n)}
    f = {(0, 0): f00, (1, 1): f11, (0, 1): f01, (1, 0): f10}
    size = len(plan.sites)
    full = np.zeros((size, size))
    for i, (a, c) in enumerate(zip(plan.site_atom, plan.site_cell)):
        for j, (b, d) in enumerate(zip(plan.site_atom, plan.site_cell)):
            full[i, j] = f[(a, b)][(d[0] - c[0]) % n]
    assert np.allclose(full, full.T)
    rows = np.array([full[plan.sites.index(0)], full[plan.sites.index(1)]])
    alphas = np.array([-0.1, 0.1])
    ground = np.full(size, 7.0)
    bare = ground[None, None, :] + alphas[None, :, None] * rows[:, None, :]
    response = HubbardResponse(plan=plan, alphas=alphas, perturbed=(0, 1), ground=ground,
                               bare=bare, screened=0.2 * bare + 0.8 * ground, background="no")
    assert response.asymmetry["bare"] < 1e-12
    assert np.allclose(response.chi0, full)


def test_the_cubic_bare_fit_is_the_odd_extrapolation():
    """With +-a and +-2a the bare slope is (4 D(a) - D(2a)) / 3, whatever the even part."""
    plan = ResponsePlan(supercell=(1, 1, 1), ground="", species_parent=(0,), sites=(0,),
                        site_atom=(0,), site_cell=((0, 0, 0),),
                        perturbed_atoms={0: (0, "X", "3d")}, nspin=2)
    alphas = np.array([-0.1, -0.05, 0.05, 0.1])
    n = 7.0 - 1.15 * alphas + 0.05 * alphas ** 2 + 2.6 * alphas ** 3 + 3e-4
    r = HubbardResponse(plan=plan, alphas=alphas, perturbed=(0,), ground=np.array([7.0]),
                        bare=n[None, :, None], screened=(7.0 - 0.17 * alphas)[None, :, None])
    d = r.bare_secants
    assert r.bare_fit == "cubic"
    assert r.bare_slopes[0, 0] == pytest.approx((4 * d[0.05][0, 0] - d[0.1][0, 0]) / 3, abs=1e-12)
    assert r.bare_slopes[0, 0] == pytest.approx(-1.15, abs=1e-12)
    assert r.bare_offset == pytest.approx(3e-4, abs=1e-12)
