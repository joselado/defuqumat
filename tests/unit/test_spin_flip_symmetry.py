"""``use_spinflip``: a collinear group that keeps the operations swapping the spins.

QE's ``colin_mag = 2`` (``sgam_at_collin:765``, ``symme.f90:960-1030``,
``paw_symmetry.f90:130``, ``new_ns.f90:168``). An operation that sends every
moment to minus itself is kept, marked in ``Symmetries.spin_flipped``, used as
an ordinary operation for the k-set (``kpoint_grid.f90:104`` reverses ``k`` only
under ``colin_mag < 2``) and as a swap of the two channels wherever a channel is
symmetrised. The cell is a rutile toy altermagnet (``rutile-h-spinflip.in``),
where the flipped operations bring a rotation the sublattice-keeping group
lacks, so the k-set really shrinks; on a cell whose sublattices are related by a
translation every check here would pass for the wrong reason.

Each swap is tested two ways: it keeps the staggered moment it exists for, and
the same average without the swap destroys it, so a broken swap cannot pass.
The SCF against ``pw.x`` and against the run without the flip is the last group.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from defuqumat import Calculator
from defuqumat.io.qeref import read_qe_output
from defuqumat.pseudo.upf import read_upf
from defuqumat.scf.driver import Calculation, _symmetrize
from defuqumat.system.builder import system_from_file
from defuqumat.system.symmetry import collinear_symmetries, find_symmetries
from defuqumat.workflows.dos import DensityOfStates, _spin_flip_channels

QE = Path(__file__).resolve().parents[1] / "data" / "qe"
PSEUDO = Path(__file__).resolve().parents[1] / "data" / "pseudo"
FLIP = QE / "rutile-h-spinflip.in"
FLIP_U = QE / "rutile-hu-spinflip.in"


def _variant(tmp_path, source: Path, flip: bool, extra: str = "") -> Path:
    """The same input with ``use_spinflip`` set to ``flip``, and ``extra`` in ``&system``."""
    text = source.read_text().replace(
        "use_spinflip = .true.", f"use_spinflip = .{'true' if flip else 'false'}.")
    if extra:
        text = text.replace("  nspin = 2\n", f"  nspin = 2\n  {extra}\n")
    path = tmp_path / f"{source.stem}-{int(flip)}.in"
    path.write_text(text)
    return path


def _calculation(path: Path) -> Calculation:
    system = system_from_file(path)
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    return Calculation(system, pseudos)


# ---------------------------------------------------------------------------
# The group and the k-set
# ---------------------------------------------------------------------------


def test_the_flip_doubles_the_group_and_cuts_the_wedge(tmp_path):
    """16 operations with 8 flipped, against 8; 3 k-points per spin against 4.

    The counts are ``pw.x``'s on the labelled form of the same cell
    (``reference.out.rutile-h-spinflip-labels``: "16 Sym. Ops.", "number of k
    points= 6"; with ``use_spinflip = .false.`` it prints 8 and 8).
    """
    flip = system_from_file(FLIP)
    plain = system_from_file(_variant(tmp_path, FLIP, False))
    group, subgroup = flip.symmetry_group(), plain.symmetry_group()
    assert (group.nsym, int(group.spin_flip_array().sum())) == (16, 8)
    assert (subgroup.nsym, subgroup.spin_flip) == (8, False)
    assert len(flip.kpoints.weights) == 6 and len(plain.kpoints.weights) == 8
    reference = read_qe_output(QE / "reference.out.rutile-h-spinflip-labels")
    assert reference.nk == len(flip.kpoints.weights)
    # The flipped operations are the ones the subgroup does not have, and no
    # operation is both: k is not reversed, so t_rev stays empty.
    assert not group.magnetic


def test_the_switch_is_off_by_default_and_read_only_at_nspin_2(tmp_path):
    assert system_from_file(_variant(tmp_path, FLIP, False)).spin_flip is False
    assert system_from_file(FLIP).spin_flip is True
    unpolarized = tmp_path / "unpolarized.in"
    unpolarized.write_text(
        FLIP.read_text().replace("nspin = 2", "nspin = 1")
        .split("\nSTARTING_MOMENTS\n")[0] + "\n")
    assert system_from_file(unpolarized).spin_flip is False


def test_species_labels_are_not_merged_and_the_run_says_so():
    """``pw.x``'s labelled input runs on the subgroup here, with a warning."""
    with pytest.warns(UserWarning, match="symmetry_with_labels"):
        system = system_from_file(QE / "rutile-h-spinflip-labels.in")
    assert system.symmetry_group().nsym == 8


def test_a_ferromagnet_gains_no_flipped_operation():
    """``m_op = -m_org`` is never met by a pattern with one sign.

    The ferromagnet with the same magnitudes keeps the whole spatial group of
    16, every operation unflipped.
    """
    system = system_from_file(FLIP)
    full = find_symmetries(system.cell, system.structure)
    ferro = np.abs(np.asarray(system.local_moments))
    kept = collinear_symmetries(system.cell, system.structure, full, ferro,
                                spin_flip=True)
    assert not kept.spin_flip and kept.nsym == 16


def test_a_uniform_field_removes_every_flipped_operation():
    """A uniform ``B_field`` along z is odd under the flip and even under the rest."""
    system = system_from_file(FLIP)
    full = find_symmetries(system.cell, system.structure)
    moments = np.asarray(system.local_moments)
    with_field = collinear_symmetries(system.cell, system.structure, full, moments,
                                      spin_flip=True, uniform_field=1e-3)
    without = collinear_symmetries(system.cell, system.structure, full, moments,
                                   spin_flip=True)
    assert (with_field.nsym, with_field.spin_flip) == (8, False)
    assert (without.nsym, without.spin_flip) == (16, True)


# ---------------------------------------------------------------------------
# The three swaps: density, becsum, ns
# ---------------------------------------------------------------------------


def test_the_density_swap_keeps_the_staggered_moment_and_is_a_projector():
    calculation = _calculation(FLIP)
    rng = np.random.default_rng(0)
    rho = jnp.asarray(rng.random((2,) + tuple(calculation.basis.dense.grid)))
    once = calculation.symmetrize(rho)
    assert float(jnp.abs(calculation.symmetrize(once) - once).max()) < 1e-13
    # Invariance under every operation, written out per operation with the
    # channels swapped where the operation flips: sym_rho's own loop.
    gvectors = calculation.basis.dense
    permutations, phases = calculation._symmetry_maps
    flips = calculation.symmetries.spin_flip_array()
    from defuqumat.basis.fft import g_to_r, r_to_g
    rho_g = np.stack([np.asarray(r_to_g(c, gvectors.fft_index)) for c in once])
    for s in range(calculation.symmetries.nsym):
        moved = np.asarray(phases)[s] * rho_g[:, np.asarray(permutations)[s]]
        if flips[s]:
            moved = moved[::-1]
        assert np.abs(moved - rho_g).max() < 1e-12, s
    # The moment it exists for survives, and the same average without the swap
    # takes it to zero: a flipped operation carries m onto -m, so averaging m
    # over all 16 as ordinary operations cancels the two cosets exactly.
    plain = _symmetrize(once, gvectors.fft_index, gvectors.grid,
                        calculation._symmetry_maps)
    assert float(jnp.abs(once[0] - once[1]).max()) > 1e-2
    assert float(jnp.abs(plain[0] - plain[1]).max()) < 1e-13


def test_the_ns_swap_keeps_the_staggered_occupation_and_is_a_projector():
    calculation = _calculation(FLIP_U)
    symmetry = calculation.hubbard_symmetry
    assert symmetry.spin_flipped is not None
    assert int(np.asarray(symmetry.spin_flipped).sum()) == 8
    # Up on cation 0 and its ligands, down on cation 1 and its, as the seed is.
    shape = (2, len(calculation.hubbard.setup.atoms) if hasattr(calculation.hubbard, "setup")
             else symmetry.shape[0], symmetry.shape[1], symmetry.shape[1])
    ns = np.zeros(shape)
    pattern = np.array([1.0, -1.0, 1.0, 1.0, -1.0, -1.0])
    ns[0, :, 0, 0] = 0.5 + 0.4 * pattern
    ns[1, :, 0, 0] = 0.5 - 0.4 * pattern
    once = symmetry.apply(jnp.asarray(ns))
    assert float(jnp.abs(once - jnp.asarray(ns)).max()) < 1e-14, "already symmetric"
    assert float(jnp.abs(symmetry.apply(once) - once).max()) < 1e-14
    keep = symmetry.spin_flipped
    symmetry.spin_flipped = None
    try:
        plain = symmetry.apply(jnp.asarray(ns))
    finally:
        symmetry.spin_flipped = keep
    assert float(jnp.abs(plain[0] - plain[1]).max()) < 1e-14, "the alternative"


def test_the_becsum_swap_keeps_the_staggered_occupation_and_is_a_projector(tmp_path):
    text = FLIP.read_text().replace("ntyp = 1", "ntyp = 2").replace(
        "ecutwfc = 20.0", "ecutwfc = 25.0, ecutrho = 200.0").replace(
        "H 1.008 H.pz-vbc.UPF", "H 1.008 H.pz-vbc.UPF\nO 15.999 O.pz-rrkjus.UPF"
    ).replace("H 0.0 0.0 0.0", "O 0.0 0.0 0.0").replace("H 0.5 0.5 0.5", "O 0.5 0.5 0.5")
    path = tmp_path / "rutile-o-us.in"
    path.write_text(text)
    calculation = _calculation(path)
    symmetry = calculation._becsum_symmetry
    assert symmetry.spin_signs is not None
    o_species = [n for n, s in enumerate(calculation.system.structure.species)
                 if s.pseudo_file.startswith("O.")][0]
    nh = symmetry.operators[o_species].shape[-1]
    rng = np.random.default_rng(2)
    block = rng.random((nh, nh))
    block = block + block.T
    up = np.stack([block, 0.3 * block])
    becsum = [None] * len(symmetry.operators)
    becsum[o_species] = jnp.asarray(np.stack([up, up[::-1]]))
    once = symmetry.apply(tuple(becsum))[o_species]
    twice = symmetry.apply(tuple(becsum[:o_species] + [once] + becsum[o_species + 1:]))[o_species]
    assert float(jnp.abs(twice - once).max()) < 1e-13
    # The staggered part survives the swap and is averaged away without it,
    # the two cosets cancelling exactly as for the density.
    staggered = float(jnp.abs(once[0, 0] - once[1, 0]).max())
    signs = symmetry.spin_signs
    symmetry.spin_signs = None
    try:
        symmetric = becsum[:o_species] + [once] + becsum[o_species + 1:]
        plain = symmetry.apply(tuple(symmetric))[o_species]
    finally:
        symmetry.spin_signs = signs
    assert staggered > 1e-3
    assert float(jnp.abs(plain[0] - plain[1]).max()) < 1e-13
    with pytest.raises(NotImplementedError, match="swap the spins"):
        symmetry.apply_strain(tuple(becsum), np.zeros((16, 3, 3)))


# ---------------------------------------------------------------------------
# What is refused, and the spin-resolved DOS
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("extra, match", [
    ("tot_magnetization = 0.0", "tot_magnetization"),
    ("occupations = 'tetrahedra_opt'", "tetrahedra"),
])
def test_what_reads_one_channel_on_the_wedge_is_refused(tmp_path, extra, match):
    text = FLIP.read_text()
    if extra.startswith("occupations"):
        text = text.replace(
            "occupations = 'smearing', smearing = 'gaussian', degauss = 0.005", extra)
    else:
        text = text.replace("  nspin = 2\n", f"  nspin = 2\n  {extra}\n")
    path = tmp_path / "refused.in"
    path.write_text(text)
    with pytest.raises(NotImplementedError, match=match):
        _calculation(path)


def test_every_facade_method_outside_the_list_refuses():
    from defuqumat.calculator import SPIN_FLIP_AWARE

    calc = Calculator.from_file(FLIP, pseudo_dir=PSEUDO, announce=False)
    with pytest.raises(NotImplementedError, match="use_spinflip"):
        calc.get_pdos()
    with pytest.raises(NotImplementedError, match="use_spinflip"):
        calc.get_dielectric_tensor()
    refused = [name for name in dir(Calculator)
               if name.startswith(("get_", "write_")) and name not in SPIN_FLIP_AWARE]
    assert all(getattr(getattr(Calculator, name), "__wrapped__", None) is not None
               for name in refused)


def test_a_direct_projection_refuses_the_flipped_group_and_not_the_other(tmp_path):
    """Below the facade: ``run_pdos`` called directly gave a per-spin PDOS 11.1
    of 20.3 states/Ry away from the unflipped run, with no error, before this
    guard. The unflipped arm runs the same call, so the guard is what fires."""
    from defuqumat.projwfc.projections import atomic_projections

    for flip in (True, False):
        calculation = _calculation(_variant(tmp_path, FLIP, flip))
        nk = len(calculation.system.kpoints.weights)
        npwx = getattr(calculation, "npwx", None) or calculation.basis.npwx
        states = jnp.ones((2, nk, 4, npwx), dtype=complex)
        if flip:
            with pytest.raises(NotImplementedError, match="use_spinflip"):
                atomic_projections(calculation, states, symmetrize=False)
        else:
            assert np.shape(atomic_projections(calculation, states)) == (2, nk, 6, 4)


#: Helpers a refused facade method calls besides its entry point; they take no system.
_NOT_ENTRIES = {"refuse_regime", "require_a_piezoelectric_tensor",
                "resolve_degeneracy_tol", "refuse_a_spiral", "strain_route",
                "becsum_for_leg", "checked_leg_ns"}


def _entry_points_of_refused_methods():
    """``(module, function)`` for every ``defuqumat`` function that a refused
    facade method imports and calls, read from the source of the facade."""
    import ast
    import inspect

    from defuqumat import calculator
    from defuqumat.calculator import SPIN_FLIP_AWARE

    tree = ast.parse(inspect.getsource(calculator))
    facade = next(node for node in tree.body
                  if isinstance(node, ast.ClassDef) and node.name == "Calculator")
    found = set()
    for method in facade.body:
        if (not isinstance(method, ast.FunctionDef)
                or not method.name.startswith(("get_", "write_"))
                or method.name in SPIN_FLIP_AWARE):
            continue
        imported = {alias.asname or alias.name: (node.module, alias.name)
                    for node in ast.walk(method) if isinstance(node, ast.ImportFrom)
                    and (node.module or "").startswith("defuqumat")
                    for alias in node.names}
        found |= {imported[node.func.id] for node in ast.walk(method)
                  if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                  and node.func.id in imported}
    return sorted(entry for entry in found if entry[1] not in _NOT_ENTRIES)


def test_every_entry_point_behind_a_refused_method_refuses_a_direct_call(tmp_path):
    """Each function a refused ``get_*`` or ``write_*`` delegates to checks the
    group itself, first, so a direct call cannot skip the facade's refusal. The
    arguments are stand-ins: the guard runs before any of them is read."""
    import importlib
    import inspect
    from types import SimpleNamespace

    from defuqumat.system.symmetry import has_spin_flips, require_no_spin_flip

    system = system_from_file(FLIP)
    unflipped = system_from_file(_variant(tmp_path, FLIP, False))
    assert has_spin_flips(system) and not has_spin_flips(unflipped)
    require_no_spin_flip(unflipped, "the control arm")

    entries = _entry_points_of_refused_methods()
    assert len(entries) > 60
    stand_in = SimpleNamespace(system=system)
    for module, name in entries:
        function = getattr(importlib.import_module(module), name)
        args, kwargs = [], {}
        for parameter in inspect.signature(function).parameters.values():
            if parameter.default is not parameter.empty or parameter.kind in (
                    parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
                continue
            value = {"system": system, "calculation": stand_in}.get(parameter.name)
            if parameter.kind is parameter.KEYWORD_ONLY:
                kwargs[parameter.name] = value
            else:
                args.append(value)
        with pytest.raises(NotImplementedError, match="use_spinflip"):
            function(*args, **kwargs)


def test_the_two_channels_of_the_dos_are_each_half_the_total():
    dos = DensityOfStates(
        energies=np.linspace(0, 1, 5),
        dos=np.array([[1.0, 2.0, 3.0, 4.0, 5.0], [3.0, 2.0, 1.0, 0.0, 1.0]]),
        integrated=np.array([[0.0, 1.0, 2.0, 3.0, 4.0], [0.0, 3.0, 4.0, 5.0, 6.0]]),
        scheme="gaussian", nspin=2,
    )
    halves = _spin_flip_channels(dos)
    assert np.allclose(halves.dos_by_spin[0], halves.dos_by_spin[1])
    assert np.allclose(halves.total_dos, dos.total_dos)
    assert np.allclose(halves.total_integrated, dos.total_integrated)


# ---------------------------------------------------------------------------
# The SCF: against pw.x, and against the same run without the flip
# ---------------------------------------------------------------------------


def test_the_flipped_scf_is_pw_x_and_the_unflipped_run(tmp_path):
    """Energy, forces and stress, both ways.

    Against ``pw.x``'s labelled run of the same cell with ``use_spinflip``, to
    its printed digits; against this code with the flip off, which reduces the
    k-set with half the group and symmetrises without a swap, to round-off of
    the SCF. Measured 2026-11-25: 4e-15 Ry, 1e-9 Ry/bohr and 4e-12 against the
    unflipped run at ``conv_thr = 1e-14``; the site moments +-0.710 and
    +-0.749, so the check is not on a nonmagnetic state.
    """
    reference = read_qe_output(QE / "reference.out.rutile-h-spinflip-labels")
    results = {}
    for flip in (True, False):
        calc = Calculator.from_file(_variant(tmp_path, FLIP, flip),
                                    pseudo_dir=PSEUDO, announce=False)
        scf = calc.get_scf()
        results[flip] = (scf, np.asarray(calc.get_forces().forces),
                         np.asarray(calc.get_stress().tensor))
    scf, forces, stress = results[True]
    assert abs(float(scf.total_energy) - reference.total_energy) < 1e-8
    assert np.abs(forces - np.asarray(reference.forces)).max() < 2e-8
    assert np.abs(stress - np.asarray(reference.stress)).max() < 2e-8
    moments = np.asarray(scf.site_moments)[:, 0]
    assert np.allclose(moments[:2], [0.710, -0.710], atol=2e-3)
    other, other_forces, other_stress = results[False]
    assert abs(float(scf.total_energy - other.total_energy)) < 1e-10
    assert np.abs(forces - other_forces).max() < 1e-7
    assert np.abs(stress - other_stress).max() < 1e-9


@pytest.mark.slow
def test_the_flipped_dft_u_scf_is_pw_x_and_the_unflipped_run(tmp_path):
    """The same with U = 4 eV on H 1s, ``new_ns``'s ``is2 = 3 - is``.

    Against ``pw.x`` the energy is 1.3e-8 Ry off (``-5.6305250232`` against the
    printed ``-5.63052501``), and that offset is the same with the flip off on
    both sides, so it is the DFT+U comparison's own and not this branch's.
    """
    reference = read_qe_output(QE / "reference.out.rutile-hu-spinflip-labels")
    results = {}
    for flip in (True, False):
        calc = Calculator.from_file(_variant(tmp_path, FLIP_U, flip),
                                    pseudo_dir=PSEUDO, announce=False)
        scf = calc.get_scf()
        results[flip] = (scf, np.asarray(calc.get_forces().forces))
    scf, forces = results[True]
    assert abs(float(scf.total_energy) - reference.total_energy) < 3e-8
    assert np.abs(forces - np.asarray(reference.forces)).max() < 3e-8
    other, other_forces = results[False]
    assert abs(float(scf.total_energy - other.total_energy)) < 1e-10
    assert np.abs(forces - other_forces).max() < 1e-7
    assert np.abs(np.asarray(scf.ns) - np.asarray(other.ns)).max() < 1e-6


@pytest.mark.slow
def test_the_flipped_paw_scf_is_the_unflipped_run(tmp_path):
    """The ``becsum`` swap in an SCF: oxygen PAW on the cation sites.

    An isolated O atom keeps about 1.3 mu_B, so ``becsum`` carries the
    staggered moment. Measured 2026-11-25 at ``conv_thr = 1e-12``: 1.4e-12 Ry,
    4e-8 Ry/bohr and 2e-10 against the unflipped run, and with the swap taken
    out of ``becsum`` alone the moment falls to 0.37 mu_B and the energy rises
    by 0.018 Ry. ``nosym`` is no reference here: the open p shell breaks the
    point group without it and lands 0.058 Ry lower.
    """
    text = FLIP.read_text().replace("ntyp = 1", "ntyp = 2").replace(
        "ecutwfc = 20.0", "ecutwfc = 30.0, ecutrho = 240.0").replace(
        "H 1.008 H.pz-vbc.UPF", "H 1.008 H.pz-vbc.UPF\nO 15.999 O.pz-kjpaw.UPF"
    ).replace("H 0.0 0.0 0.0", "O 0.0 0.0 0.0").replace("H 0.5 0.5 0.5", "O 0.5 0.5 0.5")
    text = text.split("\nSTARTING_MOMENTS\n")[0] + (
        "\nSTARTING_MOMENTS\n 0 0 1.5\n 0 0 -1.5\n 0 0 0.4\n 0 0 0.4\n"
        " 0 0 -0.4\n 0 0 -0.4\n")
    source = tmp_path / "rutile-o-paw.in"
    source.write_text(text)
    results = {}
    for flip in (True, False):
        calc = Calculator.from_file(_variant(tmp_path, source, flip),
                                    pseudo_dir=PSEUDO, announce=False)
        scf = calc.get_scf()
        results[flip] = (scf, np.asarray(calc.get_forces().forces),
                         np.asarray(calc.get_stress().tensor))
    (scf, forces, stress), (other, other_forces, other_stress) = results[True], results[False]
    assert abs(float(np.asarray(scf.site_moments)[0, 0])) > 1.0
    assert abs(float(scf.total_energy - other.total_energy)) < 1e-10
    assert np.abs(forces - other_forces).max() < 1e-6
    assert np.abs(stress - other_stress).max() < 1e-8
