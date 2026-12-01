"""Phonons at ``Gamma`` by finite displacements of the atoms.

The force constants are the derivatives of the forces,

    Phi_(a i)(b j) = d^2 E / du_(a i) du_(b j) = -dF_(b j) / du_(a i),

and this module takes them by central differences of the forces of displaced
ground states, ``-(F(+h) - F(-h)) / 2h``, one SCF per displacement. The forces
are the code's own (:func:`~defuqumat.forces.compute_forces`, ``jax.grad`` of
the energy by default), so the route runs in every regime where forces run,
DFT+U above all, where the linear response is refused (``I5``). It is the
supercell route of phonopy and of Elk's ``task = 200``, at one cell and
``q = 0``; ``PHonon/FD/`` in QE 7.5 is the same idea driven from outside
``pw.x``.

**One k-set for every displaced run, and it is the reference's.** A displaced
crystal has a smaller group than the one a k-set was reduced with, so the
displaced runs are made under ``nosym``, every one through
:meth:`~defuqumat.scf.driver.Calculation.at_positions` of one ``Calculation``.
They share the k-points, the plane-wave sphere and the FFT grid, so a
difference of two forces holds no change of the discretisation. The k-points
are the **star** of the reference run's own under the reference's group
(:meth:`~defuqumat.system.builder.System.without_symmetry`), since a run with
symmetry sums its wedge and averages over the group, which is the sum over
that star. For a grid the group maps onto itself the star is the grid; for a
shifted grid or a list of special points it is not, and the raw grid, which
this module took until ``REVIEW.md`` finding 1, sampled another crystal
(silicon, shifted 2x2x2: 527.55 against 525.76 cm^-1 from the linear
response, and a force of 2.0e-3 Ry/bohr at the symmetric positions). The
other choice, each run reduced with its own displaced group, was not taken
because the FFT grid follows the group (``fft_fact``) and would change between
runs. When the reference run itself uses no symmetry its ``Calculation`` is
the one used, and its ground state is the centre. Otherwise one more SCF, the
undisplaced crystal on the star, is the centre: the displaced runs start from
it, its forces are on the result (:attr:`FinitePhonons.centre_forces`), and
it is compared with the reference, in ``ns`` and in the forces, before any
displaced run is made.

**Each displaced run starts from the centre's state**: the density moved with
the atoms as a relaxation moves it (``'atomic'``,
:func:`~defuqumat.workflows.relax._extrapolate`), ``becsum``, the occupation
matrix ``ns`` and the states with ``pw.x``'s ``atomic+random`` factor. A
displaced run that leaves the centre's solution of a DFT+U functional gives
the force of another state, and the difference is then not a derivative. Its
``ns_distance_from_start`` is read, and a run that moved ``ns`` by more than
``max_ns_distance`` on any atom is refused by name.

**Symmetry reduces the displacements.** Only one atom of each orbit of the
group in force on the undisplaced run is displaced (its three directions, two
signs). Its rows, times the size of its orbit, are averaged over the group
(``symdynph_gq``, :func:`~defuqumat.system.symmetry.symmetrize_atom_pair_tensor`),
which fills the rows of the other atoms of the orbit and symmetrises the site
group of each. The group is the one the reference run applied, so a seeded
DFT+U state under :meth:`~defuqumat.calculator.Calculator.with_seed_group`
is symmetrised with the operations that keep its order, never with the
crystal's, which would average the order away. Under ``nosym`` every atom is
displaced and nothing is averaged.

**What is not done.** The force constants are the analytic part only. On a
polar insulator the long-range field of a ``Gamma`` displacement is periodic
in the cell, so this gives the transverse modes and the dynamical matrix that
``ph.x`` prints before its non-analytic term; the LO-TO splitting needs the
Born charges and ``epsilon_inf`` (:func:`~defuqumat.response.spectra.nonanal`,
``Calculator.get_vibrational_spectrum``). The acoustic sum
rule is not imposed unless asked for (``acoustic_sum_rule=True``, QE's
``asr = 'simple'``); the residue is reported, as the linear response reports
it. **For that the differences are taken of the forces before ``sumfor``**,
the net force added back (:attr:`~defuqumat.forces.Forces.
total_before_correction`): the forces ``pw.x`` prints sum to zero by
construction, and force constants built from them obey the sum rule over the
force index whatever the basis did, which is the rule applied silently. On
silicon at 2x2x2 the corrected forces gave acoustic modes of 0.003 cm^-1 where
the linear response reads 3.6 (``PLAN.md`` P214).

Cost: ``6 n_orbit`` SCFs on the ``nosym`` k-set, plus one, each holding the
centre's state (density, ``becsum``, ``ns``, one wavefunction store) beside its
own. The peak is one SCF's on the ``nosym`` set plus one store.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import jax.numpy as jnp
import numpy as np

from defuqumat.forces import compute_forces
from defuqumat.response.phonon import (Phonons, _diagonalize,
                                       _impose_acoustic_sum_rule)
from defuqumat.scf.driver import Calculation, run_scf
from defuqumat.workflows.relax import (_carries_states, _extrapolate,
                                       _next_step_options, _randomized)

__all__ = ["FinitePhonons", "DisplacedRun", "DISPLACEMENT", "MAX_NS_DISTANCE",
           "MAX_CENTRE_FORCE_CHANGE", "NAMED_STARTS",
           "CONV_THR", "run_finite_phonons", "representatives",
           "assemble_force_constants"]

#: The displacement, in bohr. A central difference errs by the next odd term
#: of the force times ``h^2``, and its noise is the force error over ``2h``: on
#: silicon (``PLAN.md`` P214) the optical mode is 0.03 cm^-1 below the linear
#: response at 0.02 bohr and 0.015 above at 0.01, with the asymmetry of the
#: matrix 3e-6 and 2.8e-5 Ry/bohr^2, so a smaller step is not better.
DISPLACEMENT = 0.02

#: The SCF threshold of each displaced run, in Ry. A force constant is a force
#: divided by ``2h``, so a force converged to ``dF`` gives ``dF / 2h``; at
#: 1e-11 the force of an insulator is good to about 1e-7 Ry/bohr.
CONV_THR = 1.0e-11

#: The largest ``||ns - ns_centre||_F`` per atom a displaced run may have, in
#: electrons. A state that stays in its solution moves ``ns`` linearly in the
#: displacement: on the ordered FeO state of ``PLAN.md`` P214, two O atoms moved
#: by 0.01 and 0.02 bohr moved it by 0.018 and 0.038 per iron. Two solutions of
#: that cell are 0.75 to 1.12 apart (Stage 1.0, ``notes/spin-orbital/stage1/
#: FEO-MEASUREMENT.md``). The bound sits between the two.
MAX_NS_DISTANCE = 0.2

#: The largest change of a force between the reference run and the centre on
#: the ``nosym`` k-set, in Ry/bohr. Both are the same crystal on the same
#: k-points, so they differ by the SCF thresholds: 2.2e-8 on silicon at 1e-12,
#: against 2.0e-3 for the raw shifted grid that sampled another set. 1e-4
#: leaves room for a reference converged at the default ``conv_thr``.
MAX_CENTRE_FORCE_CHANGE = 1.0e-4

#: The starts a caller cannot name: the displaced runs start from the reference
#: state (the centre), and a start named here would go to every one of them.
NAMED_STARTS = ("starting_ns", "starting_density", "starting_becsum",
                "starting_wavefunctions", "starting_from")


@dataclass
class DisplacedRun:
    """One displaced ground state: which atom moved where, and what it gave."""

    atom: int
    direction: int
    sign: int
    total_energy: float
    iterations: int
    #: ``max_a ||ns - ns_centre||_F``, or ``None`` without a U.
    ns_distance: float | None = None


@dataclass
class FinitePhonons(Phonons):
    """:class:`~defuqumat.response.phonon.Phonons` from displaced ground states.

    :attr:`matrix` holds the analytic force constants, symmetrised over the
    group of the reference run and hermitised. :attr:`asymmetry` is
    ``max|Phi - Phi^T|`` after the group average and before the
    hermitisation, which measures the finite difference (the quartic term and
    the SCF threshold), since the exact matrix is symmetric.
    """

    #: The displacement used, in bohr.
    displacement: float = DISPLACEMENT
    #: The atoms that were displaced, one per orbit of the group.
    displaced_atoms: tuple = ()
    runs: list = field(default_factory=list)
    #: ``(nat, 3)`` forces of the undisplaced crystal on the displaced runs'
    #: k-set, Ry/bohr: zero at an equilibrium, and cancelled by the central
    #: difference either way.
    centre_forces: np.ndarray | None = None
    #: The total energy there, in Ry.
    centre_energy: float | None = None
    #: The number of k-points of the displaced runs.
    nks: int = 0


def representatives(calculation) -> tuple[tuple[int, ...], np.ndarray]:
    """One atom per orbit of the group in force, and the size of each atom's orbit.

    The group is the one :meth:`~defuqumat.scf.driver.Calculation.
    symmetrize_atom_pair_tensor` averages with: ``calculation.symmetries``
    when the run uses symmetry, none under ``nosym``.
    """
    nat = calculation.system.structure.nat
    if not calculation.use_symmetry:
        return tuple(range(nat)), np.ones(nat, dtype=int)
    from defuqumat.system.symmetry import atom_mapping

    mapping = np.asarray(atom_mapping(calculation.system.cell,
                                      calculation.system.structure,
                                      calculation.symmetries))
    orbit_of = {}
    for atom in range(nat):
        orbit_of[atom] = tuple(sorted(set(int(b) for b in mapping[:, atom])))
    chosen = tuple(sorted({orbit[0] for orbit in orbit_of.values()}))
    sizes = np.array([len(orbit_of[atom]) for atom in range(nat)], dtype=int)
    return chosen, sizes


def assemble_force_constants(rows: dict, nat: int, sizes, symmetrize):
    """The ``(nat, 3, nat, 3)`` force constants from the displaced atoms' rows.

    ``rows[a]`` is ``(3, nat, 3)``, ``-dF_(b j)/du_(a i)`` for a displaced atom
    ``a``. The rows of an orbit's representative, times the size of the
    orbit, averaged over the group (``symmetrize``), are the rows of every
    atom of the orbit: the average of entry ``(a', b)`` collects
    ``R Phi(r, S^-1 b) R^T`` from the ``|G| / |orbit|`` operations that carry
    the representative ``r`` to ``a'``, and nothing else. Under ``nosym``
    every atom is its own orbit and ``symmetrize`` is the identity.
    """
    matrix = np.zeros((nat, 3, nat, 3))
    for atom, row in rows.items():
        matrix[atom] = np.asarray(row) * sizes[atom]
    return np.asarray(symmetrize(matrix))


def _require_a_finite_regime(calculation, reference) -> None:
    from defuqumat.system.symmetry import require_no_spin_flip

    # The group average of the rows under an operation that swaps the spin
    # channels is not measured; the displaced runs themselves would run.
    require_no_spin_flip(calculation.system, "run_finite_phonons")
    if reference is None or not getattr(reference, "converged", True):
        raise ValueError(
            "finite-displacement phonons need a converged ground state at the "
            "undisplaced geometry: the displaced runs start from it")
    if getattr(calculation.system, "nosource", False):
        raise NotImplementedError(
            "finite-displacement phonons with nosource: the forces of a "
            "source-free potential have no energy behind them")


def run_finite_phonons(
    system,
    pseudos: tuple,
    reference,
    *,
    calculation: Calculation,
    displaced_calculation: Calculation | None = None,
    displacement: float = DISPLACEMENT,
    conv_thr: float = CONV_THR,
    acoustic_sum_rule: bool = False,
    force_method: str | None = None,
    max_ns_distance: float = MAX_NS_DISTANCE,
    nbnd: int | None = None,
    mixing_mode: str = "anderson",
    mixing_beta: float | None = None,
    diagonalization: str | None = None,
    k_batch: int | None | str = "default",
    verbose: bool = False,
    forces_at=None,
    **scf_options,
) -> FinitePhonons:
    """The ``Gamma`` force constants from central differences of the forces.

    Args:
        reference: the converged :class:`~defuqumat.scf.driver.SCFResult` of
            ``calculation`` at the undisplaced geometry.
        calculation: its ``Calculation``. Its group, the one the reference
            run applied, chooses the displaced atoms and symmetrises the
            result.
        displaced_calculation: the ``Calculation`` the displaced runs move,
            on the ``nosym`` k-set. ``None`` builds it from
            ``system.without_symmetry()`` (or takes ``calculation`` when that
            uses no symmetry already). :meth:`~defuqumat.calculator.
            Calculator.get_phonons` passes one built with the calculator's
            setup options.
        displacement: ``h``, in bohr (:data:`DISPLACEMENT`).
        conv_thr: each displaced SCF's threshold (:data:`CONV_THR`).
        acoustic_sum_rule: impose ``sum_b Phi_(a i)(b j) = 0`` before
            diagonalising, QE's ``asr = 'simple'``. Off by default.
        max_ns_distance: the refusal of a displaced run that left the
            centre's DFT+U solution (:data:`MAX_NS_DISTANCE`).
        forces_at: a function ``positions -> (forces, record)`` used instead
            of the SCF, ``record`` a dict with ``"energy"``, ``"iterations"``
            and ``"ns_distance"``. For tests: the assembly, the symmetrisation
            and the guard are then checked in seconds on a model.
        scf_options: the displaced SCFs' other options.
    """
    _require_a_finite_regime(calculation, reference)
    named = [name for name in NAMED_STARTS if name in scf_options]
    if named:
        raise ValueError(
            f"get_phonons(method='finite') does not take {', '.join(named)}: every "
            f"displaced run starts from the reference state. Seed the reference "
            f"instead, get_scf(starting_ns=...), and then ask for the phonons")
    structure = calculation.system.structure
    nat = structure.nat
    chosen, sizes = representatives(calculation)
    positions0 = np.asarray(structure.positions, dtype=float)

    centre_forces = centre_energy = None
    nks = 0
    if forces_at is None:
        twin, centre, centre_forces, centre_energy, nks = _centre(
            system, pseudos, reference, calculation, displaced_calculation,
            conv_thr=conv_thr, force_method=force_method, nbnd=nbnd,
            mixing_mode=mixing_mode, mixing_beta=mixing_beta,
            diagonalization=diagonalization, k_batch=k_batch, verbose=verbose,
            scf_options=scf_options, max_ns_distance=max_ns_distance)
        forces_at = _displaced_forces(
            pseudos, twin, centre, conv_thr=conv_thr, force_method=force_method,
            nbnd=nbnd, mixing_mode=mixing_mode, mixing_beta=mixing_beta,
            verbose=verbose, scf_options=scf_options)

    rows, runs = {}, []
    for atom in chosen:
        row = np.zeros((3, nat, 3))
        for direction in range(3):
            pair = []
            for sign in (+1, -1):
                moved = positions0.copy()
                moved[atom, direction] += sign * displacement
                forces, record = forces_at(moved)
                run = DisplacedRun(atom=atom, direction=direction, sign=sign,
                                   total_energy=float(record.get("energy", np.nan)),
                                   iterations=int(record.get("iterations", 0)),
                                   ns_distance=record.get("ns_distance"))
                runs.append(run)
                if run.ns_distance is not None and run.ns_distance > max_ns_distance:
                    raise RuntimeError(
                        f"the displaced run of atom {atom} along {'xyz'[direction]} "
                        f"({'+' if sign > 0 else '-'}{displacement} bohr) moved the "
                        f"occupation matrix by {run.ns_distance:.3g} from the "
                        f"undisplaced state's, above max_ns_distance = "
                        f"{max_ns_distance:g}: it converged to another solution of "
                        f"the DFT+U functional, so the difference of its forces is "
                        f"not a derivative. Take a smaller displacement, or raise "
                        f"max_ns_distance if the two states are known to be one")
                if verbose:
                    print(f"displaced atom {atom} {'xyz'[direction]}{'+' if sign > 0 else '-'}"
                          f"   E = {run.total_energy:16.8f} Ry   {run.iterations} it"
                          + ("" if run.ns_distance is None
                             else f"   |dns| = {run.ns_distance:.1e}"))
                pair.append(np.asarray(forces, dtype=float))
            row[direction] = -(pair[0] - pair[1]) / (2.0 * displacement)
        rows[atom] = row

    matrix = assemble_force_constants(
        rows, nat, sizes, calculation.symmetrize_atom_pair_tensor)
    asymmetry = float(np.abs(matrix - matrix.transpose(2, 3, 0, 1)).max())
    matrix = 0.5 * (matrix + matrix.transpose(2, 3, 0, 1))
    if acoustic_sum_rule:
        matrix = _impose_acoustic_sum_rule(matrix)
    frequencies, vectors = _diagonalize(matrix, np.asarray(structure.masses))
    return FinitePhonons(
        matrix=matrix, frequencies=frequencies, eigenvectors=vectors,
        induced_density=None, asymmetry=asymmetry, converged=True,
        displacement=float(displacement), displaced_atoms=tuple(chosen),
        runs=runs, centre_forces=centre_forces, centre_energy=centre_energy,
        nks=nks)


def _twin_calculation(system, pseudos, calculation, displaced_calculation,
                      diagonalization, k_batch):
    if displaced_calculation is not None:
        if displaced_calculation.use_symmetry:
            raise ValueError(
                "displaced_calculation uses symmetry: a displaced crystal has a "
                "smaller group than its k-set was reduced with. Build it on "
                "system.without_symmetry()")
        return displaced_calculation
    if not calculation.use_symmetry:
        return calculation
    return Calculation(system.without_symmetry(), pseudos,
                       diagonalization=diagonalization, k_batch=k_batch)


def _centre(system, pseudos, reference, calculation, displaced_calculation, *,
            conv_thr, force_method, nbnd, mixing_mode, mixing_beta,
            diagonalization, k_batch, verbose, scf_options, max_ns_distance):
    """The undisplaced state on the displaced runs' k-set, and its forces."""
    twin = _twin_calculation(system, pseudos, calculation, displaced_calculation,
                             diagonalization, k_batch)
    if twin is calculation:
        centre = reference
    else:
        # Another k-set, and possibly another FFT grid: the density crosses
        # when the grids agree, ``becsum`` and ``ns`` always (neither lives on
        # the grid), the states never.
        density = reference.density
        if tuple(np.shape(density)) != tuple(np.shape(twin.starting_density())):
            density = None
        becsum = reference.becsum if reference.becsum else None
        centre = run_scf(twin.system, pseudos, nbnd=nbnd, conv_thr=conv_thr,
                         calculation=twin, mixing_mode=mixing_mode,
                         mixing_beta=mixing_beta, starting_density=density,
                         starting_becsum=becsum if density is not None else None,
                         starting_ns=reference.ns, verbose=verbose,
                         # No automatic checkpoint folder inside one workflow
                         # call (memory plan, step 3c).
                         **{**scf_options, "auto_checkpoint": False})
        centre.require_converged("the centre of the finite displacements")
    forces = np.asarray(compute_forces(twin, centre, method=force_method).forces)
    if twin is not calculation:
        _require_the_reference_state(calculation, reference, centre, forces,
                                     force_method, max_ns_distance)
    nks = int(np.asarray(twin.system.kpoints.weights).shape[0])
    return twin, centre, forces, float(centre.total_energy), nks


def _require_the_reference_state(calculation, reference, centre, forces,
                                 force_method, max_ns_distance):
    """The centre on the twin is the reference state, or the route stops.

    Two readings, both cheap beside the displaced runs. With a U, the centre's
    ``ns`` against the reference's, with the bound of every displaced run: a
    centre that left the reference's DFT+U solution would make every
    displaced run a difference about another state, and the group average
    would then fill the matrix with the group of a state the twin no longer
    has. And the forces: the twin is the reference crystal on the star of the
    reference's k-points, so its forces are the reference's to the SCF
    threshold. A twin on another k-set (a shifted grid sampled raw, the
    defect of ``REVIEW.md`` finding 1) read 2.0e-3 Ry/bohr on silicon at its
    symmetric positions; the star reads 2.2e-8 (``PLAN.md`` P214).
    """
    distance = centre.ns_distance_from_start
    if distance and max(distance.values()) > max_ns_distance:
        raise RuntimeError(
            f"the centre of the finite displacements, the reference crystal on the "
            f"nosym k-set, moved the occupation matrix by "
            f"{max(distance.values()):.3g} from the reference state's, above "
            f"max_ns_distance = {max_ns_distance:g}: it converged to another "
            f"solution of the DFT+U functional than the one the phonons were asked "
            f"for. Run the reference without symmetry, so that it is the centre")
    reference_forces = np.asarray(
        compute_forces(calculation, reference, method=force_method).forces)
    change = float(np.abs(forces - reference_forces).max())
    if change > MAX_CENTRE_FORCE_CHANGE:
        raise RuntimeError(
            f"the forces of the centre on the nosym k-set differ from the reference "
            f"run's by {change:.2e} Ry/bohr, above {MAX_CENTRE_FORCE_CHANGE:g}: the "
            f"displaced runs would sample another crystal than the reference. If the "
            f"reference was converged loosely, converge it tighter (conv_thr)")


def _displaced_forces(pseudos, twin, centre, *, conv_thr, force_method, nbnd,
                      mixing_mode, mixing_beta, verbose, scf_options):
    """``positions -> (forces, record)`` by one SCF from the centre's state."""
    from defuqumat.parallel import current_pools

    carry = _carries_states(scf_options, current_pools())

    def forces_at(moved):
        calculation = twin.at_positions(jnp.asarray(moved))
        density, becsum = _extrapolate(twin, calculation, centre, "atomic")
        carried = ([centre.wavefunctions]
                   if carry and centre.wavefunctions is not None else [])
        options = _next_step_options(scf_options, carried)
        result = run_scf(
            calculation.system, pseudos, nbnd=nbnd, conv_thr=conv_thr,
            calculation=calculation, mixing_mode=mixing_mode,
            mixing_beta=mixing_beta, starting_density=density,
            starting_becsum=becsum, starting_ns=centre.ns,
            starting_wavefunctions=_randomized(carried.pop()) if carried else None,
            verbose=False, **{**options, "auto_checkpoint": False})
        result.require_converged("a displaced run of the finite phonons")
        computed = compute_forces(calculation, result, method=force_method)
        # Before ``sumfor``: the corrected forces sum to zero by construction,
        # so their differences would obey the sum rule over the force index
        # whatever the calculation did. The twin uses no symmetry, so this is
        # the force before any correction.
        forces = (np.asarray(computed.forces)
                  + np.asarray(computed.total_before_correction) / computed.forces.shape[0])
        distance = result.ns_distance_from_start
        record = {"energy": float(result.total_energy),
                  "iterations": int(result.iterations),
                  "ns_distance": (None if not distance
                                  else float(max(distance.values())))}
        return np.asarray(forces), record

    return forces_at
