"""``projwfc.x``: project the states on atomic orbitals and resolve the DOS.

``PP/src/projwfc.f90`` and ``PP/src/partialdos.f90``. The sequence ``pw.x`` +
``projwfc.x`` is, in this order:

1. an SCF (or an NSCF on a denser grid) leaves a set of wavefunctions;
2. every band at every k-point is projected onto the Löwdin-orthogonalised
   pseudo-atomic orbitals of the crystal (:mod:`defuqumat.projwfc.projections`);
3. those projections weight the same Brillouin-zone integration a plain density
   of states is, and the same weights integrated against the occupations are
   the Löwdin charges.

Step 3 is here and it is bookkeeping plus one extra weight:

    D_p(E) = sum_k w_k sum_b delta(E - e_kb) |<phi_p|S|psi_kb>|^2

is the *same* integration :mod:`defuqumat.workflows.dos` performs, with a
per-band weight in front of the delta -- so it goes through the same registry
rather than growing a second implementation. Every scheme takes an optional
``projections`` argument, both families implement it, and ``sum_p D_p = D``
holds to round-off whenever the projections sum to one.

**Nothing is diagonalised in step 2.** ``projwfc.x`` reads the wavefunctions a
``pw.x`` run wrote and projects those, and this follows it: given an
:class:`~defuqumat.scf.driver.SCFResult` the projection is of the states the SCF
converged, on the k-points it converged them at. That is also the only route
open to a PAW dataset, because a fixed-density re-diagonalisation needs a
``becsum`` that is not carried across (see
:func:`defuqumat.workflows.nscf.fixed_density_states`) -- and it costs nothing,
since re-solving the same Hamiltonian at the same k-points returns the same
states. A **denser grid** (``grid=``) is the usual thing to want for a density
of states, and that route is an NSCF run: the density is frozen, the bands are
re-solved on the finer grid, and *those* states are projected.

The **spilling parameter** ``1 - sum n / nelec`` (Sanchez-Portal et al., Solid
State Commun. **95**, 685 (1995)) is how much of the occupied subspace the
atomic basis fails to span, and it is the number that says how much of the sum
rule a pseudo-atomic basis can be expected to satisfy at all. Silicon's is
0.008, so the projected density of states adds up to the total to about a
percent and no better -- by construction, not by error.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from defuqumat.projwfc.channels import L_LABELS, M_LABELS, AtomicChannel, projection_channels
from defuqumat.projwfc.projections import atomic_projections, calculation_channels
from defuqumat.pseudo.upf import Pseudopotential
from defuqumat.scf.driver import Calculation
from defuqumat.scf.tetrahedra import build_tetrahedra, folded_grid, tetrahedron_kind
from defuqumat.system.builder import System
from defuqumat.system.kpoints import KPoints, covers_a_whole_grid, is_reduced
from defuqumat.units import RY_TO_EV
from defuqumat.workflows.dos import (
    DEFAULT_DELTA_E,
    DensityOfStates,
    compute_dos,
    default_scheme,
    energy_grid,
    get_dos_scheme,
    is_tetrahedron_scheme,
)
from defuqumat.workflows.nscf import (
    NSCFResult, denser_grid, fixed_density_states, threaded_calculation,
)

__all__ = [
    "ProjectedDOS",
    "LowdinCharges",
    "compute_pdos",
    "lowdin_charges",
    "partial_energy_grid",
    "split_spin_columns",
    "resolve_spin_axis",
    "default_spin_axis",
    "site_moments",
    "local_axes",
    "LOCAL_AXIS_FLOOR",
    "project_states",
    "run_pdos",
    "BandProjections",
    "run_band_projections",
]


def partial_energy_grid(
    eigenvalues: np.ndarray,
    emin: float | None = None,
    emax: float | None = None,
    delta_e: float = DEFAULT_DELTA_E,
    degauss: float = 0.0,
) -> np.ndarray:
    """``partialdos``'s energy grid, in Ry.

    ``dos.f90`` and ``partialdos.f90`` compute the same ``ne`` and then loop
    over it differently: ``dos.f90`` writes ``ndos`` points ``1..ndos`` and
    ``partialdos`` writes ``ne + 1`` points ``0..ne``. So a projected density of
    states carries exactly one energy point more than the total one on the same
    settings, and a comparison against ``filpdos`` that assumes otherwise is off
    by a row at one end.
    """
    grid = energy_grid(eigenvalues, emin, emax, delta_e, degauss)
    return np.append(grid, grid[-1] + delta_e)


# --------------------------------------------------------------------------
# Löwdin charges
# --------------------------------------------------------------------------


@dataclass
class LowdinCharges:
    """``print_lowdin``'s table: charge per atom, per ``l``, and per ``m``.

    ``charges`` is ``(nat, lmax+1)`` and ``charges_lm`` ``(nat, lmax+1,
    2 lmax+1)``, with a leading spin axis when ``nspin = 2`` -- squeezed away
    otherwise, the convention every result object here follows. Entries for an
    ``(atom, l)`` the crystal does not have are zero, as QE's arrays are.
    """

    charges: np.ndarray
    charges_lm: np.ndarray
    spilling: float
    nelec: float
    nspin: int = 1

    @property
    def charges_by_spin(self) -> np.ndarray:
        return self.charges if self.nspin == 2 else self.charges[None]

    @property
    def charges_lm_by_spin(self) -> np.ndarray | None:
        """``None`` for a spinor projection, which has no ``m`` to resolve."""
        if self.charges_lm is None:
            return None
        return self.charges_lm if self.nspin == 2 else self.charges_lm[None]

    @property
    def total(self) -> np.ndarray:
        """``(nat,)``: the total charge on each atom, both channels summed."""
        return self.charges_by_spin.sum(axis=(0, 2))

    @property
    def polarization(self) -> np.ndarray:
        """``(nat,)``: up minus down per atom. Zero for an unpolarized run."""
        by_spin = self.charges_by_spin.sum(axis=2)
        return by_spin[0] - by_spin[1] if self.nspin == 2 else np.zeros_like(by_spin[0])

    def format(self, species: tuple[str, ...] = ()) -> str:
        """``print_lowdin``'s block, close enough to diff against by eye."""
        lines = ["Lowdin Charges:", ""]
        by_spin = self.charges_by_spin
        lm_by_spin = self.charges_lm_by_spin
        for atom in range(by_spin.shape[1]):
            name = f" ({species[atom]})" if atom < len(species) else ""
            lines.append(
                f"     Atom #{atom + 1:4d}{name}: total charge = "
                f"{by_spin[:, atom].sum():8.4f}"
            )
            for spin in range(by_spin.shape[0]):
                prefix = (
                    "       " if self.nspin == 1
                    else ("       spin up    " if spin == 0 else "       spin down  ")
                )
                for l in range(by_spin.shape[2]):
                    if abs(by_spin[spin, atom, l]) < 1.0e-8:
                        continue
                    detail = ", ".join(
                        f"{L_LABELS[l]}{M_LABELS[l][m]}="
                        f"{lm_by_spin[spin, atom, l, m]:8.4f}"
                        for m in range(2 * l + 1)
                    ) if l and lm_by_spin is not None else ""
                    lines.append(
                        f"{prefix}{L_LABELS[l]} = {by_spin[spin, atom, l]:8.4f}"
                        + (f", {detail}" if detail else "")
                    )
        lines.append(f"     Spilling Parameter: {self.spilling:8.4f}")
        return "\n".join(lines)


def lowdin_charges(
    projections: np.ndarray,
    occupations: np.ndarray,
    channels: tuple[AtomicChannel, ...],
    nat: int,
    nelec: float,
) -> LowdinCharges:
    """``print_proj``'s charge estimate.

    ``projections`` is ``(nspin, nk, nproj, nbnd)`` and ``occupations`` the
    matching ``(nspin, nk, nbnd)`` weights -- occupations *times* k-point
    weights, which is what QE's ``wg`` is and what an SCF or NSCF result
    carries. Using ``f_kb`` without ``w_k`` gives a number wrong by the size of
    the irreducible wedge that still looks like a charge.
    """
    projections = np.asarray(projections)
    occupations = np.asarray(occupations)
    if projections.ndim == 3:
        projections = projections[None]
    if occupations.ndim == 2:
        occupations = occupations[None]

    nspin = projections.shape[0]
    lmax = max((channel.l for channel in channels), default=0)
    charges = np.zeros((nspin, nat, lmax + 1))
    # ``print_lowdin`` allocates ``charges_lm`` only ``IF ( nspin /= 4 )``, and
    # the reason is not storage: a spinor column is a spin-angle function, so it
    # has an ``m_j`` and no ``m`` -- there is no ``p_x`` weight to report, and
    # the ``2 lmax + 1`` axis is the wrong shape for the ``2j+1`` members of a
    # shell as well as the wrong label. Left as ``None`` rather than filled with
    # something that would index without meaning anything.
    spinor = any(channel.spinor for channel in channels)
    charges_lm = (
        None if spinor else np.zeros((nspin, nat, lmax + 1, 2 * lmax + 1))
    )

    # (nspin, nproj): the occupied weight in each column, summed over k and band.
    weight = np.einsum(
        "skpb,skb->sp", projections, occupations[..., : projections.shape[-1]]
    )
    for channel in channels:
        charges[:, channel.atom, channel.l] += weight[:, channel.index]
        if charges_lm is not None:
            charges_lm[:, channel.atom, channel.l, channel.m] += weight[:, channel.index]

    return LowdinCharges(
        charges=charges if nspin == 2 else charges[0],
        charges_lm=(
            None if charges_lm is None else
            (charges_lm if nspin == 2 else charges_lm[0])
        ),
        spilling=1.0 - float(charges.sum()) / nelec,
        nelec=float(nelec),
        nspin=nspin,
    )


# --------------------------------------------------------------------------
# The result
# --------------------------------------------------------------------------


@dataclass
class ProjectedDOS:
    """``D_p(E)`` per atomic orbital, with the total beside it.

    ``pdos`` is ``(nproj, nE)`` for an unpolarized run and ``(2, nproj, nE)``
    for LSDA -- the spin axis squeezed away when there is one channel, as
    everywhere else, with :attr:`pdos_by_spin` always carrying it. Units are
    states/Ry per cell, with the spin degeneracy already in, so summing over a
    complete set of channels would give back :attr:`total`'s ``dos``; the atomic
    basis is not complete, and the difference is the spilling.
    """

    energies: np.ndarray  # (nE,), Ry
    pdos: np.ndarray  # (nproj, nE) or (2, nproj, nE), states/Ry
    integrated: np.ndarray  # same shape, states
    channels: tuple[AtomicChannel, ...]
    #: The *unprojected* density of states on the same grid and the same scheme
    #: -- ``pdos_tot``'s ``dos(E)`` column, which is what the sum rule compares
    #: against.
    total: DensityOfStates
    scheme: str
    nspin: int = 1
    fermi_energy: float | None = None  # Ry
    charges: LowdinCharges | None = None
    projectors: str = "ortho-atomic"
    #: The axis the two spin channels of a noncollinear run without spin-orbit
    #: coupling are resolved along: ``"z"``, ``"local"`` (each atom along its
    #: own moment) or ``"vector"`` (an axis given by the caller). ``None`` for
    #: every other regime.
    spin_axis: str | None = None
    #: ``(nat, 3)`` unit vectors: the axis of each atom, in the laboratory frame
    #: of the home cell. On a spin spiral the moment of the atom in the cell at
    #: ``R`` is this one turned about ``z`` by ``-2 pi q . R`` (``q`` and ``R``
    #: crystal), the frame :meth:`~defuqumat.calculator.Calculator.
    #: get_angular_momenta` returns. ``None`` where :attr:`spin_axis` is.
    spin_axes: np.ndarray | None = None
    #: The atoms ``"local"`` left along ``z``, their Löwdin moment being below
    #: :data:`LOCAL_AXIS_FLOOR`.
    kept_z: tuple[int, ...] = ()

    @property
    def energies_ev(self) -> np.ndarray:
        return self.energies * RY_TO_EV

    @property
    def pdos_by_spin(self) -> np.ndarray:
        """``(nspin, nproj, nE)`` whatever ``nspin`` is."""
        return self.pdos if self.nspin == 2 else self.pdos[None]

    @property
    def integrated_by_spin(self) -> np.ndarray:
        return self.integrated if self.nspin == 2 else self.integrated[None]

    @property
    def summed(self) -> np.ndarray:
        """``pdostot``: every channel added up, the shape of a plain DOS."""
        return (
            self.pdos_by_spin.sum(axis=1) if self.nspin == 2 else self.pdos.sum(axis=0)
        )

    def select(
        self,
        atom: int | None = None,
        l: int | str | None = None,
        species: str | None = None,
        m: int | None = None,
        wfc: int | None = None,
        j: float | None = None,
        mj: float | None = None,
    ) -> np.ndarray:
        """The channels matching every constraint given, summed.

        ``(nE,)``, or ``(2, nE)`` for a polarized run. ``l`` accepts either the
        number or its letter, so ``select(species="Si", l="p")`` reads the way
        the question is asked. ``j`` and ``mj`` pick the columns of a spin-orbit
        run (``select(l="p", j=1.5, mj=0.5)``), compared to 1e-6; ``m`` there is
        the 0-based index of the column inside its ``j`` shell.
        """
        if isinstance(l, str):
            l = L_LABELS.index(l.lower())
        picked = [
            channel.index
            for channel in self.channels
            if (atom is None or channel.atom == atom)
            and (l is None or channel.l == l)
            and (species is None or channel.species == species)
            and (m is None or channel.m == m)
            and (wfc is None or channel.wfc == wfc)
            and (j is None or (channel.j is not None and abs(channel.j - j) < 1e-6))
            and (mj is None or (channel.mj is not None and abs(channel.mj - mj) < 1e-6))
        ]
        chosen = self.pdos_by_spin[:, picked].sum(axis=1)
        return chosen if self.nspin == 2 else chosen[0]

    def shells(self) -> tuple[tuple[AtomicChannel, ...], ...]:
        """The channels grouped by ``(atom, wfc)`` -- one group per output file.

        ``partialdos`` writes one file per shell, with an ``ldos`` column (the
        shell's own sum) and one ``pdos`` column per ``m``. On a spin-orbit run
        the two ``j`` of a fully relativistic shell share ``wfc`` and are two
        files (``partialdos_nc``), so ``j`` is part of the key.
        """
        groups: dict[tuple, list[AtomicChannel]] = {}
        for channel in self.channels:
            groups.setdefault((channel.atom, channel.wfc, channel.j), []).append(channel)
        return tuple(tuple(group) for group in groups.values())

    def plot(self, ax=None, ev: bool = True, zero: bool = True, by: str = "shell",
             total: bool = True, **kwargs):
        """Draw the projected density of states, and return the axes.

        ``by`` groups the curves: ``"shell"`` gives one per ``(atom, l)`` --
        what ``projwfc.x`` writes one file per -- ``"species"`` sums the
        equivalent atoms together, and ``"l"`` keeps only the angular momentum.
        ``total`` overlays the unprojected DOS, which is the sum rule made
        visible: where the coloured curves fall short of it, that weight is the
        spilling.
        """
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots()
        reference = self.fermi_energy if (zero and self.fermi_energy is not None) else 0.0
        energies = (self.energies - reference) * (RY_TO_EV if ev else 1.0)
        scale = 1.0 / RY_TO_EV if ev else 1.0

        curves: dict[str, np.ndarray] = {}
        summed = self.pdos_by_spin.sum(axis=0)
        for group in self.shells():
            channel = group[0]
            # ``shell`` is already "Si1 3S" -- the atom label is in it, so
            # only the coarser groupings have to build a key of their own.
            if by == "species":
                key = f"{channel.species} {channel.label or channel.l_label}"
            elif by == "l":
                key = channel.l_label
            else:
                key = channel.shell
            weight = sum(summed[c.index] for c in group)
            curves[key] = curves.get(key, 0.0) + weight

        if total:
            ax.plot(energies, self.total.total_dos * scale, color="0.4", lw=1.0,
                    label="total")
        for label, curve in curves.items():
            ax.plot(energies, curve * scale, label=label, **kwargs)
        if reference:
            ax.axvline(0.0, color="0.6", lw=0.8, ls="--")
        ax.set_ylim(bottom=0.0)
        unit = "eV" if ev else "Ry"
        ax.set_xlabel(f"E - E$_F$ ({unit})" if reference else f"Energy ({unit})")
        ax.set_ylabel("PDOS (states/eV)" if ev else "PDOS (states/Ry)")
        ax.legend()
        return ax

    def at(self, energy: float, **selection) -> float:
        """The selected channels' ``D(E)`` at one energy, in states/Ry."""
        values = self.select(**selection)
        if self.nspin == 2:
            values = values.sum(axis=0)
        return float(np.interp(energy, self.energies, values))


# --------------------------------------------------------------------------
# ``partialdos_nc``: a noncollinear run without spin-orbit coupling
# --------------------------------------------------------------------------


def split_spin_columns(channels, projections, eigenvalues, occupations):
    """``partialdos_nc``'s ``nspin0 = 2`` layout, for a run without ``lspinorb``.

    Without spin-orbit coupling ``s_z`` is still a good quantum number, so
    ``atomic_wfc_nc`` builds an up and a down copy of every harmonic and the
    projection has ``2 natomwfc`` columns where a collinear run has
    ``natomwfc``. ``partialdos.f90``'s noncollinear branch then does not report
    twice as many channels: it sets ``nspin0 = 2`` and routes each column into
    an up or a down *density of states* by which half of the shell it sits in,
    so what comes out has the shape an LSDA projection has.

    That is what this does, and it is bookkeeping rather than physics: the
    ``(1, nk, 2 nproj, nbnd)`` projection becomes ``(2, nk, nproj, nbnd)`` and
    the single set of bands is repeated to match, because **both** spin
    channels are projections of the same spinor bands. Each column keeps its
    own weight, so the two channels still add up to what the unsplit table
    would have given.

    The one thing to get right is the order. ``fill_nlmchi``'s noncollinear
    branch emits every ``m`` of a shell up and then every ``m`` down, inside a
    loop over atoms and orbitals, so taking the ``s_z > 0`` columns in order
    gives exactly the scalar table -- which is what makes the collinear limit a
    shape-for-shape comparison against an LSDA run. The labels are renumbered
    and their ``s_z`` dropped, because after the split the spin is an *axis*
    and a column carrying it as well would be labelled twice.

    Returns ``(channels, projections, eigenvalues, occupations)`` unchanged for
    every other regime.
    """
    if not channels or not all(c.s_z is not None for c in channels):
        return channels, projections, eigenvalues, occupations

    up = [c for c in channels if c.s_z > 0.0]
    down = [c for c in channels if c.s_z < 0.0]
    if len(up) != len(down):
        raise ValueError(
            f"the projection has {len(up)} up columns and {len(down)} down "
            "ones; atomic_wfc_nc builds one of each per harmonic"
        )
    for a, b in zip(up, down):
        if (a.atom, a.wfc, a.l, a.m) != (b.atom, b.wfc, b.l, b.m):
            raise ValueError(
                "the up and down columns are not in the same order: "
                f"{a} against {b}. fill_nlmchi emits every m of a shell up and "
                "then every m down, and the split relies on it"
            )

    projections = jnp.asarray(projections)
    if projections.ndim == 3:
        projections = projections[None]
    eigenvalues = jnp.asarray(eigenvalues)
    if eigenvalues.ndim == 2:
        eigenvalues = eigenvalues[None]
    if projections.shape[0] != 1 or eigenvalues.shape[0] != 1:
        raise ValueError(
            "a noncollinear run carries one set of spinor bands and this one "
            f"has {projections.shape[0]}"
        )

    split = jnp.stack([
        jnp.take(projections[0], jnp.asarray([c.index for c in group]), axis=1)
        for group in (up, down)
    ])
    bands = jnp.concatenate([eigenvalues, eigenvalues], axis=0)
    filled = np.asarray(occupations)
    if filled.ndim == 2:
        filled = filled[None]
    filled = np.concatenate([filled, filled], axis=0)

    from dataclasses import replace

    labels = tuple(
        replace(channel, index=position, s_z=None)
        for position, channel in enumerate(up)
    )
    return labels, split, bands, filled


# --------------------------------------------------------------------------
# The spin axis of a noncollinear run without spin-orbit coupling (P203)
# --------------------------------------------------------------------------

#: The Löwdin moment, in electrons, below which ``spin_axis = "local"`` keeps an
#: atom along ``z``: its direction is then not defined by the run. Absolute, so
#: that it does not move with the size of the cell.
LOCAL_AXIS_FLOOR = 1.0e-3


def default_spin_axis(calculation) -> str | None:
    """The spin axis a PDOS takes when none is asked: ``"local"`` on a spiral.

    The user's choice of 2026-11-27 (P203): a spin spiral is resolved along the
    moment of each atom by default, which shows its exchange splitting. On a
    planar spiral the up and down curves along the rotation axis ``z``, which
    ``projwfc.x`` prints for the supercell and Elk by default, are equal, so
    this default differs from both codes on purpose. Every other noncollinear
    run without spin-orbit coupling keeps ``"z"``, its validated default; a
    collinear or a spin-orbit run has no spin axis (``None``).
    """
    system = calculation.system
    if not system.noncolin:
        return None
    if getattr(calculation, "spiral", None):
        return "local"
    if getattr(system, "lspinorb", False):
        return None
    return "z"


def site_moments(components, occupations, channels, nat) -> np.ndarray:
    """``(nat, 3)``: the Löwdin spin moment of each atom, ``sum wg (s_x, s_y, s_z)``.

    ``components`` is :func:`~defuqumat.projwfc.projections.atomic_projections`'
    ``components="spin"`` array, ``channels`` its ``nproj`` labels and
    ``occupations`` the ``(nk, nbnd)`` ``wg``. On a spiral this is in the frame
    turned by ``q . tau`` at each atom. ``s`` here is ``sigma``, not
    ``sigma / 2``: the moment in electrons, twice the ``<S>`` of
    :func:`~defuqumat.projwfc.angular_momentum.angular_momenta`.
    """
    occupations = np.asarray(occupations)
    if occupations.ndim == 3:
        occupations = occupations[0]
    weight = np.einsum("xkpb,kb->xp", np.asarray(components)[1:4],
                       occupations[:, : np.shape(components)[-1]])
    moments = np.zeros((nat, 3))
    for column, channel in enumerate(channels):
        moments[channel.atom] += weight[:, column]
    return moments


def resolve_spin_axis(components, channels, occupations, nat, spin_axis,
                      spiral: bool = False, axes=None):
    """The two non-negative channels along an axis per atom, from ``(n, s)``.

    ``components`` is ``(4, nk, nproj, nbnd)`` (``n, s_x, s_y, s_z``) and
    ``channels`` the ``nproj`` up labels. Returns ``(weights, axes, kept_z)``:
    ``weights[0] = (n + a.s)/2`` and ``weights[1] = (n - a.s)/2``, with ``a``
    the unit axis of the orbital's atom, ``(2, nk, nproj, nbnd)``. Both are
    non-negative, because ``|s| = n`` for each state and ``|s| <= n`` for any
    group average of states, so a DOS scheme and the Löwdin charges see what
    they see for an up/down split.

    ``spin_axis`` is ``"z"``, ``"local"`` or an array, ``(3,)`` or
    ``(nat, 3)``. ``"local"`` takes the direction of each atom's Löwdin moment
    (:func:`site_moments`) and keeps ``z`` for an atom below
    :data:`LOCAL_AXIS_FLOOR`, whose index is returned in ``kept_z``. Signed
    smearing weights enter the direction only. ``axes``, when given, is used
    as it is (a band path has no occupations to find a moment with). On a
    spiral everything here is in the frame turned by ``q . tau``, where a
    fixed laboratory axis with a part across ``z`` is not the same in every
    cell, so only ``+z`` and ``-z`` are accepted. Host-side numpy: nothing
    here is differentiated.
    """
    components = np.asarray(components)
    kept = ()
    if axes is not None:
        axes = np.asarray(axes, dtype=float)
    elif isinstance(spin_axis, str) and spin_axis == "z":
        axes = np.tile([0.0, 0.0, 1.0], (nat, 1))
    elif isinstance(spin_axis, str) and spin_axis == "local":
        moments = site_moments(components, occupations, channels, nat)
        size = np.linalg.norm(moments, axis=1)
        kept = tuple(int(a) for a in np.flatnonzero(size < LOCAL_AXIS_FLOOR))
        axes = np.tile([0.0, 0.0, 1.0], (nat, 1))
        big = size >= LOCAL_AXIS_FLOOR
        axes[big] = moments[big] / size[big, None]
    elif isinstance(spin_axis, str):
        raise ValueError(
            f"unknown spin_axis {spin_axis!r}; expected 'z', 'local' or an axis")
    else:
        axes = np.asarray(spin_axis, dtype=float)
        if axes.shape == (3,):
            axes = np.tile(axes, (nat, 1))
        if axes.shape != (nat, 3):
            raise ValueError(
                f"spin_axis has shape {axes.shape}; expected (3,) or ({nat}, 3)")
        norm = np.linalg.norm(axes, axis=1)
        if np.any(norm < 1e-12):
            raise ValueError("a spin axis of zero length")
        axes = axes / norm[:, None]
        if spiral and np.any(np.linalg.norm(axes[:, :2], axis=1) > 1e-10):
            raise ValueError(
                "a fixed spin axis with a part across z is refused for a spin "
                "spiral: the moment turns about z from one cell to the next, so "
                "the weight along a fixed transverse axis is not the same in "
                "every cell. Use spin_axis='local' (each atom along its own "
                "moment) or 'z'")
    atom = np.array([c.atom for c in channels])
    along = np.einsum("pi,ikpb->kpb", axes[atom], components[1:4])
    weights = np.stack([0.5 * (components[0] + along),
                        0.5 * (components[0] - along)])
    return weights, axes, kept


def turned_to_laboratory(axes, calculation) -> np.ndarray:
    """A spiral's per-atom vectors, from the frame turned by ``q . tau`` to the laboratory.

    The laboratory frame of the home cell: each atom's vector turned about
    ``z`` by ``-2 pi q . tau``, ``tau`` the stored position in crystal
    coordinates, since the turned cross block is the laboratory one times
    ``exp(+2 pi i q . tau)``. The identity on a run that is not a spiral.
    """
    axes = np.array(axes, dtype=float)
    if not getattr(calculation, "spiral", None):
        return axes
    system = calculation.system
    q = np.asarray(system.spiral_q, dtype=float)
    tau = np.asarray(system.structure.positions_crystal(system.cell), dtype=float)
    angle = -2.0 * np.pi * (tau @ q)
    c, s = np.cos(angle), np.sin(angle)
    x, y = axes[:, 0].copy(), axes[:, 1].copy()
    axes[:, 0] = c * x - s * y
    axes[:, 1] = s * x + c * y
    return axes


def laboratory_to_turned(axes, calculation) -> np.ndarray:
    """The inverse of :func:`turned_to_laboratory`."""
    axes = np.array(axes, dtype=float)
    if not getattr(calculation, "spiral", None):
        return axes
    turned = turned_to_laboratory(axes * np.array([1.0, -1.0, 1.0]), calculation)
    return turned * np.array([1.0, -1.0, 1.0])


LOCAL_AXES_NEED_STATES = (
    "spin_axis='local' takes each atom's axis from the Löwdin moment of the SCF's own "
    "states, and this result carries no wavefunctions: pass a result that does, or the "
    "axes themselves (axes=, laboratory frame of the home cell)")


def local_axes(calculation, result, projectors: str = "ortho-atomic"):
    """``(axes, kept_z)``: each atom's local spin axis from the SCF's own states.

    The direction of each atom's Löwdin moment (:func:`site_moments`) from
    ``result``'s wavefunctions and occupations on ``calculation``'s k-set, by
    :func:`resolve_spin_axis` with ``"local"``, and on a spiral turned to the
    laboratory frame of the home cell (:func:`turned_to_laboratory`). An atom
    below :data:`LOCAL_AXIS_FLOOR` keeps ``z``, with a warning, and its index
    is in ``kept_z``. One computation for :func:`run_band_projections` and the
    KPM PDOS (:func:`~defuqumat.kpm.traces.run_kpm_pdos`, P206), so the two
    take the same axes.
    """
    if getattr(result, "wavefunctions", None) is None:
        raise ValueError(LOCAL_AXES_NEED_STATES)
    occupations = np.asarray(result.occupations)
    components = atomic_projections(
        calculation, result.wavefunctions, kind=projectors,
        components="spin")
    labels = [c for c in calculation_channels(calculation) if c.s_z > 0]
    _, axes, kept = resolve_spin_axis(
        components, labels, occupations, calculation.system.structure.nat, "local",
        spiral=bool(calculation.spiral))
    if kept:
        import warnings

        warnings.warn(
            "spin_axis='local' kept z for atom(s) "
            + ", ".join(str(a + 1) for a in kept)
            + f", whose Löwdin moment is below {LOCAL_AXIS_FLOOR} electrons",
            stacklevel=3)
    return turned_to_laboratory(axes, calculation), kept


# --------------------------------------------------------------------------
# The integration
# --------------------------------------------------------------------------


def compute_pdos(
    eigenvalues,
    weights,
    projections,
    energies,
    scheme: str,
    channels: tuple[AtomicChannel, ...],
    degauss: float | None = None,
    tetrahedra=None,
    fermi_energy: float | None = None,
    chunk: int | None = None,
    occupations=None,
    nelec: float | None = None,
    nat: int | None = None,
    projectors: str = "ortho-atomic",
    total_eigenvalues=None,
    spin_axis: str | None = None,
    spin_axes=None,
    kept_z: tuple = (),
) -> ProjectedDOS:
    """Integrate eigenvalues and projections into a projected density of states.

    ``eigenvalues`` is ``(nk, nbnd)`` or ``(nspin, nk, nbnd)`` and
    ``projections`` the matching ``(nk, nproj, nbnd)`` or
    ``(nspin, nk, nproj, nbnd)`` -- the layout
    :func:`defuqumat.projwfc.projections.atomic_projections` returns, which is
    QE's ``proj(nwfc, ibnd, ik)`` with the axes in this project's order.

    The channels are looped over here and nowhere else, exactly as
    :func:`defuqumat.workflows.dos.compute_dos` does it.

    ``total_eigenvalues`` is the band set the **unprojected** density of states
    is built from, and it is not always ``eigenvalues``: a noncollinear run
    without spin-orbit coupling is projected into two spin channels that are
    projections of *one* set of spinor bands (:func:`split_spin_columns`), so
    the bands are repeated for the channel integration and passing them on to
    ``compute_dos`` would count every state twice. Defaults to
    ``eigenvalues``, which is every other regime.
    """
    energies = jnp.asarray(energies)
    eigenvalues = jnp.asarray(eigenvalues)
    weights = jnp.asarray(weights)
    projections = jnp.asarray(projections)
    scheme_function = get_dos_scheme(scheme)

    bands = eigenvalues if eigenvalues.ndim == 3 else eigenvalues[None]
    projected = projections if projections.ndim == 4 else projections[None]
    options = {} if chunk is None else {"chunk": chunk}

    results = [
        scheme_function(
            channel_bands,
            weights,
            energies,
            degauss=degauss,
            tetrahedra=tetrahedra,
            # ``(nk, nbnd, nproj)``: the schemes take a projection as a weight
            # on a band, so the channel axis is trailing there.
            projections=jnp.transpose(channel_projections, (0, 2, 1)),
            **options,
        )
        for channel_bands, channel_projections in zip(bands, projected)
    ]
    nspin = len(results)
    pdos = np.stack([np.asarray(d).T for d, _ in results])
    integrated = np.stack([np.asarray(n).T for _, n in results])

    total = compute_dos(
        eigenvalues if total_eigenvalues is None else jnp.asarray(total_eigenvalues),
        weights,
        energies,
        scheme,
        degauss=degauss,
        tetrahedra=tetrahedra,
        fermi_energy=fermi_energy,
        **options,
    )

    charges = None
    if occupations is not None and nelec:
        charges = lowdin_charges(
            np.asarray(projections),
            np.asarray(occupations),
            channels,
            nat if nat is not None else 1 + max(c.atom for c in channels),
            nelec,
        )

    return ProjectedDOS(
        energies=np.asarray(energies),
        pdos=pdos if nspin == 2 else pdos[0],
        integrated=integrated if nspin == 2 else integrated[0],
        channels=tuple(channels),
        total=total,
        scheme=scheme.lower(),
        nspin=nspin,
        fermi_energy=fermi_energy,
        charges=charges,
        projectors=projectors,
        spin_axis=spin_axis,
        spin_axes=None if spin_axes is None else np.asarray(spin_axes),
        kept_z=tuple(kept_z),
    )


# --------------------------------------------------------------------------
# The workflow
# --------------------------------------------------------------------------


def _projection_tetrahedra(scheme: str, kpoints: KPoints, symmetries, cell,
                           grid_symmetry=None):
    """The tetrahedra a *projected* density of states integrates over.

    ``grid_symmetry`` is the run's :meth:`~defuqumat.system.builder.System.
    grid_symmetry` triple, the group the k-set was reduced with, read exactly as
    :func:`~defuqumat.scf.tetrahedra.tetrahedra_for` reads it. Folding the corners
    with ``symmetries`` and time reversal on, as this did, sends them to the wrong
    representatives under ``nosym``, under ``noinv`` and for a magnetic spinor
    (audit 2026-11-15, ``hubbard-projwfc`` F1).

    ``do_projwfc`` promotes ``tetra_type = 0`` to 1 before it builds anything --
    it runs the **linear** method for a PDOS whatever the SCF occupied its bands
    with, because Bloechl's curvature correction is not the derivative of an
    occupation and there is nothing to weight per corner with. That substitution
    has to happen here rather than in the integration, because the two families
    do not cut a microcell into the same tetrahedra at all (`PLAN.md` P8, trap
    2): Bloechl fixes one body diagonal, and the linear and optimised methods
    pick the shortest of the four.
    """
    kind = tetrahedron_kind(scheme)
    kind = "linear" if kind == "bloechl" else kind
    # The triple resolved, and the list checked against its fold, as for the
    # DOS (audit 2026-11-20c #1).
    grid, shift, rotations, time_reversal, t_rev, equiv = folded_grid(
        kpoints, symmetries, cell, grid_symmetry)
    return build_tetrahedra(
        kind,
        grid,
        shift,
        rotations,
        np.asarray(cell.bg_2pi_alat),
        time_reversal=time_reversal,
        t_rev=t_rev,
        precision=kpoints.precision,
        equiv=equiv,
    )


def project_states(
    calculation: Calculation,
    wavefunctions,
    eigenvalues,
    occupations,
    scheme: str | None = None,
    degauss: float | None = None,
    emin: float | None = None,
    emax: float | None = None,
    delta_e: float = DEFAULT_DELTA_E,
    fermi_energy: float | None = None,
    projectors: str = "ortho-atomic",
    symmetrize: bool = True,
    chunk: int | None = None,
    spin_axis=None,
    axes=None,
) -> ProjectedDOS:
    """Project a set of states and integrate them, with nothing re-solved.

    ``wavefunctions`` is ``(nspin, nk, nbnd, npwx)`` on ``calculation``'s own
    k-points, ``eigenvalues`` and ``occupations`` the matching
    ``(nspin, nk, nbnd)`` -- ``occupations`` being ``wg``, occupations times
    k-point weights.

    ``spin_axis`` resolves the two channels of a noncollinear run without
    spin-orbit coupling: ``"z"`` (``partialdos_nc``'s up and down), ``"local"``
    (each atom along its own Löwdin moment), or a ``(3,)`` or ``(nat, 3)``
    laboratory axis. ``None`` is :func:`default_spin_axis`: ``"local"`` on a
    spin spiral, ``"z"`` otherwise. ``"z"`` is the split of the up and down
    columns as it was before P203; the others go through the four spin
    components (:func:`~defuqumat.projwfc.projections.atomic_projections`'
    ``components="spin"``) and :func:`resolve_spin_axis`. A spin-orbit run has
    ``|l j m_j>`` columns, which have no spin axis, so it takes ``None`` or
    ``"z"`` only. ``axes`` is for a caller that already has the local axes, in
    the laboratory frame of the home cell (a band path).
    """
    from dataclasses import replace

    system = calculation.system
    default = default_spin_axis(calculation)
    if spin_axis is None:
        spin_axis = default
    is_z = isinstance(spin_axis, str) and spin_axis == "z"
    if default is None and not (spin_axis is None or is_z):
        raise ValueError(
            "spin_axis other than 'z' needs a noncollinear run without spin-orbit "
            "coupling: a |l j m_j> column has no spin axis, and a collinear run "
            "carries its two channels already")
    if is_z and axes is not None and not np.allclose(
            np.asarray(axes, dtype=float), [0.0, 0.0, 1.0], atol=1e-12):
        # ``axes`` decides the split when given (:func:`resolve_spin_axis`), so
        # the result would carry the label ``"z"`` on weights along other axes.
        raise ValueError(
            "spin_axis='z' with axes that are not +z: the weights would be "
            "resolved along the given axes and labelled 'z'. Pass "
            "spin_axis='local' with these axes (or, on a run that is not a "
            "spiral, the axes themselves as spin_axis)")
    channels = calculation_channels(calculation)
    kept_z = ()
    if default is None or (is_z and axes is None):
        projections = atomic_projections(
            calculation, wavefunctions, kind=projectors, symmetrize=symmetrize
        )
        # ``partialdos_nc``'s ``nspin0 = 2``: a noncollinear run without
        # spin-orbit coupling reports an up and a down density of states
        # rather than twice as many columns. Every other regime comes back
        # untouched.
        bands = eigenvalues
        channels, projections, bands, occupations = split_spin_columns(
            channels, projections, eigenvalues, occupations
        )
        if default is not None:
            axes = np.tile([0.0, 0.0, 1.0], (system.structure.nat, 1))
    else:
        kset = system.kpoints
        whole = not is_reduced(kset) and (
            kset.grid is not None or covers_a_whole_grid(kset, system.cell))
        if not calculation.spiral and calculation.use_symmetry and not whole:
            # The components of each state are exact, but this sums them with
            # the k-weights, and on a wedge the sum needs the group average
            # that ``atomic_projections`` refuses (V8). Read here rather than
            # there, because a band path is also an explicit list that covers
            # no whole grid, and its states are read one by one. Measured on
            # a zigzag magnet with the group {E, T m_y}, its 4-of-8 wedge
            # given as an explicit list of equal weights (which
            # ``is_reduced`` does not see): s_y per orbital -9.8e-4 against
            # 1e-9 on the whole grid.
            raise NotImplementedError(
                "a PDOS along an axis other than z of a noncollinear run that "
                "is not a spin spiral, with symmetry, needs a k-set known to be "
                "the whole mesh: this one is reduced or an explicit list that "
                "covers no whole grid, and the group average of the transverse "
                "spin under a magnetic group with time-reversed operations is "
                "not checked. Run with nosym = .true. on an automatic grid, or "
                "use spin_axis='z'"
            )
        components = atomic_projections(
            calculation, wavefunctions, kind=projectors, symmetrize=symmetrize,
            components="spin",
        )
        up = [c for c in channels if c.s_z > 0.0]
        channels = tuple(replace(c, index=i, s_z=None) for i, c in enumerate(up))
        bands = jnp.asarray(eigenvalues)
        bands = bands if bands.ndim == 3 else bands[None]
        bands = jnp.concatenate([bands, bands], axis=0)
        filled = np.asarray(occupations)
        filled = filled if filled.ndim == 3 else filled[None]
        given = None if axes is None else laboratory_to_turned(axes, calculation)
        projections, axes, kept_z = resolve_spin_axis(
            components, channels, filled[0], system.structure.nat, spin_axis,
            spiral=bool(calculation.spiral), axes=given)
        occupations = np.concatenate([filled, filled], axis=0)
        if kept_z:
            import warnings

            warnings.warn(
                "spin_axis='local' kept z for atom(s) "
                + ", ".join(str(a + 1) for a in kept_z)
                + f", whose Löwdin moment is below {LOCAL_AXIS_FLOOR} electrons",
                stacklevel=2)
        axes = turned_to_laboratory(axes, calculation)

    scheme, degauss = default_scheme(system, scheme, degauss, delta_e)
    tetrahedra = None
    if is_tetrahedron_scheme(scheme):
        tetrahedra = _projection_tetrahedra(
            scheme, system.kpoints, calculation.symmetries, system.cell,
            system.grid_symmetry(),
        )
        degauss = 0.0

    energies = partial_energy_grid(
        np.asarray(eigenvalues), emin, emax, delta_e, degauss or 0.0
    )
    return compute_pdos(
        bands,
        system.kpoints.weights,
        projections,
        energies,
        scheme,
        channels,
        degauss=degauss,
        tetrahedra=tetrahedra,
        fermi_energy=fermi_energy,
        chunk=chunk,
        occupations=occupations,
        nelec=calculation.nelec,
        nat=system.structure.nat,
        projectors=projectors,
        total_eigenvalues=eigenvalues,
        spin_axis=(None if default is None else
                   spin_axis if isinstance(spin_axis, str) else "vector"),
        spin_axes=axes,
        kept_z=kept_z,
    )


def run_pdos(
    system: System,
    pseudos: tuple[Pseudopotential, ...],
    result,
    grid: tuple[int, int, int] | None = None,
    shift: tuple[int, int, int] | None = None,
    kpoints: KPoints | None = None,
    nbnd: int | None = None,
    scheme: str | None = None,
    degauss: float | None = None,
    emin: float | None = None,
    emax: float | None = None,
    delta_e: float = DEFAULT_DELTA_E,
    projectors: str = "ortho-atomic",
    symmetrize: bool = True,
    conv_thr: float = 1.0e-6,
    chunk: int | None = None,
    k_batch: int | None | str = "default",
    calculation=None,
    spin_axis=None,
    memory_check: str | None = None,
) -> tuple[ProjectedDOS, NSCFResult]:
    """A converged SCF in, ``(ProjectedDOS, NSCFResult)`` out.

    ``result`` is the :class:`~defuqumat.scf.driver.SCFResult` of that run -- the
    density alone is not enough, because what is projected is the
    *wavefunctions*.

    Without ``grid`` or ``kpoints`` the SCF's own states are projected on the
    SCF's own k-points, which is what ``projwfc.x`` does when it is pointed at a
    ``pw.x`` ``outdir``. With either, the bands are re-solved there first.

    ``calculation`` is the SCF's own, used on its own k-set or moved to
    ``kpoints`` rather than a second one built beside it
    (:func:`~defuqumat.workflows.nscf.threaded_calculation`).

    ``spin_axis`` is :func:`project_states`': ``None`` resolves to ``"local"``
    on a spin spiral and ``"z"`` on every other noncollinear run without
    spin-orbit coupling.

    ``memory_check`` is the check of the re-solve's kept states before it
    starts (:func:`~defuqumat.workflows.nscf.fixed_density_states`).
    """
    from defuqumat.system.symmetry import require_no_spin_flip
    require_no_spin_flip(system, "run_pdos")
    if kpoints is None and grid is not None:
        kpoints = denser_grid(system, grid, shift)

    # The caller's own calculation, when handed one, is used on its own k-set or
    # moved to ``kpoints`` rather than a second one built beside it
    # (``notes/GPU-MEMORY-NEXT.md`` item 20); ``resolve`` remembers which branch the
    # k-set asked for, since a moved calculation carries it and ``kpoints``
    # comes back ``None``.
    resolve = kpoints is not None
    calculation, system, kpoints, k_batch = threaded_calculation(
        calculation, system, kpoints, k_batch)
    if not resolve:
        if calculation is None:
            calculation = Calculation(system, pseudos, k_batch=k_batch)
        eigenvalues = jnp.asarray(result.eigenvalues_by_spin)
        wavefunctions = result.wavefunctions
        occupations = np.asarray(
            result.occupations if result.nspin == 2 else result.occupations[None]
        )
        levels = {
            "fermi_energy": result.fermi_energy,
            "homo": result.homo,
            "lumo": result.lumo,
            "fermi_energy_up": result.fermi_energy_up,
            "fermi_energy_down": result.fermi_energy_down,
        }
    else:
        # **The whole of the mixed state, not one member of it.** This passed
        # nine positional arguments into a signature that takes more, so ``tau``
        # and ``becsum`` were dropped and a PAW or meta-GGA projected DOS on a
        # denser grid stopped on ``fixed_density_states``' own refusal -- with
        # no argument through which to satisfy it. That is ``PLAN.md`` P38's
        # defect (``run_dos`` never forwarded ``becsum`` or ``ns``) surviving in
        # the sibling workflow P38 did not touch. Every one of these is sitting
        # on ``result`` and always was.
        calculation, system, eigenvalues, wavefunctions = fixed_density_states(
            system, pseudos, result.density, kpoints, nbnd, conv_thr, k_batch,
            ns=getattr(result, "ns", None),
            tau=getattr(result, "tau", None),
            becsum=tuple(getattr(result, "becsum", ()) or ()),
            field=getattr(result, "magnetic_field", None),
            field_scale=getattr(result, "field_scale", None),
            calculation=calculation, memory_check=memory_check,
        )
        eigenvalues = jnp.asarray(eigenvalues)
        wg, levels = calculation.occupations(eigenvalues)
        occupations = np.asarray(wg)

    fermi_energy = levels.get("fermi_energy")
    if fermi_energy is None:
        fermi_energy = levels.get("homo")

    pdos = project_states(
        calculation,
        wavefunctions,
        eigenvalues,
        occupations,
        scheme=scheme,
        degauss=degauss,
        emin=emin,
        emax=emax,
        delta_e=delta_e,
        fermi_energy=fermi_energy,
        projectors=projectors,
        symmetrize=symmetrize,
        chunk=chunk,
        spin_axis=spin_axis,
    )
    nspin = calculation.nspin
    states = NSCFResult(
        kpoints=calculation.system.kpoints,
        eigenvalues=np.asarray(eigenvalues if nspin == 2 else eigenvalues[0]),
        occupations=occupations if nspin == 2 else occupations[0],
        fermi_energy=levels.get("fermi_energy"),
        homo=levels.get("homo"),
        lumo=levels.get("lumo"),
        nspin=nspin,
        fermi_energy_up=levels.get("fermi_energy_up"),
        fermi_energy_down=levels.get("fermi_energy_down"),
    )
    return pdos, states


# --------------------------------------------------------------------------
# Fat bands: the projections along a k-path (P203)
# --------------------------------------------------------------------------


@dataclass
class BandProjections:
    """The weight of each atomic orbital in each band, k-point by k-point.

    ``weights`` is ``(nspin, nk, nproj, nbnd)``: ``|<phi|S|psi>|^2`` on the
    ``ortho-atomic`` (or ``projectors``) set, with the spin axis carried as in
    :class:`ProjectedDOS` (``nspin = 2`` for LSDA and for a noncollinear run
    without spin-orbit coupling, resolved along :attr:`spin_axis`). Nothing is
    integrated and nothing is symmetrised: a point of a path is read as it is.
    ``eigenvalues`` is ``(nk, nbnd)`` in Ry, one set of bands for a spinor run,
    ``(2, nk, nbnd)`` for LSDA.

    **A band's weights are not defined inside a degenerate multiplet** (rule
    D4): the eigensolver is free to rotate the states of a multiplet into each
    other, and the per-band ``|<phi|S|psi_n>|^2`` follows that rotation, as
    ``projwfc.x``'s per-band projections do. The sum over the members of the
    multiplet is what is invariant; a fat-band plot that colours each band of
    a degenerate pair separately shows the solver's choice.
    """

    kpoints: KPoints
    eigenvalues: np.ndarray
    weights: np.ndarray
    channels: tuple[AtomicChannel, ...]
    projectors: str = "ortho-atomic"
    fermi_energy: float | None = None
    spin_axis: str | None = None
    spin_axes: np.ndarray | None = None

    @property
    def nspin(self) -> int:
        return int(self.weights.shape[0])

    def select(self, atom=None, l=None, species=None, m=None, wfc=None, j=None,
               mj=None) -> np.ndarray:
        """``(nspin, nk, nbnd)``: the weights of the matching channels, summed.

        The constraints are :meth:`ProjectedDOS.select`'s.
        """
        if isinstance(l, str):
            l = L_LABELS.index(l.lower())
        picked = [
            c.index for c in self.channels
            if (atom is None or c.atom == atom) and (l is None or c.l == l)
            and (species is None or c.species == species)
            and (m is None or c.m == m) and (wfc is None or c.wfc == wfc)
            and (j is None or (c.j is not None and abs(c.j - j) < 1e-6))
            and (mj is None or (c.mj is not None and abs(c.mj - mj) < 1e-6))
        ]
        return self.weights[:, :, picked].sum(axis=2)


def run_band_projections(
    system: System,
    pseudos: tuple[Pseudopotential, ...],
    result,
    kpoints: KPoints,
    nbnd: int | None = None,
    conv_thr: float = 1.0e-6,
    projectors: str = "ortho-atomic",
    spin_axis=None,
    k_batch: int | None | str = "default",
    calculation=None,
    memory_check: str | None = None,
) -> BandProjections:
    """The orbital weights of the bands along a path, at the SCF's density.

    The bands are solved on ``kpoints`` as :func:`~defuqumat.workflows.bands.
    run_bands` solves them (the density, ``ns``, ``tau``, ``becsum`` and the
    field of ``result`` held fixed), and each state is projected on the atomic
    orbitals with no group average, since the star of a point of a path is not
    on the path. ``spin_axis`` is :func:`project_states`'. A path has no
    occupations, so ``"local"`` (the default of a spin spiral) takes each
    atom's axis from the Löwdin moment of the SCF's own states on the SCF's
    k-set; ``result`` must then carry its wavefunctions, and ``calculation``
    is the SCF's. ``memory_check`` is the check of the kept states before the
    solve (:func:`~defuqumat.workflows.nscf.fixed_density_states`).
    """
    from defuqumat.system.symmetry import require_no_spin_flip
    require_no_spin_flip(system, "run_band_projections")

    scf_calculation = calculation
    default = None
    axes = None
    if system.noncolin:
        if scf_calculation is None:
            scf_calculation = Calculation(system, pseudos, k_batch=k_batch)
        default = default_spin_axis(scf_calculation)
        if spin_axis is None:
            spin_axis = default
        if isinstance(spin_axis, str) and spin_axis == "local" and default is not None:
            axes, _ = local_axes(scf_calculation, result, projectors)

    from defuqumat.workflows.nscf import spiral_path_calculation

    moved = spiral_path_calculation(calculation, system, pseudos, kpoints, k_batch,
                                    result.density)
    if moved is not None:
        system, path, k_batch = moved.system, None, moved.k_batch
    else:
        moved, system, path, k_batch = threaded_calculation(calculation, system,
                                                            kpoints, k_batch)
    moved, system, eigenvalues, wavefunctions = fixed_density_states(
        system, pseudos, result.density, path, nbnd, conv_thr, k_batch,
        ns=getattr(result, "ns", None), tau=getattr(result, "tau", None),
        becsum=tuple(getattr(result, "becsum", ()) or ()),
        field=getattr(result, "magnetic_field", None),
        field_scale=getattr(result, "field_scale", None),
        calculation=moved, memory_check=memory_check,
    )
    eigenvalues = np.asarray(eigenvalues)
    channels = calculation_channels(moved)
    is_z = isinstance(spin_axis, str) and spin_axis == "z"
    if default is None or (is_z and axes is None):
        if default is None and spin_axis is not None and not is_z:
            raise ValueError(
                "spin_axis other than 'z' needs a noncollinear run without "
                "spin-orbit coupling")
        weights = atomic_projections(moved, wavefunctions, kind=projectors,
                                     symmetrize=False)
        dummy = np.zeros(weights.shape[:2] + weights.shape[3:])
        channels, weights, _, _ = split_spin_columns(channels, weights, eigenvalues,
                                                     dummy)
        if default is not None:
            axes = np.tile([0.0, 0.0, 1.0], (system.structure.nat, 1))
    else:
        from dataclasses import replace

        components = atomic_projections(moved, wavefunctions, kind=projectors,
                                        symmetrize=False, components="spin")
        up = [c for c in channels if c.s_z > 0.0]
        channels = tuple(replace(c, index=i, s_z=None) for i, c in enumerate(up))
        given = None if axes is None else laboratory_to_turned(axes, moved)
        weights, axes, _ = resolve_spin_axis(
            components, channels, None, system.structure.nat, spin_axis,
            spiral=bool(moved.spiral), axes=given)
        axes = turned_to_laboratory(axes, moved)
    nspin_out = int(np.shape(weights)[0])
    bands = eigenvalues if eigenvalues.shape[0] == 2 else eigenvalues[0]
    return BandProjections(
        kpoints=moved.system.kpoints,
        eigenvalues=np.asarray(bands),
        weights=np.asarray(weights).reshape((nspin_out,) + np.shape(weights)[1:]),
        channels=tuple(channels),
        projectors=projectors,
        fermi_energy=getattr(result, "fermi_energy", None),
        spin_axis=(None if default is None else
                   spin_axis if isinstance(spin_axis, str) else "vector"),
        spin_axes=axes,
    )
