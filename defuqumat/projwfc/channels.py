"""What the ``natomwfc`` projection columns *are*: atom, shell, ``l`` and ``m``.

``PP/src/projections_mod.f90``'s ``fill_nlmchi``. The projection itself is a
matrix of numbers; everything a reader wants from a projected density of states
-- "the ``d`` weight on iron 2", the file name ``pdos_atm#1(Si)_wfc#2(p)``, the
``pz``/``px``/``py`` columns of a Löwdin charge -- comes from this label table
instead, and it has to agree channel for channel with the order
:func:`defuqumat.pseudo.atomic.atomic_wavefunctions` builds its columns in.

Two things are inherited from that function rather than decided here, and both
are QE's:

* **an orbital with negative occupation is skipped**, so a dataset's
  ``natomwfc`` is not its number of ``PP_CHI`` entries;
* the ``m`` ordering inside a shell is ``ylmr2``'s, which for ``l = 1`` is
  ``(z, x, y)`` and not ``(x, y, z)``. ``print_lowdin``'s labels say so and this
  module repeats them, because a table headed ``px`` that holds ``pz`` is wrong
  in a way no total ever shows.

The ``wfc #`` a file name carries is the orbital's index in the pseudopotential
file counting from one **including the skipped ones** -- ``fill_nlmchi`` uses
its loop variable, not a counter of what it kept.
"""

from __future__ import annotations

from dataclasses import dataclass

from defuqumat.pseudo.spinorbit import spinor
from defuqumat.pseudo.upf import Pseudopotential
from defuqumat.system.structure import Structure

__all__ = [
    "AtomicChannel",
    "projection_channels",
    "averaged_spinor_channels",
    "L_LABELS",
    "M_LABELS",
    "channel_table",
]

#: ``print_lowdin``'s ``l_label``.
L_LABELS = ("s", "p", "d", "f")

#: ``print_lowdin``'s ``lm_label_global_frame``: the name of each ``m`` within a
#: shell, in ``ylmr2``'s order. The ``l = 0`` row is empty in the Fortran (a
#: single ``s`` needs no suffix) and is spelled out here.
M_LABELS = (
    ("",),
    ("z", "x", "y"),
    ("z2", "xz", "yz", "x2-y2", "xy"),
    ("z3", "xz2", "yz2", "zx2-zy2", "xyz", "x3-3xy2", "3yx2-y3"),
)


@dataclass(frozen=True)
class AtomicChannel:
    """One column of the projection: ``nlmchi(nwfc)``, spelled out.

    ``atom`` and ``m`` are 0-based here, where the Fortran counts from one;
    :attr:`wfc` is left 1-based because it is what appears in a file name.
    """

    index: int  # position among the natomwfc columns
    atom: int  # 0-based atom index
    species: str  # the ATOMIC_SPECIES label, which is not always the element
    wfc: int  # QE's nlmchi%n: the orbital's 1-based index in the UPF file
    l: int
    m: int  # 0-based within the shell, in ylmr2's order
    label: str = ""  # the UPF's own els, e.g. "3S"
    #: ``nlmchi%jj``: the total angular momentum, on a spinor column of a
    #: fully-relativistic dataset. ``None`` on every scalar column.
    j: float | None = None
    #: ``compute_mj``: the projection of ``j``. ``None`` unless ``j`` is set.
    mj: float | None = None
    #: ``+-1/2``: which spin the column carries, on a noncollinear run
    #: *without* spin-orbit coupling, where the two are still good labels.
    s_z: float | None = None

    @property
    def l_label(self) -> str:
        return L_LABELS[self.l]

    @property
    def spinor(self) -> bool:
        """Whether this column is one component of a two-component orbital."""
        return self.j is not None or self.s_z is not None

    @property
    def m_label(self) -> str:
        """``"pz"``, ``"dxy"``, ``"s"`` -- what ``print_lowdin`` prints.

        A ``j``-resolved column has no such name: it is a combination of every
        ``m`` of the shell, so it is labelled ``p_j1.5 m_j=-0.5`` instead. A
        noncollinear column without spin-orbit coupling keeps the harmonic's
        name and gains an arrow.
        """
        if self.j is not None:
            return f"{L_LABELS[self.l]}_j{self.j:.1f} m_j={self.mj:+.1f}"
        name = f"{L_LABELS[self.l]}{M_LABELS[self.l][self.m]}"
        if self.s_z is not None:
            return name + ("(up)" if self.s_z > 0 else "(dn)")
        return name

    @property
    def shell(self) -> str:
        """``"Si 1 3S"``-ish: the atom and shell this column belongs to.

        A ``j``-resolved column carries ``j`` in its shell name, because
        ``partialdos_nc`` writes one file per ``(atom, wfc, l, j)`` -- the two
        ``j`` of a shell are different files, named ``..._wfc#n(p_j0.5)``.
        """
        name = f"{self.species}{self.atom + 1} {self.label or self.l_label}"
        return f"{name} j={self.j:.1f}" if self.j is not None else name

    def __str__(self) -> str:
        return f"#{self.index + 1} {self.species}{self.atom + 1} {self.m_label}"


def _compute_mj(j: float, l: int, m: int) -> float:
    """``compute_mj``: the ``m_j`` of the ``m``-th spin-angle function."""
    if abs(j - l - 0.5) < 1.0e-4:
        return m + 0.5
    if abs(j - l + 0.5) < 1.0e-4:
        return m - 0.5
    raise ValueError(f"j = {j} is not compatible with l = {l}")


def projection_channels(
    pseudos: tuple[Pseudopotential, ...],
    structure: Structure,
    noncolin: bool = False,
    lspinorb: bool = False,
) -> tuple[AtomicChannel, ...]:
    """The label of every atomic-orbital column, in the order they are built.

    ``fill_nlmchi``. The three branches follow the Fortran's, and the order has
    to agree column for column with
    :func:`defuqumat.pseudo.atomic.spinor_orbital_blocks`, which builds the
    orbitals themselves -- a label table that disagrees with the basis is a
    projected density of states with the right total and the wrong decomposition.
    """
    if noncolin:
        return _spinor_projection_channels(pseudos, structure, lspinorb)
    channels: list[AtomicChannel] = []
    for atom, species in enumerate(structure.types):
        pseudo = pseudos[species]
        # Without lspinorb a j-resolved dataset here is the file's, handed in
        # past the average (verification of I123, finding 5): it would give
        # 2 (2l+1) labels per j shell where projwfc.x gives 2l+1. With lspinorb
        # this branch is the per-PP_CHI table of a spinor run's angular momenta
        # and anisotropy projection (angular_momentum.py, anisotropy.py), which
        # is built on the j-resolved shells on purpose.
        if not lspinorb:
            _refuse_a_j_resolved_dataset(pseudo)
        counters = [1, 2, 3, 4]  # fill_nlmchi's nn: the guessed principal number
        for orbital_index, orbital in enumerate(pseudo.orbitals, start=1):
            if orbital.occupation < 0.0:
                continue
            label = (orbital.label or "").strip()
            if not label or label.upper() == "XN":
                # The file did not name the shell; QE invents one from a per-l
                # counter, so a dataset with two s channels gets 1S and 2S.
                label = f"{counters[orbital.l]}{L_LABELS[orbital.l].upper()}"
                counters[orbital.l] += 1
            for m in range(2 * orbital.l + 1):
                channels.append(
                    AtomicChannel(
                        index=len(channels),
                        atom=atom,
                        species=structure.species[species].name,
                        wfc=orbital_index,
                        l=orbital.l,
                        m=m,
                        label=label,
                    )
                )
    return tuple(channels)


def channel_table(channels: tuple[AtomicChannel, ...]) -> str:
    """``print_proj``'s "Atomic states used for projection" block."""
    lines = ["Atomic states used for projection:"]
    lines += [
        f"     state #{channel.index + 1:4d}: atom {channel.atom + 1:3d} "
        f"({channel.species:<3}), wfc {channel.wfc:2d} "
        f"(l={channel.l} m={channel.m + 1:2d})"
        for channel in channels
    ]
    return "\n".join(lines)


def _refuse_a_j_resolved_dataset(pseudo) -> None:
    """Refuse the file's ``j``-resolved dataset in a run without ``lspinorb``."""
    if any(getattr(o, "j", None) is not None
           for o in pseudo.orbitals if o.occupation >= 0.0):
        raise NotImplementedError(
            "the projection was handed a fully-relativistic dataset as read "
            "from its file, in a run without lspinorb. Such a run uses the "
            "j-averaged dataset, as pw.x and projwfc.x do (average_pp): pass "
            "Calculation.pseudos, or defuqumat.pseudo.average."
            "datasets_for_run(system, pseudos), rather than the file's "
            "j-resolved one"
        )


def _spinor_projection_channels(
    pseudos: tuple[Pseudopotential, ...], structure: Structure, lspinorb: bool
) -> tuple[AtomicChannel, ...]:
    """``fill_nlmchi``'s ``noncolin`` branches.

    **The ``wfc`` number is not the same counter in the two spin-orbit
    branches**, and it reaches the reader through a file name. For a
    fully-relativistic dataset it is the orbital's index in the UPF file, so the
    two ``j`` of one shell share it; for a scalar dataset under ``lspinorb`` it
    counts the *synthesised* ``j`` shells, so they do not. That is ``n`` against
    ``n2`` in the Fortran and it is easy to miss.
    """
    channels: list[AtomicChannel] = []

    def emit(**kwargs) -> None:
        channels.append(AtomicChannel(index=len(channels), **kwargs))

    for atom, species in enumerate(structure.types):
        pseudo = pseudos[species]
        # The same refusal :func:`~defuqumat.pseudo.atomic.spinor_orbital_blocks`
        # makes, and it has to be made here too rather than left to the orbital
        # builder: the two are reached by *different* branches of
        # ``build_atomic_projectors``, so without it a relativistic dataset at
        # ``lspinorb = .false.`` gets ``2 (2l+1)`` labels per PP_CHI entry from
        # here and the j-averaged ``atomic_wfc_so_mag`` columns from there --
        # 22 labels against 12 columns on platinum. A run never hands it one:
        # ``Calculation.pseudos`` is the ``j``-averaged dataset there, as
        # ``projwfc.x``'s is (``read_file_new.f90:304`` calls ``average_pp``),
        # and the labels are then this branch's up/down ones (I123).
        if not lspinorb:
            _refuse_a_j_resolved_dataset(pseudo)
        counters = [1, 2, 3, 4]
        name = structure.species[species].name
        synthesised = 0  # fill_nlmchi's n2
        for orbital_index, orbital in enumerate(pseudo.orbitals, start=1):
            if orbital.occupation < 0.0:
                continue
            label = (orbital.label or "").strip()
            if not label or label.upper() == "XN":
                label = f"{counters[orbital.l]}{L_LABELS[orbital.l].upper()}"
                counters[orbital.l] += 1
            l = orbital.l
            common = dict(atom=atom, species=name, l=l, label=label)

            if not lspinorb:
                # ``atomic_wfc_nc``: every m up, then every m down.
                for spin, s_z in enumerate((0.5, -0.5)):
                    for m in range(2 * l + 1):
                        emit(wfc=orbital_index, m=m, s_z=s_z, **common)
                continue

            j_of_orbital = getattr(orbital, "j", None)
            if j_of_orbital is not None:
                shells = [(orbital_index, j_of_orbital)]
            else:
                shells = []
                for n1 in (l, l + 1):
                    j = n1 - 0.5
                    if j > 0.0:
                        synthesised += 1
                        shells.append((synthesised, j))

            for wfc, j in shells:
                ind = 0
                for m in range(-l - 1, l + 1):
                    if (abs(spinor(l, j, m, 0)) <= 1.0e-8
                            and abs(spinor(l, j, m, 1)) <= 1.0e-8):
                        continue
                    emit(wfc=wfc, m=ind, j=j, mj=_compute_mj(j, l, m), **common)
                    ind += 1
    return tuple(channels)


def averaged_spinor_channels(
    pseudos: tuple[Pseudopotential, ...], structure: Structure
) -> tuple[AtomicChannel, ...]:
    """The up/down labels of the ``j``-averaged spinor set, column for column.

    The set is ``atomic_wfc_so_mag``'s, the one DFT+U's ``wfcU`` is built on
    (:func:`defuqumat.hubbard.projectors._spinor_channels`): on a fully
    relativistic dataset the two ``j`` radial functions of each shell are
    averaged with ``(l + 1)/(2l + 1)`` and ``l/(2l + 1)`` and fill pure up and
    pure down spinors, every ``m`` up then every ``m`` down. A spin spiral is
    projected on it (P203), since its two spinor components sit on two spheres
    and a ``|l j m_j>`` column mixes them.

    **The table is read off** ``_spinor_channels`` **itself**, each entry's
    first start mapped back to its orbital, so there is one walk over the
    dataset and the labels cannot leave the columns. ``wfc`` counts the
    averaged shells of the atom from one (1, 2, 3, 4 for the dojo nickel:
    ``s``, ``p``, ``d``, ``s``), which is the index the same file gets after
    ``average_pp`` in a run without ``lspinorb``; the shell label follows
    ``fill_nlmchi``'s per-``l`` counter where the file names none. For a
    dataset with no ``j`` this is exactly the ``updown`` table of
    :func:`projection_channels`.
    """
    from defuqumat.hubbard.projectors import _spinor_channels

    entries = _spinor_channels(pseudos, structure)
    # Where each kept orbital starts among the scalar columns, in the order
    # ``_spinor_channels`` counts them (atom by atom, kept orbitals only),
    # with its 1-based index in the file.
    origin = {}
    start = 0
    for atom, species in enumerate(structure.types):
        for number, orbital in enumerate(pseudos[species].orbitals, start=1):
            if orbital.occupation < 0.0:
                continue
            origin[start] = (atom, species, orbital, number)
            start += 2 * orbital.l + 1
    channels: list[AtomicChannel] = []
    shells: dict[int, int] = {}
    counters: dict[int, list[int]] = {}
    for width, parts in entries:
        atom, species, orbital, number = origin[parts[0][0]]
        l = orbital.l
        if width != 2 * l + 1:
            raise AssertionError(f"a shell of width {width} for l = {l}")
        shells[atom] = shells.get(atom, 0) + 1
        relativistic = any(getattr(o, "j", None) is not None
                           for o in pseudos[species].orbitals)
        label = (orbital.label or "").strip()
        if not label or label.upper() == "XN":
            counter = counters.setdefault(atom, [1, 2, 3, 4])
            label = f"{counter[l]}{L_LABELS[l].upper()}"
            counter[l] += 1
        common = dict(atom=atom, species=structure.species[species].name,
                      wfc=shells[atom] if relativistic else number, l=l,
                      label=label)
        for s_z in (0.5, -0.5):
            for m in range(width):
                channels.append(AtomicChannel(index=len(channels), m=m,
                                              s_z=s_z, **common))
    return tuple(channels)
