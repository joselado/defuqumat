"""One energy mapping for spins and orbitals: a model fitted to the energies of many states.

``heisenberg_exchange`` and ``sublattice_exchange`` (:mod:`defuqumat.workflows.spiral`)
fit bilinear exchange to spirals, and the second one knows two sublattices only.
A magnet whose ions keep an orbital degeneracy needs more: collinear supercells,
spirals and their slopes ``dE/dq`` in one fit, bonds told apart by direction once
an orbital order breaks the site symmetry, terms beyond the bilinear one, and the
orbital itself as a variable. This module is that fit, and it runs no SCF: it
takes states and their energies (Stage 3 of ``plans/spin-orbital-model.md``).

**A state** is a supercell of the primitive cell with a unit vector per magnetic
atom (:class:`SupercellState`), or a flat spiral ``(q, phi_i)`` in the turning frame
of the spiral code (:class:`SpiralState`): atom ``i`` of cell ``R`` points at the
angle ``phi_i - 2 pi q . (R + tau_i)``, the convention of ``sublattice_exchange``.
Each atom may carry an orbital label, either the angle ``theta`` of a doublet of an
:class:`~defuqumat.hubbard.orbitals.OrbitalBasis` (``tau^z = cos theta``,
``tau^x = sin theta``, in the frame of that site) or an Ising label ``+-1``. Every
energy is taken **per primitive cell**: a supercell's energy is divided by its
number of cells, so the offset means the same for a supercell and a spiral.

**A term** is a complete set of seed functions on one representative bond
(:class:`BondTerm`): ``(e_i . e_j)^p`` times ``{cos n theta, sin n theta}`` at each
end, with the orders ``(n_i, n_j)`` stated, or on one site (:class:`SiteTerm`).
Each seed is summed over the star of the bond under a stated group,

    F(X) = (1 / |stab b|) sum_g f(g^-1 X restricted to b),

meaning that operation ``g`` takes the ordered bond ``(i, j, R)`` to the ordered
bond from ``g(i)`` to ``g(j)``, and the orbital at ``g(i)`` is pulled back to ``i``
by the inverse of the law of the site (``tau_i = W^T tau_{g(i)}``, with ``W`` the
``2 x 2`` turn of ``(tau^z, tau^x)`` that
:meth:`~defuqumat.hubbard.orbitals.OrbitalBasis.transform_tau` gives). An operation
that maps a bond onto its reverse therefore swaps the two arguments by
construction: the image of ``i`` is always the first argument. The stabiliser
count is that of the undirected bond, so a seed invariant under it is counted once
per pair, as ``sublattice_exchange`` counts. The sums of all seeds are then reduced
to independent invariants by their rank on random periodic states, and the seeds
that vanish, or that are combinations of earlier ones, are named.

**The sign.** Every term enters as ``E = E_0 - sum_k c_k I_k``, with ``I_k`` the sum
of a seed over its star. So the coefficient of ``(e_i . e_j)`` is the ``J`` of
``sublattice_exchange`` (ferromagnetic positive, each pair once, unit vectors), the
coefficient of ``(e_i . e_j)^2`` is a biquadratic ``B`` with the same sign, and an
orbital coefficient ``K`` lowers the energy of a positive product.

**An Ising label** is accepted as symmetric only when its two orbital states are
related by an operation of the site. With an ``OrbitalBasis`` and the two angles
of each site, the code reads which operations exchange the labels; without them,
the labels are scalars that every operation of the stated group keeps (with
``ising=True`` and no ``symmetries=`` that is the whole crystal group, and the
model says so). When no operation of a site exchanges its labels, every term odd
in them is allowed: the fit carries a single-ion term ``h`` per orbit and
``(e_i . e_j)^p (sigma_i + sigma_j)`` beside each ``sigma_i sigma_j`` bond term, and
says that it needs the state with both labels reversed. Without that state the
four states of the published form (ferro and antiferro in spins and in orbitals)
give ``E(++) - E(+-)`` as a sum of the orbital exchange, ``h`` and the odd bond
term, and the rank guard below names them.

**What comes out** (:func:`energy_mapping`): the parameters with their errors, the
residual of each state, the prediction of each state from a fit without it, and
the condition number of the column-normalised design matrix. A design without
full rank is refused, and the refusal names the terms that the states cannot
separate: a column below ``1e-10`` of the largest column norm is named zero on
every state (a star sum that symmetry cancels is a residue, not an exact zero),
and the other relations are written in the reduced row-echelon form of the null
space, so the same relation comes out for every set of states. :func:`suggest_states` lists collinear supercell patterns up to a size
and picks them greedily for the determinant of the design matrix.

Only the real orbital order ``theta`` enters: a ``tau^y`` label has no term here and
is refused. The spin terms are isotropic (no spin-orbit coupling), so time
reversal and spin flips of the group do not act on them. There is no ``pw.x`` or
Elk counterpart. This is host-side NumPy and enters no compiled path.
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "BondTerm",
    "Invariant",
    "MappingFit",
    "MappingModel",
    "MappingRankError",
    "SiteTerm",
    "SpiralState",
    "Suggestion",
    "SupercellState",
    "energy_mapping",
    "hermite_supercells",
    "suggest_states",
    "supercell_cells",
]

#: The tolerance of locating the image of an atom, in crystal coordinates.
_LOCATE = 1e-5
#: A summed seed whose norm on the random states is below this fraction of the
#: norm of the seed on its representative bond vanishes under the group.
_VANISH = 1e-9
#: A summed seed whose part outside the span of the earlier ones is below this
#: fraction of its norm is a combination of them.
_DEPENDENT = 1e-7
#: A singular value of the column-normalised design matrix below this fraction
#: of the largest one is a direction the states do not fix.
_RANK = 1e-9
#: A column of the design matrix whose norm is below this fraction of the
#: largest column norm is zero on the states. A star sum that symmetry cancels is
#: a residue of round-off, not an exact zero, and must not be scaled up to unit
#: norm (the offset column is always present, so the largest norm is a sound
#: scale).
_DEAD = 1e-10
#: Two orbital angles closer than this (radians, modulo 2 pi) are the same.
_ANGLE = 1e-6


class MappingRankError(ValueError):
    """The states do not separate some terms; the message names them."""


# ----------------------------------------------------------------------------
# terms


@dataclass(frozen=True)
class BondTerm:
    """The seeds of one degree on a representative bond.

    ``bond = (i, j, R)``: from atom ``i`` of the home cell to atom ``j`` of the cell
    ``R`` (crystal coordinates, integers). ``spin`` is the power ``p`` of
    ``e_i . e_j``. ``orbital = (n_i, n_j)`` are the orders of the orbital factors at
    the two ends: order 0 is the constant, order ``n`` the pair
    ``{cos n theta, sin n theta}`` (with an Ising label only order 1, ``sigma``).
    The seeds are every product, so ``BondTerm(b, 0, (1, 1))`` has the four
    bilinear products of ``tau_i`` and ``tau_j``. ``spin = 0`` with ``(0, 0)`` is the
    offset and is refused.
    """

    bond: tuple
    spin: int = 1
    orbital: tuple = (0, 0)

    def __post_init__(self):
        i, j, lattice = self.bond
        values = [float(x) for x in np.asarray(lattice, dtype=float).reshape(3)]
        lattice = tuple(int(x) if float(x).is_integer() else x for x in values)
        object.__setattr__(self, "bond", (int(i), int(j), lattice))
        object.__setattr__(self, "orbital", tuple(int(n) for n in self.orbital))


@dataclass(frozen=True)
class SiteTerm:
    """The single-ion seeds ``{cos n theta, sin n theta}`` of order ``orbital`` at ``atom``."""

    atom: int
    orbital: int = 1


@dataclass(frozen=True)
class Invariant:
    """One independent column of the model: the star sum of the seed ``seed`` of ``term``.

    ``bonds`` is the star, one canonical ``(i, j, R)`` per undirected bond in a
    cell, or the sites of the orbit for a :class:`SiteTerm`.
    """

    name: str
    term: object
    seed: tuple
    bonds: tuple


# ----------------------------------------------------------------------------
# states


def supercell_cells(supercell) -> np.ndarray:
    """``(ncell, 3)`` the primitive cells of a supercell, in a fixed order.

    ``supercell`` is an integer ``3 x 3`` matrix ``M`` whose rows are the supercell
    vectors in units of the primitive ones, ``A_s = M A``. The cells are the
    integer ``T`` with ``T M^-1`` in ``[0, 1)^3``, sorted lexicographically.
    """
    m = _integer_matrix(supercell)
    det = int(round(abs(np.linalg.det(m))))
    if det == 0:
        raise ValueError("supercell: the matrix is singular")
    inverse = np.linalg.inv(m)
    corners = np.array(list(itertools.product((0, 1), repeat=3))) @ m
    low, high = corners.min(axis=0), corners.max(axis=0)
    cells = []
    for t in itertools.product(*(range(int(a), int(b) + 1) for a, b in zip(low, high))):
        f = np.asarray(t, dtype=float) @ inverse
        if np.all(f > -1e-9) and np.all(f < 1 - 1e-9):
            cells.append(t)
    cells = np.array(sorted(cells), dtype=int)
    if len(cells) != det:
        raise ValueError(f"supercell: found {len(cells)} cells for a determinant of {det}")
    return cells


def _integer_matrix(matrix) -> np.ndarray:
    m = np.asarray(matrix, dtype=float).reshape(3, 3)
    integer = np.rint(m).astype(int)
    if np.abs(m - integer).max() > 1e-8:
        raise ValueError("supercell: the matrix must be integer")
    return integer


def _orbital_labels(values, shape, what):
    """Real orbital labels of the given shape, ``nan`` where an atom has none."""
    if values is None:
        return None
    raw = np.asarray(values, dtype=object)
    flat = [np.nan if v is None else v for v in raw.reshape(-1)]
    if any(isinstance(v, complex) or np.iscomplexobj(v) for v in flat):
        raise ValueError(
            f"{what}: a complex orbital label is refused. The model has the real "
            "orbital order theta only, and a tau^y label has no term in it")
    out = np.asarray(flat, dtype=float).reshape(shape)
    return out


@dataclass(frozen=True, eq=False)
class SupercellState:
    """A supercell of the primitive cell with a unit vector per magnetic atom.

    ``supercell`` is the integer matrix ``M`` (rows are the supercell vectors in
    units of the primitive ones). ``moments[c, k]`` is the vector of the ``k``-th
    magnetic atom of the model in cell ``cells[c]`` (default
    :func:`supercell_cells`); it is normalised, since the lengths are inside the
    couplings. ``orbitals[c, k]`` is the label there, an angle in radians or
    ``+-1``, ``nan`` or ``None`` for an atom without one. ``energy`` is the energy
    of the **whole supercell** in Ry; the fit divides it by the number of cells.
    """

    supercell: np.ndarray
    moments: np.ndarray
    orbitals: np.ndarray | None = None
    energy: float | None = None
    cells: np.ndarray | None = None
    name: str = ""

    def __post_init__(self):
        m = _integer_matrix(self.supercell)
        cells = supercell_cells(m) if self.cells is None else np.asarray(self.cells, dtype=int)
        if self.cells is not None:
            if sorted(map(tuple, cells)) != sorted(map(tuple, supercell_cells(m))):
                raise ValueError("SupercellState: cells are not the cells of the supercell")
        moments = np.asarray(self.moments, dtype=float)
        if moments.ndim != 3 or moments.shape[0] != len(cells) or moments.shape[2] != 3:
            raise ValueError(f"SupercellState: moments must be (ncell={len(cells)}, nmag, 3), "
                             f"not {moments.shape}")
        norms = np.linalg.norm(moments, axis=-1)
        if np.any(norms < 1e-12):
            raise ValueError("SupercellState: a moment is zero, so it has no direction")
        object.__setattr__(self, "supercell", m)
        object.__setattr__(self, "cells", cells)
        object.__setattr__(self, "moments", moments / norms[..., None])
        object.__setattr__(self, "orbitals", _orbital_labels(
            self.orbitals, moments.shape[:2], "SupercellState"))
        if self.energy is not None:
            object.__setattr__(self, "energy", float(self.energy))

    @classmethod
    def collinear(cls, supercell, signs, orbitals=None, energy=None, name="") -> "SupercellState":
        """A collinear state: ``signs[c, k] = +-1`` along ``z``."""
        s = np.asarray(signs, dtype=float)
        moments = np.zeros(s.shape + (3,))
        moments[..., 2] = s
        return cls(supercell, moments, orbitals=orbitals, energy=energy, name=name)

    @property
    def ncell(self) -> int:
        return len(self.cells)


@dataclass(frozen=True, eq=False)
class SpiralState:
    """A flat spiral in the turning frame of the spiral code.

    ``q`` in units of the reciprocal lattice vectors, as ``SpiralScan`` keeps it.
    ``phases[k]`` is the angle of the ``k``-th magnetic atom in the frame that turns
    with ``q`` (what ``SCFResult.site_moments`` gives), so atom ``i`` of cell ``R``
    points at ``phi_i - 2 pi q . (R + tau_i)`` in a plane. ``orbitals[k]`` is its
    label, the same in every cell. ``energy`` is per primitive cell in Ry, and
    ``slopes`` is ``dE/dq`` in lattice coordinates (Ry), as
    :class:`~defuqumat.forces.spiral.SpiralGradient` gives it, at fixed phases.
    """

    q: np.ndarray
    phases: np.ndarray
    orbitals: np.ndarray | None = None
    energy: float | None = None
    slopes: np.ndarray | None = None
    name: str = ""

    def __post_init__(self):
        object.__setattr__(self, "q", np.asarray(self.q, dtype=float).reshape(3))
        phases = np.asarray(self.phases, dtype=float).reshape(-1)
        object.__setattr__(self, "phases", phases)
        object.__setattr__(self, "orbitals", _orbital_labels(
            self.orbitals, phases.shape, "SpiralState"))
        if self.slopes is not None:
            object.__setattr__(self, "slopes", np.asarray(self.slopes, dtype=float).reshape(3))
        if self.energy is not None:
            object.__setattr__(self, "energy", float(self.energy))

    @property
    def ncell(self) -> int:
        return 1


# ----------------------------------------------------------------------------
# the pull-back of an orbital


def _turn_matrix(basis, s: int, atom: int, doublet: int) -> np.ndarray:
    """``W`` with ``(tau^z, tau^x)`` at ``g(atom)`` equal to ``W (tau^z, tau^x)`` at ``atom``."""
    w = np.zeros((2, 2))
    for column, tau in enumerate(((0.0, 0.0, 1.0), (1.0, 0.0, 0.0))):
        tx, _, tz = basis.transform_tau(np.asarray(tau), s, atom, doublet)
        w[:, column] = (tz, tx)
    return w


def _pullback_matrix(w: np.ndarray) -> np.ndarray:
    """The pull-back of ``(tau^z, tau^x)`` from ``g(i)`` to ``i``: ``W^-1 = W^T``.

    A module function so that a test can replace it with the wrong direction and
    see the fit fail.
    """
    return w.T


def _end_pullbacks(pull, i: int, j: int) -> dict:
    """``pa`` and ``pb``: the pull-backs of the two ends of the ordered bond ``(i, j)``.

    The label at ``g(i)`` is pulled back with the matrix of ``i``, and that at
    ``g(j)`` with the matrix of ``j``. A module function so that a test can
    exchange them and see the invariance of a row break.
    """
    return dict(pa=pull.get(i), pb=pull.get(j))


def _angle_close(a: float, b: float) -> bool:
    return abs((a - b + np.pi) % (2 * np.pi) - np.pi) < _ANGLE


# ----------------------------------------------------------------------------
# the model


class MappingModel:
    """The invariants of a set of terms under a group, ready to make design rows.

    Args:
        cell, structure: the primitive crystal.
        magnetic: the atoms that carry a unit vector, in the order the states use.
        terms: :class:`BondTerm` and :class:`SiteTerm` objects, in the order their
            invariants are kept (an earlier seed wins over a later one it equals).
        symmetries: the group of the stars; by default the group of ``basis``
            when one is given, else the crystal's own
            (:func:`~defuqumat.system.symmetry.find_symmetries`). Pass a subgroup
            (for example the group that keeps an orbital order) to split the stars.
            With a ``basis``, every operation must be one of the basis.
        basis: an :class:`~defuqumat.hubbard.orbitals.OrbitalBasis`, needed for
            orbital angles and for Ising labels that are to be checked.
        doublet: the multiplet index of the doublet in ``basis``, one ``int`` or
            ``{atom: int}``.
        ising: ``None`` (angles, or no orbitals), ``True`` (Ising labels with no
            stated relation: scalars that move with their site), or
            ``{atom: (theta_plus, theta_minus)}`` for every orbital atom, with a
            ``basis``: the angles of the two labels in the frame of each site.

    ``invariants`` are the kept columns, ``vanishing`` names the seeds whose star
    sum is zero, ``dependent`` the seeds that equal a combination of earlier
    columns (with the combination), and ``notes`` what was added or restricted.
    """

    def __init__(self, cell, structure, magnetic, terms, *, symmetries=None, basis=None,
                 doublet=None, ising=None, samples: int | None = None, seed: int = 7):
        self.cell = cell
        self.structure = structure
        self.positions = np.asarray(structure.positions_crystal(cell), dtype=float)
        self.types = np.asarray(structure.types)
        self.magnetic = tuple(int(a) for a in magnetic)
        if len(set(self.magnetic)) != len(self.magnetic):
            raise ValueError("MappingModel: an atom is listed twice in magnetic")
        self.slot = {a: k for k, a in enumerate(self.magnetic)}
        self.basis = basis
        self.notes = []
        terms = list(terms)
        for term in terms:
            if not isinstance(term, (BondTerm, SiteTerm)):
                raise TypeError(f"MappingModel: {term!r} is not a BondTerm or a SiteTerm")

        uses_orbitals = any(_orders(t) != (0, 0) for t in terms)
        if ising is None:
            self.mode = "angle" if basis is not None else None
        elif ising is True:
            self.mode = "ising"
            if basis is not None:
                raise ValueError("MappingModel: ising=True takes no basis; give the angles "
                                 "of the two labels, {atom: (theta_plus, theta_minus)}, "
                                 "to have the relation between them checked")
        else:
            if basis is None:
                raise ValueError("MappingModel: Ising angles need the OrbitalBasis "
                                 "whose frames they are written in")
            self.mode = "ising"
        if uses_orbitals and self.mode is None:
            raise ValueError("MappingModel: a term has an orbital factor, and the model "
                             "has no orbital labels: give basis= (angles) or ising=")
        if self.mode == "ising":
            for term in terms:
                if max(_orders(term)) > 1:
                    raise ValueError(f"MappingModel: {term} has an orbital order above 1, "
                                     "and an Ising label has only sigma (sigma^2 = 1)")

        self.orbital_atoms = tuple(sorted({a for t in terms for a in _orbital_ends(t)}))
        self.operations = self._group(symmetries)
        self.images = self._locate_all()
        # The orbital atoms and their orbits.
        orbit_atoms = set(self.orbital_atoms)
        for a in self.orbital_atoms:
            orbit_atoms |= {self.images[k][a][0] for k in range(len(self.operations))}
        self.orbital_atoms = tuple(sorted(orbit_atoms))
        for a in self.orbital_atoms:
            if a not in self.slot:
                raise ValueError(f"MappingModel: atom {a} carries an orbital and is not "
                                 "among the magnetic atoms")
        self._doublet = self._doublets(doublet)
        self.ising_angles = None if self.mode != "ising" or ising is True else {
            int(a): (float(p), float(m)) for a, (p, m) in ising.items()}
        self.pull = self._pullbacks()
        if self.mode == "ising":
            if ising is True and symmetries is None:
                self.notes.append(
                    "ising=True: the labels are taken as invariant under every one of the "
                    f"{len(self.operations)} operations of the crystal group, so bonds that "
                    "an orbital order makes different share one coupling. A bond-dependent "
                    "model needs symmetries= (the group that keeps the orbital pattern), "
                    "or the angles of the two labels with an OrbitalBasis")
                warnings.warn(self.notes[-1], stacklevel=2)
            terms = self._ising_single_ion(terms)
        self.terms = tuple(terms)
        self.seeds = self._seeds()
        self._reduce(samples, seed)

    # ------------------------------------------------------------------ group

    def _group(self, symmetries):
        """``[(rotation, translation, basis index or None)]``, the operations of the stars.

        Operations are matched by rotation and translation (the flags of time
        reversal and spin flip do not act on these terms), and the set must be a
        group (:func:`~defuqumat.system.symmetry.require_group`).
        """
        from defuqumat.system.symmetry import (find_operation, find_symmetries,
                                               operation_keys, require_group)

        def plain(key):
            return (key[0], key[1], 0, 0)

        if symmetries is None and self.basis is None:
            symmetries = find_symmetries(self.cell, self.structure)
        stated = [] if symmetries is None else [plain(k) for k in operation_keys(symmetries)]
        chosen, out = [], []
        if self.basis is not None:
            base = [plain(k) for k in self.basis.operation_keys]
            for key in (stated or base):
                s = find_operation(base, key)
                if s is None:
                    raise ValueError(
                        "MappingModel: an operation of the stated group is not an "
                        "operation of the OrbitalBasis, so its action on the orbitals is "
                        "not known")
                if find_operation(chosen, base[s]) is None:
                    chosen.append(base[s])
                    out.append((np.array(base[s][0], dtype=int),
                                np.array(base[s][1], dtype=float), s))
        else:
            for key in stated:
                if find_operation(chosen, key) is None:
                    chosen.append(key)
                    out.append((np.array(key[0], dtype=int), np.array(key[1], dtype=float),
                                None))
        try:
            require_group(chosen)
        except ValueError as error:
            raise ValueError(f"MappingModel: the stated operations: {error}") from None
        return out

    def _locate(self, point):
        difference = point[None, :] - self.positions
        shift = np.rint(difference)
        matches = np.flatnonzero(np.all(np.abs(difference - shift) < _LOCATE, axis=1))
        if matches.size != 1:
            raise ValueError("MappingModel: an operation of the group does not map the "
                             "crystal onto itself")
        return int(matches[0]), shift[matches[0]].astype(int)

    def _locate_all(self):
        """``images[k][atom] = (image atom, lattice shift)`` under operation ``k``."""
        images = []
        for rotation, translation, s in self.operations:
            row = {}
            for atom in range(len(self.positions)):
                a, shift = self._locate(self.positions[atom] @ rotation + translation)
                if self.types[a] != self.types[atom]:
                    raise ValueError("MappingModel: an operation maps an atom onto "
                                     "another species")
                row[atom] = (a, shift)
            for atom in self.magnetic:
                if row[atom][0] not in self.slot:
                    raise ValueError(
                        f"MappingModel: the group maps magnetic atom {atom} onto atom "
                        f"{row[atom][0]}, which is not magnetic; list it, or pass a "
                        "smaller group")
            if s is not None:
                for atom in self.basis.atoms:
                    if int(self.basis.mapping[s, atom]) != row[atom][0]:
                        raise ValueError("MappingModel: the image of an atom disagrees "
                                         "with the atom map of the OrbitalBasis")
            images.append(row)
        return images

    def _doublets(self, doublet):
        if self.mode != "angle" and not (self.mode == "ising" and self.basis is not None):
            return {}
        out = {}
        for a in self.orbital_atoms:
            if a not in self.basis.atoms:
                raise ValueError(f"MappingModel: atom {a} carries an orbital and is not "
                                 "an atom of the OrbitalBasis")
            if doublet is None:
                found = self.basis.doublets(a)
                if len(found) != 1:
                    raise ValueError(
                        f"MappingModel: atom {a} has {len(found)} doublets, so say which "
                        "one carries the label with doublet=")
                out[a] = found[0]
            else:
                out[a] = int(doublet[a] if isinstance(doublet, dict) else doublet)
            self.basis.doublet_vectors(a, out[a])         # refuses a non-doublet
        return out

    def _pullbacks(self):
        """``pull[k][atom]``: the pull-back of the label at ``g(atom)`` to ``atom``.

        A ``2 x 2`` matrix on ``(tau^z, tau^x)`` for angles, a sign for Ising
        labels. Operations that do not map the two Ising states of every site onto
        the two states of its image are dropped here, with a note.
        """
        nop = len(self.operations)
        if self.mode is None:
            return [{} for _ in range(nop)]
        if self.mode == "ising" and self.basis is None:
            return [{a: 1.0 for a in self.orbital_atoms} for _ in range(nop)]
        out = []
        for k, (_, _, s) in enumerate(self.operations):
            row = {}
            for a in self.orbital_atoms:
                w = _turn_matrix(self.basis, s, a, self._doublet[a])
                if self.mode == "angle":
                    row[a] = _pullback_matrix(w)
                    continue
                image = self.images[k][a][0]
                if a not in self.ising_angles or image not in self.ising_angles:
                    raise ValueError("MappingModel: the Ising angles must be given for "
                                     f"every orbital atom; atom {a} or {image} has none")
                moved = []
                for theta in self.ising_angles[a]:
                    tz, tx = w @ np.array([np.cos(theta), np.sin(theta)])
                    moved.append(np.arctan2(tx, tz))
                plus, minus = self.ising_angles[image]
                if _angle_close(moved[0], plus) and _angle_close(moved[1], minus):
                    row[a] = 1.0
                elif _angle_close(moved[0], minus) and _angle_close(moved[1], plus):
                    row[a] = -1.0
                else:
                    row = None
                    break
            out.append(row)
        if self.mode == "ising":
            keep = [k for k, row in enumerate(out) if row is not None]
            if len(keep) < nop:
                self.notes.append(
                    f"{nop - len(keep)} of {nop} operations send an Ising state to a "
                    "third orbital state, so the stars use the subgroup of "
                    f"{len(keep)} operations that keeps the two labels")
                warnings.warn(self.notes[-1], stacklevel=3)
                self.operations = [self.operations[k] for k in keep]
                self.images = [self.images[k] for k in keep]
                out = [out[k] for k in keep]
        return out

    def _ising_single_ion(self, terms):
        """The terms odd in the labels, on every orbit whose two labels no site operation relates.

        Without such an operation every term odd in ``sigma`` is allowed: the
        single-ion ``h sigma`` and, on every bond term with a ``sigma_i sigma_j``
        seed, the seeds ``(e_i . e_j)^p sigma_i`` and ``sigma_j``, meaning that the
        exchange of a ``(++)`` bond may differ from that of a ``(--)`` bond. They
        are added when absent, and named in ``ising_added``.
        """
        done, out, odd = set(), list(terms), set()
        for a in self.orbital_atoms:
            if a in done:
                continue
            orbit = {self.images[k][a][0] for k in range(len(self.operations))}
            done |= orbit
            related = any(self.images[k][a][0] == a and self.pull[k][a] < 0
                          for k in range(len(self.operations)))
            if related:
                continue
            reason = ("no relation between the two labels is stated"
                      if self.basis is None else
                      "no operation of the site exchanges its two labels")
            self.notes.append(
                f"Ising labels on atoms {sorted(orbit)}: {reason}, so the fit carries the "
                "terms odd in the labels: a single-ion term h, and (e_i.e_j)^p "
                "(sigma_i + sigma_j) beside every sigma_i sigma_j bond term (the "
                "exchange of a (++) bond and of a (--) bond may differ). It needs the "
                "state with both labels reversed; without it E(++) - E(+-) is a sum of "
                "the orbital exchange and h")
            warnings.warn(self.notes[-1], stacklevel=3)
            single = next((t for t in out if isinstance(t, SiteTerm) and t.atom in orbit
                           and t.orbital == 1), None)
            if single is None:
                single = SiteTerm(min(orbit), 1)
                out.insert(0, single)
            odd.add(single)
            for term in list(out):
                if not isinstance(term, BondTerm) or tuple(term.orbital) != (1, 1):
                    continue
                if int(term.bond[0]) not in orbit and int(term.bond[1]) not in orbit:
                    continue
                place = out.index(term) + 1
                for orders in ((1, 0), (0, 1)):
                    partner = BondTerm(term.bond, term.spin, orders)
                    if partner not in out:
                        out.insert(place, partner)
                        place += 1
                    odd.add(partner)
        self._odd = odd
        return out

    @property
    def ising_added(self) -> tuple:
        """The columns odd in unrelated Ising labels (``h`` and ``(e.e)^p sigma``)."""
        odd = getattr(self, "_odd", set())
        return tuple(inv.name for inv in self.invariants if inv.term in odd)

    # ------------------------------------------------------------------ seeds

    def _factors(self, order):
        if order == 0:
            return [("one", 0)]
        if self.mode == "ising":
            return [("sigma", 1)]
        return [("cos", order), ("sin", order)]

    def _seeds(self):
        seeds = []
        for index, term in enumerate(self.terms):
            if isinstance(term, BondTerm):
                i, j, lattice = term.bond
                i, j = int(i), int(j)
                lattice = np.asarray(lattice, dtype=float)
                integer = np.rint(lattice).astype(int)
                if np.abs(lattice - integer).max() > 1e-8:
                    raise ValueError(f"MappingModel: {term} has R = {lattice.tolist()}, "
                                     "which is not a lattice vector")
                if i not in self.slot or j not in self.slot:
                    raise ValueError(f"MappingModel: {term} touches an atom that is not "
                                     "magnetic")
                if i == j and not integer.any():
                    raise ValueError(f"MappingModel: {term} joins atom {i} to itself")
                p, (ni, nj) = int(term.spin), (int(term.orbital[0]), int(term.orbital[1]))
                if p < 0 or ni < 0 or nj < 0:
                    raise ValueError(f"MappingModel: {term} has a negative order")
                if p == 0 and ni == 0 and nj == 0:
                    raise ValueError(f"MappingModel: {term} is a constant, which is the "
                                     "offset")
                images, star = self._bond_images(i, j, integer)
                for fi in self._factors(ni):
                    for fj in self._factors(nj):
                        seeds.append(dict(term=index, kind="bond", spin=p, factors=(fi, fj),
                                          images=images, star=star,
                                          name=_seed_name(term, p, fi, fj)))
            else:
                atom, n = int(term.atom), int(term.orbital)
                if n < 1:
                    raise ValueError(f"MappingModel: {term} has no orbital factor")
                images, orbit = self._site_images(atom)
                for f in self._factors(n):
                    seeds.append(dict(term=index, kind="site", spin=0, factors=(f,),
                                      images=images, star=orbit,
                                      name=_seed_name(term, 0, f, None)))
        return seeds

    def _bond_images(self, i, j, lattice):
        """The ordered images of ``(i, j, R)``, home-translated, with weights and pull-backs."""
        reference = _canonical(i, j, lattice)
        raw = []
        for k in range(len(self.operations)):
            rotation, _, _ = self.operations[k]
            a, shift_a = self.images[k][i]
            b, shift_b = self.images[k][j]
            d = shift_b + lattice @ rotation - shift_a
            raw.append((k, a, b, tuple(int(x) for x in d)))
        stabiliser = sum(1 for _, a, b, d in raw if _canonical(a, b, d) == reference)
        weight = 1.0 / stabiliser
        images = [dict(a=a, b=b, d=np.array(d, dtype=float),
                       **_end_pullbacks(self.pull[k], i, j), weight=weight,
                       identity=_is_identity(self.operations[k]))
                  for k, a, b, d in raw]
        star = tuple(sorted({_canonical(a, b, d) for _, a, b, d in raw}))
        return images, star

    def _site_images(self, atom):
        raw = [(k, self.images[k][atom][0]) for k in range(len(self.operations))]
        stabiliser = sum(1 for _, a in raw if a == atom)
        images = [dict(a=a, pa=self.pull[k].get(atom), weight=1.0 / stabiliser,
                       identity=_is_identity(self.operations[k]))
                  for k, a in raw]
        return images, tuple(sorted({a for _, a in raw}))

    # ------------------------------------------------------------------ reduction

    def _reduce(self, samples, seed):
        """Keep the seeds whose star sums are independent, on random periodic states."""
        reach = np.zeros(3, dtype=int)
        for s in self.seeds:
            if s["kind"] == "bond":
                for image in s["images"]:
                    reach = np.maximum(reach, np.abs(image["d"]).astype(int))
        size = 2 * reach + 3
        nseed = len(self.seeds)
        count = samples if samples is not None else 3 * nseed + 16
        rng = np.random.default_rng(seed)
        torus = np.diag(size)
        ncell = int(np.prod(size))
        moments = rng.normal(size=(count, ncell, len(self.magnetic), 3))
        moments /= np.linalg.norm(moments, axis=-1, keepdims=True)
        if self.mode == "ising":
            labels = rng.choice([-1.0, 1.0], size=(count, ncell, len(self.magnetic)))
        else:
            labels = rng.uniform(0, 2 * np.pi, size=(count, ncell, len(self.magnetic)))
        prepared = _Periodic(torus, supercell_cells(torus), moments, labels, self)
        summed = np.stack([prepared.value(s) for s in self.seeds], axis=1)
        alone = np.stack([prepared.value(s, representative=True) for s in self.seeds], axis=1)

        kept_columns = [np.ones(count)]
        kept_names = ["offset"]
        invariants, vanishing, dependent = [], [], []
        for index, s in enumerate(self.seeds):
            column = summed[:, index]
            scale = np.linalg.norm(alone[:, index])
            if np.linalg.norm(column) <= _VANISH * max(scale, 1e-300):
                vanishing.append(s["name"])
                continue
            basis = np.stack(kept_columns, axis=1)
            coefficients, *_ = np.linalg.lstsq(basis, column, rcond=None)
            rest = column - basis @ coefficients
            if np.linalg.norm(rest) <= _DEPENDENT * np.linalg.norm(column):
                dependent.append((s["name"], _relation(coefficients, kept_names)))
                continue
            kept_columns.append(column)
            kept_names.append(s["name"])
            invariants.append((index, Invariant(name=s["name"], term=self.terms[s["term"]],
                                                seed=s["factors"], bonds=s["star"])))
        self._kept = [index for index, _ in invariants]
        self.invariants = tuple(inv for _, inv in invariants)
        self.vanishing = tuple(vanishing)
        self.dependent = tuple(dependent)
        self.notes = tuple(self.notes)

    # ------------------------------------------------------------------ rows

    @property
    def names(self) -> tuple:
        """``('offset', invariant names...)``, the columns of the design matrix."""
        return ("offset",) + tuple(inv.name for inv in self.invariants)

    def rows(self, state) -> tuple[np.ndarray, np.ndarray | None]:
        """``(row, slope_rows)`` of one state, per primitive cell.

        ``row`` is ``(1 + ninv,)`` with ``E = row . c``; ``slope_rows`` is
        ``(3, 1 + ninv)`` for a spiral (``dE/dq`` in lattice coordinates), ``None``
        for a supercell.
        """
        self._check_state(state)
        if isinstance(state, SpiralState):
            values, slopes = [], []
            for index in self._kept:
                v, g = _spiral_value(self.seeds[index], state, self)
                values.append(-v)
                slopes.append(-g)
            row = np.concatenate([[1.0], values])
            slope = np.concatenate([np.zeros((3, 1)), np.array(slopes).T.reshape(3, -1)],
                                   axis=1)
            return row, slope
        prepared = _Periodic(state.supercell, state.cells, state.moments[None],
                             None if state.orbitals is None else state.orbitals[None], self)
        values = [-prepared.value(self.seeds[index])[0] for index in self._kept]
        return np.concatenate([[1.0], values]), None

    def design(self, states) -> np.ndarray:
        """``(nstate, 1 + ninv)``: the energy rows of the states."""
        return np.array([self.rows(s)[0] for s in states])

    def _check_state(self, state):
        nmag = len(self.magnetic)
        if isinstance(state, SpiralState):
            if len(state.phases) != nmag:
                raise ValueError(f"a SpiralState has {len(state.phases)} phases and the "
                                 f"model {nmag} magnetic atoms")
            labels = state.orbitals
        elif isinstance(state, SupercellState):
            if state.moments.shape[1] != nmag:
                raise ValueError(f"a SupercellState has {state.moments.shape[1]} moments "
                                 f"per cell and the model {nmag} magnetic atoms")
            labels = state.orbitals
        else:
            raise TypeError(f"{state!r} is not a SupercellState or a SpiralState")
        if not self.orbital_atoms:
            return
        if labels is None:
            raise ValueError("the model has orbital terms, and a state has no orbital labels")
        columns = [self.slot[a] for a in self.orbital_atoms]
        values = np.asarray(labels)[..., columns]
        if not np.all(np.isfinite(values)):
            raise ValueError(f"a state has no orbital label on one of the atoms "
                             f"{list(self.orbital_atoms)}")
        if self.mode == "ising" and not np.all(np.isin(values, (-1.0, 1.0))):
            raise ValueError("an Ising label is +1 or -1")


def _orders(term) -> tuple:
    if isinstance(term, BondTerm):
        return (int(term.orbital[0]), int(term.orbital[1]))
    return (int(term.orbital), 0)


def _orbital_ends(term) -> list:
    if isinstance(term, BondTerm):
        out = []
        if int(term.orbital[0]):
            out.append(int(term.bond[0]))
        if int(term.orbital[1]):
            out.append(int(term.bond[1]))
        return out
    return [int(term.atom)] if int(term.orbital) else []


def _canonical(i, j, d) -> tuple:
    forward = (int(i), int(j), tuple(int(x) for x in d))
    backward = (int(j), int(i), tuple(-int(x) for x in d))
    return min(forward, backward)


def _is_identity(operation) -> bool:
    rotation, translation, _ = operation
    return bool(np.array_equal(rotation, np.eye(3, dtype=int))
                and np.allclose(np.mod(translation + 1e-9, 1.0), 1e-9, atol=1e-6))


def _factor_name(factor, end):
    kind, n = factor
    suffix = f"_{end}" if end else ""
    if kind == "one":
        return ""
    if kind == "sigma":
        return f"s{suffix}"
    angle = f"th{suffix}" if n == 1 else f"{n} th{suffix}"
    return f"{kind}({angle})"


def _seed_name(term, p, fi, fj) -> str:
    if isinstance(term, SiteTerm):
        return f"site {term.atom}: {_factor_name(fi, '')}"
    i, j, lattice = term.bond
    head = f"{int(i)}-{int(j)} R=({','.join(str(int(x)) for x in lattice)}):"
    parts = []
    if p == 1:
        parts.append("(e_i.e_j)")
    elif p > 1:
        parts.append(f"(e_i.e_j)^{p}")
    for f, end in ((fi, "i"), (fj, "j")):
        name = _factor_name(f, end)
        if name:
            parts.append(name)
    return head + " " + " ".join(parts)


def _relation(coefficients, names) -> str:
    terms = [f"{c:+.6g} [{n}]" for c, n in zip(coefficients, names) if abs(c) > 1e-9]
    return " ".join(terms) if terms else "0"


# ----------------------------------------------------------------------------
# evaluation


def _factor(factor, pull, label):
    """The value of one orbital factor at the pulled-back label (batched)."""
    kind, n = factor
    if kind == "one":
        return 1.0
    if kind == "sigma":
        return pull * label
    tz, tx = np.cos(label), np.sin(label)
    z = pull[0, 0] * tz + pull[0, 1] * tx + 1j * (pull[1, 0] * tz + pull[1, 1] * tx)
    power = z**n
    return power.real if kind == "cos" else power.imag


class _Periodic:
    """Supercell states of one geometry, batched: ``moments (B, ncell, nmag, 3)``."""

    def __init__(self, supercell, cells, moments, labels, model):
        self.m = np.asarray(supercell, dtype=int)
        self.inverse = np.linalg.inv(self.m)
        self.cells = np.asarray(cells, dtype=int)
        self.lookup = {tuple(c): n for n, c in enumerate(self.cells)}
        self.moments = np.asarray(moments, dtype=float)
        self.labels = None if labels is None else np.asarray(labels, dtype=float)
        self.model = model
        self._index = {}

    def index(self, d):
        """For every cell ``T``, the cell index of ``T + d`` reduced into the supercell."""
        key = tuple(int(x) for x in d)
        if key not in self._index:
            shifted = self.cells + np.array(key)
            reduced = shifted - np.floor(shifted @ self.inverse + 1e-9).astype(int) @ self.m
            self._index[key] = np.array([self.lookup[tuple(r)] for r in reduced])
        return self._index[key]

    def value(self, seed, representative=False):
        """``(B,)`` the star sum of a seed per primitive cell (or its identity image alone)."""
        model = self.model
        total = np.zeros(self.moments.shape[0])
        for image in seed["images"]:
            if representative and not image["identity"]:
                continue
            weight = 1.0 if representative else image["weight"]
            if seed["kind"] == "site":
                ka = model.slot[image["a"]]
                part = _factor(seed["factors"][0], image["pa"], self.labels[:, :, ka])
                total += weight * np.mean(np.broadcast_to(part, self.labels.shape[:2]), axis=1)
                continue
            ka, kb = model.slot[image["a"]], model.slot[image["b"]]
            other = self.index(image["d"])
            ea = self.moments[:, :, ka]
            eb = self.moments[:, other, kb]
            part = np.sum(ea * eb, axis=-1) ** seed["spin"]
            fi, fj = seed["factors"]
            if fi[0] != "one":
                part = part * _factor(fi, image["pa"], self.labels[:, :, ka])
            if fj[0] != "one":
                part = part * _factor(fj, image["pb"], self.labels[:, other, kb])
            total += weight * np.mean(part, axis=1)
        return total


def _spiral_value(seed, state, model):
    """The star sum of a seed on a flat spiral per primitive cell, and its ``d/dq``."""
    value, slope = 0.0, np.zeros(3)
    labels = state.orbitals
    for image in seed["images"]:
        ka = model.slot[image["a"]]
        if seed["kind"] == "site":
            value += image["weight"] * float(_factor(seed["factors"][0], image["pa"],
                                                     labels[ka]))
            continue
        kb = model.slot[image["b"]]
        separation = image["d"] + model.positions[image["b"]] - model.positions[image["a"]]
        delta = state.phases[kb] - state.phases[ka] - 2 * np.pi * state.q @ separation
        orbital = 1.0
        fi, fj = seed["factors"]
        if fi[0] != "one":
            orbital *= float(_factor(fi, image["pa"], labels[ka]))
        if fj[0] != "one":
            orbital *= float(_factor(fj, image["pb"], labels[kb]))
        p = seed["spin"]
        value += image["weight"] * orbital * np.cos(delta) ** p
        if p:
            slope += (image["weight"] * orbital * p * np.cos(delta) ** (p - 1)
                      * np.sin(delta) * 2 * np.pi * separation)
    return value, slope


# ----------------------------------------------------------------------------
# the fit


@dataclass(frozen=True, eq=False)
class MappingFit:
    """The fit of :func:`energy_mapping`.

    * ``names``, ``parameters``: ``offset`` (Ry per primitive cell) and one
      coefficient per invariant, for ``E = E_0 - sum_k c_k I_k``.
    * ``errors``: one standard error per parameter. From the stated
      ``energy_sigma`` when one was given, else from the residual; ``None`` when the
      states are as many as the parameters, since then the fit is exact and has no
      estimate of its own error.
    * ``energies``: the given energies per primitive cell; ``residuals`` the given
      minus the fitted, per state; ``slope_residuals`` the same for ``dE/dq`` (``None``
      for a state without slopes).
    * ``loo``: the energy of each state predicted by the fit without it (its
      energy and its slopes removed), ``nan`` where the other states do not fix the
      parameters; ``unpredictable`` lists those states by index.
    * ``condition``: the condition number of the weighted design matrix with each
      column scaled to unit norm, which does not depend on the units of a term.
    """

    names: tuple
    parameters: np.ndarray
    errors: np.ndarray | None
    energies: np.ndarray
    residuals: np.ndarray
    slope_residuals: tuple
    loo: np.ndarray
    unpredictable: tuple
    condition: float
    model: MappingModel
    notes: tuple = field(default_factory=tuple)

    def parameter(self, name: str) -> float:
        return float(self.parameters[self.names.index(name)])

    @property
    def loo_errors(self) -> np.ndarray:
        """``energies - loo``: how far each state is from the fit made without it."""
        return self.energies - self.loo


def _column_scale(matrix):
    """``(norms, dead)``: the column norms with the dead columns set to 1, and the mask."""
    norms = np.linalg.norm(matrix, axis=0)
    dead = norms <= _DEAD * max(float(norms.max()) if norms.size else 0.0, 1e-300)
    norms = np.where(dead, 1.0, norms)
    return norms, dead


def _reduced_null_space(matrix):
    """The null space of the live columns as rows in reduced row-echelon form.

    The singular vectors of a null space of dimension two or more are an
    arbitrary mixture, so a relation named from them changes from one set of
    states to the next. The reduced form has one pivot column per relation, with
    coefficient 1, and it is unique for a given subspace and column order.
    """
    _, values, vt = np.linalg.svd(matrix, full_matrices=True)
    full = np.zeros(matrix.shape[1])
    full[: len(values)] = values
    null = vt[full <= _RANK * max(values.max(), 1e-300)]
    rows = null.copy()
    pivot_row = 0
    for column in range(rows.shape[1]):
        if pivot_row == len(rows):
            break
        candidate = pivot_row + int(np.argmax(np.abs(rows[pivot_row:, column])))
        if abs(rows[candidate, column]) < 1e-8:
            continue
        rows[[pivot_row, candidate]] = rows[[candidate, pivot_row]]
        rows[pivot_row] /= rows[pivot_row, column]
        for other in range(len(rows)):
            if other != pivot_row:
                rows[other] -= rows[other, column] * rows[pivot_row]
        pivot_row += 1
    return rows


def _null_relations(matrix, names) -> list[str]:
    """The combinations of columns that vanish on every row.

    A column below ``_DEAD`` of the largest norm is named alone ("is zero on every
    state"). The others are scaled to unit norm, and each relation of the reduced
    null space is written in the raw columns, its pivot (the first column of the
    relation) with coefficient 1.
    """
    norms, dead = _column_scale(matrix)
    out = [f"[{names[k]}] is zero on every state" for k in np.flatnonzero(dead)]
    live = np.flatnonzero(~dead)
    if live.size == 0:
        return out
    scaled = matrix[:, live] / norms[live]
    for row in _reduced_null_space(scaled):
        vector = row / norms[live]                     # back to the raw columns
        first = np.flatnonzero(np.abs(row) > 1e-8)[0]
        vector = vector / vector[first]
        parts = [f"{c:+.4g} [{names[live[n]]}]" for n, c in enumerate(vector)
                 if abs(c) > 1e-6 * np.abs(vector).max()]
        out.append(" ".join(parts) + " = 0")
    return out


def _require_full_rank(matrix, names, hint="", triggers=()):
    """Refuse a design without full rank, naming the relations.

    ``hint`` is added when one of the column names ``triggers`` is in a relation.
    """
    relations = _null_relations(matrix, names)
    if relations:
        hint = hint if any(f"[{t}]" in r for t in triggers for r in relations) else ""
        message = ("the states do not separate these terms: on every state "
                   + "; ".join(relations))
        if matrix.shape[0] < matrix.shape[1]:
            message += (f". There are {matrix.shape[0]} rows for {matrix.shape[1]} "
                        "parameters")
        if hint:
            message += ". " + hint
        raise MappingRankError(message)


def _condition(matrix) -> float:
    norms, _ = _column_scale(matrix)
    values = np.linalg.svd(matrix / norms, compute_uv=False)
    return float(values.max() / values.min()) if values.min() > 0 else float("inf")


def energy_mapping(states, cell=None, structure=None, magnetic=None, terms=None, *,
                   model: MappingModel | None = None, symmetries=None, basis=None,
                   doublet=None, ising=None, energy_sigma: float | None = None,
                   slope_sigma: float | None = None) -> MappingFit:
    """Fit ``E = E_0 - sum_k c_k I_k`` to the energies (and slopes) of the states.

    Args:
        states: :class:`SupercellState` and :class:`SpiralState` objects, each with
            its ``energy`` (a supercell's whole energy, a spiral's per cell).
        cell, structure, magnetic, terms, symmetries, basis, doublet, ising: build
            the :class:`MappingModel`; or pass ``model`` to reuse one.
        energy_sigma: the error of one energy per primitive cell, in Ry. When
            given, the parameter errors come from it; otherwise from the residual.
        slope_sigma: the error of one component of ``dE/dq``; it weighs the slope
            rows against the energy rows. It defaults to ``energy_sigma``, and to 1
            (Ry per unit of ``q``, against 1 Ry for an energy) when neither is
            given. Given alone it is refused, since it says nothing without the
            error of an energy.

    Refused with :class:`MappingRankError` when the states do not fix every
    parameter; the message names the combination they cannot separate.
    """
    if model is None:
        if cell is None or structure is None or magnetic is None or terms is None:
            raise ValueError("energy_mapping: give model=, or cell, structure, magnetic "
                             "and terms")
        model = MappingModel(cell, structure, magnetic, terms, symmetries=symmetries,
                             basis=basis, doublet=doublet, ising=ising)
    states = list(states)
    if not states:
        raise ValueError("energy_mapping: no states")
    for n, state in enumerate(states):
        if state.energy is None:
            raise ValueError(f"energy_mapping: state {n} has no energy")
    if slope_sigma is not None and energy_sigma is None:
        raise ValueError("energy_mapping: slope_sigma weighs the slopes against the "
                         "energies, so it needs energy_sigma too")
    sigma_e = 1.0 if energy_sigma is None else float(energy_sigma)
    sigma_s = (sigma_e if slope_sigma is None else float(slope_sigma))

    rows, owners, energies, slope_targets = [], [], [], []
    for n, state in enumerate(states):
        row, slope = model.rows(state)
        energy = state.energy / state.ncell
        energies.append(energy)
        rows.append((row / sigma_e, energy / sigma_e))
        owners.append(n)
        has_slopes = isinstance(state, SpiralState) and state.slopes is not None
        slope_targets.append(slope if has_slopes else None)
        if has_slopes:
            for c in range(3):
                rows.append((slope[c] / sigma_s, state.slopes[c] / sigma_s))
                owners.append(n)
    a = np.array([r for r, _ in rows])
    y = np.array([t for _, t in rows])
    owners = np.array(owners)
    names = model.names
    triggers = tuple(name for name in model.ising_added)
    hint = ("The Ising labels carry a single-ion term and bond terms odd in the labels; "
            "add the state with both labels reversed")
    _require_full_rank(a, names, hint, triggers)
    parameters, *_ = np.linalg.lstsq(a, y, rcond=None)
    residual = y - a @ parameters
    inverse = np.linalg.inv(a.T @ a)
    dof = a.shape[0] - a.shape[1]
    if energy_sigma is not None:
        errors = np.sqrt(np.diag(inverse))
    elif dof > 0:
        errors = np.sqrt(np.diag(inverse) * float(residual @ residual) / dof)
    else:
        errors = None

    energies = np.array(energies)
    fitted = np.array([model.rows(s)[0] @ parameters for s in states])
    slope_residuals = tuple(
        None if (t is None or states[n].slopes is None) else states[n].slopes - t @ parameters
        for n, t in enumerate(slope_targets))
    loo = np.full(len(states), np.nan)
    unpredictable = []
    for n in range(len(states)):
        keep = owners != n
        sub = a[keep]
        if _null_relations(sub, names):
            unpredictable.append(n)
            continue
        solution, *_ = np.linalg.lstsq(sub, y[keep], rcond=None)
        loo[n] = model.rows(states[n])[0] @ solution
    return MappingFit(
        names=names, parameters=parameters, errors=errors, energies=energies,
        residuals=energies - fitted, slope_residuals=slope_residuals, loo=loo,
        unpredictable=tuple(unpredictable), condition=_condition(a), model=model,
        notes=tuple(model.notes))


# ----------------------------------------------------------------------------
# choosing the states


def hermite_supercells(n: int, axes=(0, 1, 2)) -> list[np.ndarray]:
    """Every supercell of ``n`` cells, as lower-triangular Hermite normal forms.

    ``H = [[a, 0, 0], [b, c, 0], [d, e, f]]`` with ``a c f = n``, ``0 <= b < c`` and
    ``0 <= d, e < f``: each sublattice of index ``n`` once. ``axes`` lists the
    lattice directions that may be multiplied; along the others the supercell
    keeps the primitive vector (a chain or a slab).
    """
    out = []
    frozen = [k for k in range(3) if k not in axes]
    for a in range(1, n + 1):
        if n % a:
            continue
        for c in range(1, n // a + 1):
            if (n // a) % c:
                continue
            f = n // (a * c)
            for b, d, e in itertools.product(range(c), range(f), range(f)):
                h = np.array([[a, 0, 0], [b, c, 0], [d, e, f]])
                if any(h[k, k] != 1 or np.any(np.delete(h[k], k)) or np.any(np.delete(h[:, k], k))
                       for k in frozen):
                    continue
                out.append(h)
    return out


@dataclass(frozen=True, eq=False)
class Suggestion:
    """The states :func:`suggest_states` picked, in the order it picked them.

    ``gains[n]`` is the increase of ``log det`` of the information matrix that
    state ``n`` brought. ``unreachable`` names the combinations of parameters that
    no candidate fixes (a biquadratic term on collinear states is one).
    ``condition`` is that of the picked rows (with ``existing``), in the reachable
    parameters, and ``candidates`` how many distinct rows were compared.
    """

    states: tuple
    gains: tuple
    unreachable: tuple
    condition: float
    candidates: int


def suggest_states(model: MappingModel, *, max_cells: int = 4, count: int | None = None,
                   existing=(), supercells=None, axes=(0, 1, 2), orbitals=None,
                   orbital_choices=None, max_candidates: int = 50000) -> Suggestion:
    """Collinear supercell states, picked greedily for the determinant of the design.

    The candidates are every collinear pattern (one spin fixed up) of every
    supercell from :func:`hermite_supercells` with up to ``max_cells`` cells along
    ``axes``, or of the matrices in ``supercells``. The orbital labels are
    ``orbitals`` (one per magnetic atom, the same in every cell) or every
    combination of ``orbital_choices`` on the orbital atoms of the supercell.
    Rows that are equal are kept once, the smaller cell first. The parameters
    that no candidate fixes are named in ``unreachable`` and left out of the
    determinant. Then, starting from ``existing`` (states whose rows are already
    in hand), each step takes the candidate that raises ``log det`` most (the
    first one on a tie, so the smaller cell). ``count`` defaults to the number of
    reachable parameters less the rank of ``existing``.
    """
    nmag = len(model.magnetic)
    if supercells is None:
        matrices = [h for n in range(1, max_cells + 1) for h in hermite_supercells(n, axes)]
    else:
        matrices = [_integer_matrix(m) for m in supercells]
    orbital_slots = [model.slot[a] for a in model.orbital_atoms]
    if orbital_slots and orbitals is None and orbital_choices is None:
        raise ValueError("suggest_states: the model has orbital terms; give orbitals= "
                         "or orbital_choices=")
    candidates = []
    for m in matrices:
        ncell = int(round(abs(np.linalg.det(m))))
        sites = ncell * nmag
        if orbital_choices is not None and orbital_slots:
            labels_list = []
            for combo in itertools.product(orbital_choices, repeat=ncell * len(orbital_slots)):
                labels = np.full((ncell, nmag), np.nan)
                labels[:, orbital_slots] = np.array(combo, dtype=float).reshape(ncell, -1)
                labels_list.append(labels)
        elif orbitals is not None:
            labels_list = [np.tile(np.asarray(orbitals, dtype=float), (ncell, 1))]
        else:
            labels_list = [None]
        total = 2 ** (sites - 1) * len(labels_list)
        if len(candidates) + total > max_candidates:
            raise ValueError(f"suggest_states: more than {max_candidates} candidates; "
                             "lower max_cells, restrict axes or pass supercells")
        for pattern in itertools.product((1.0, -1.0), repeat=sites - 1):
            signs = np.array((1.0,) + pattern).reshape(ncell, nmag)
            for labels in labels_list:
                candidates.append(SupercellState.collinear(m, signs, orbitals=labels))
    rows = model.design(candidates)
    unique, seen = [], set()
    for n, row in enumerate(rows):
        key = tuple(np.round(row, 9))
        if key not in seen:
            seen.add(key)
            unique.append(n)
    candidates = [candidates[n] for n in unique]
    rows = rows[unique]
    held = model.design(existing) if len(existing) else np.zeros((0, rows.shape[1]))

    every = np.vstack([held, rows])
    unreachable = tuple(_null_relations(every, model.names))
    norms, dead = _column_scale(every)
    every = np.where(dead, 0.0, every)
    rows = np.where(dead, 0.0, rows)
    held = np.where(dead, 0.0, held)
    _, values, vt = np.linalg.svd(every / norms, full_matrices=False)
    rank = int(np.sum(values > _RANK * values.max()))
    project = vt[:rank].T                                   # (ncol, rank)
    reduced = (rows / norms) @ project
    information = ((held / norms) @ project).T @ ((held / norms) @ project)
    ridge = 1e-8 * max(np.trace(reduced.T @ reduced) / max(len(reduced), 1), 1e-300)
    information = information + ridge * np.eye(rank)
    have = int(np.linalg.matrix_rank(information - ridge * np.eye(rank),
                                     tol=_RANK * max(1.0, float(np.abs(information).max()))))
    wanted = rank - have if count is None else int(count)
    picked, gains, available = [], [], list(range(len(candidates)))
    for _ in range(min(wanted, len(available))):
        inverse = np.linalg.inv(information)
        scores = np.array([np.log1p(reduced[n] @ inverse @ reduced[n]) for n in available])
        best = int(np.flatnonzero(scores >= scores.max() - 1e-9 * max(1.0, scores.max()))[0])
        n = available.pop(best)
        picked.append(n)
        gains.append(float(scores[best]))
        information = information + np.outer(reduced[n], reduced[n])
    chosen = np.vstack([held, rows[picked]]) / norms @ project if picked else held
    condition = _condition(chosen) if len(chosen) >= rank and rank else float("inf")
    return Suggestion(states=tuple(candidates[n] for n in picked), gains=tuple(gains),
                      unreachable=unreachable, condition=condition,
                      candidates=len(candidates))
