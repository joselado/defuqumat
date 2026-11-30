"""The local orbitals of a correlated site, and the orbital order read in them.

An ion whose shell keeps an orbital degeneracy has a second degree of freedom
beside its spin: which orbital of a degenerate multiplet holds the electron.
For a doublet ``{|a>, |b>}`` of real orbitals that is a pseudospin
``tau = Tr(rho sigma)``, with ``rho`` the density matrix of the doublet.
``(tau^z, tau^x)`` is a real orbital order, an angle ``theta`` on a circle, and
``tau^y`` is a complex orbital, which carries an orbital moment. This module
fixes the multiplets and the two vectors of each doublet from the symmetry of
the site (:class:`OrbitalBasis`), reads ``tau`` from an occupation matrix
(:func:`orbital_order`), builds a seed along a pseudospin (:func:`doublet_seed`)
and finds the operations of the group that keep a seed
(:func:`seed_operations`).

**Every convention is the one read against the source in**
``notes/spin-orbital/stage1/CONVENTIONS.md``, section "The specification" (S1
to S9), and the numbers it measured are this module's tests
(``tests/unit/test_orbital_basis.py``). The points a reader needs:

* Vectors are real, on :func:`~defuqumat.pseudo.harmonics.real_spherical_harmonics`,
  whose ``l = 2`` order is ``(d_z2, -d_xz, -d_yz, d_x2-y2, d_xy)``: the two
  members of the ``m = 1`` pair carry a minus sign against the Cartesian
  functions.
* The packed ``ns`` is ``rho^T`` (:func:`~defuqumat.hubbard.occupations.occupation_matrix`
  puts the conjugated projection on the first index). With ``N = B^T n B`` the
  ``2 x 2`` block of a doublet in that layout, ``tau^z = N00 - N11``,
  ``tau^x = 2 Re N01`` and ``tau^y = +2 Im N01``. A collinear ``ns`` is real, so
  ``tau^y`` is exactly zero there and is set, not computed.
* The group is the parent group of the structure, ``system.symmetry_group(parent=True)``
  (S1), never the group in force of a ``nosym`` or a seeded run. A reference
  taken from such a run is averaged over it.
* The multiplets come from the characters of the site's own ``D`` matrices by
  the symmetrised class sums (S2), never from clusters of eigenvalues of an
  occupation matrix: a majority block close to the identity would read as one
  fivefold multiplet. The package has no character table, and needs none.
* A repeated representation is split by one named real symmetric reference
  ``X``, the same for both spins (S3), and the split is refused when two
  neighbouring copies are closer than ``gap``. Only the projector on each
  eigenspace of ``X`` is used, never the vectors ``eigh`` returns inside it
  (rule D4).
* Inside a doublet the first vector ``a`` is the ``+1`` eigenvector of a named
  reflection ``sigma`` of the site, and the second is built from it with a named
  rotation ``g0`` (S4): ``b = (D a - (a . D a) a) / norm``, ``D = D_g0``. So
  ``g0`` turns every doublet of the site by a positive angle, the sign of ``a``
  drops out of ``tau``, and the sense of the pair does not flip with a mixing of
  ``1e-5`` in the reference (it did under the rule of the first plan).
* ``O_g = B_{g(i)}^T D_g B_i`` for every operation and site (S5). Under ``g``,
  ``theta`` goes to ``theta + 2 alpha`` (``det O = +1``) or to
  ``2 alpha - theta`` (``det O = -1``), with ``alpha = atan2(O10, O00)``, and
  ``tau^y`` to ``det(O) (-1)^t_rev tau^y`` (S7): a mirror with time reversal
  keeps ``tau^y``.

There is no ``pw.x`` or Elk counterpart. This is a diagnostic: everything is
NumPy on the host, and nothing here enters a compiled or differentiated path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import sqrt

import warnings

import numpy as np

from defuqumat.system.symmetry import (
    find_operation,
    operation_keys,
    require_group,
)

__all__ = [
    "ChannelOrder",
    "broken_symmetry",
    "Multiplet",
    "OrbitalBasis",
    "SiteFrame",
    "complete_orbitals",
    "doublet_seed",
    "ns_channel_blocks",
    "ns_distances",
    "orbital_order",
    "seed_operations",
    "seed_residual",
]

#: Two copies of one representation whose reference eigenvalues are closer than
#: this, in the units of the reference (electrons for an occupation matrix), are
#: refused rather than split (S3).
DEFAULT_GAP = 1e-3

#: ``theta`` is reported only when ``sqrt(tau_x^2 + tau_z^2)`` is above this
#: (S6); below it the result carries the three components and no angle.
THETA_THRESHOLD = 1e-3

#: Relative tolerance of the degeneracies that symmetry forces: the class-sum
#: eigenvalues of one isotypic part, and the ``d`` equal eigenvalues of the
#: reference inside one copy (S3).
_DEGENERATE = 1e-8

#: The tolerance of the axis and angle keys of the naming rule (S4).
_KEY = 1e-6

_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61,
           67, 71, 73, 79, 83, 89, 97)


# ----------------------------------------------------------------------------
# geometry of an operation


def _sign_normalised(n: np.ndarray) -> np.ndarray:
    """``n`` with its first nonzero Cartesian component positive (tolerance 1e-6)."""
    for i in range(3):
        if abs(n[i]) > _KEY:
            return n if n[i] > 0 else -n
    return n


def axis_angle(rotation: np.ndarray) -> tuple[np.ndarray, float]:
    """``(n, phi)`` of the proper part ``det(R) R``: counterclockwise by ``phi`` in ``[0, pi]``.

    For ``phi = pi`` the axis is sign-normalised (S1); for ``phi = 0`` it is zero.
    """
    proper = rotation * np.sign(np.linalg.det(rotation))
    cosine = float(np.clip((np.trace(proper) - 1.0) / 2.0, -1.0, 1.0))
    phi = float(np.arccos(cosine))
    if phi < _KEY:
        return np.zeros(3), 0.0
    if abs(phi - np.pi) < _KEY:
        outer = 0.5 * (proper + np.eye(3))                 # n n^T
        n = outer[:, int(np.argmax(np.diag(outer)))]
        return _sign_normalised(n / np.linalg.norm(n)), float(np.pi)
    v = np.array([proper[2, 1] - proper[1, 2], proper[0, 2] - proper[2, 0],
                  proper[1, 0] - proper[0, 1]])
    return v / np.linalg.norm(v), phi


def _axis_key(n: np.ndarray) -> tuple:
    """The largest axis first in lexicographic order, as a key that sorts ascending."""
    return tuple(float(x) for x in -np.round(n, 6))


# ----------------------------------------------------------------------------
# the multiplets from the characters (S2)


def _classes(rotations: np.ndarray) -> list[list[int]]:
    """Conjugacy classes of the point operations, by their Cartesian matrices."""
    left = list(range(len(rotations)))
    out = []
    while left:
        g = left[0]
        members = [h for h in left if any(
            np.abs(k @ rotations[g] @ k.T - rotations[h]).max() < _KEY
            for k in rotations)]
        out.append(members)
        left = [h for h in left if h not in members]
    return out


def _isotypic_parts(dsite: np.ndarray, rsite: np.ndarray) -> list[dict]:
    """The isotypic parts of the shell under a site group, with no character table.

    The symmetrised class sums ``K_c = sum_{g in c} (D_g + D_g^T) / 2`` are
    scalars on each isotypic part (the real form: a pair of conjugate
    one-dimensional representations is one part). A sum of them with weights
    ``sqrt(prime)`` has one eigenvalue per part. For a part of dimension ``n``,
    ``c = (1/|G|) sum_g chi(g)^2`` gives ``n^2 / c = d^2`` for ``m = n/d`` copies
    of a real representation of dimension ``d``, and ``n^2 / c = 2`` for
    ``m = n/2`` copies of a conjugate pair (CONVENTIONS.md, "The multiplets with
    no character table").
    """
    classes = _classes(rsite)
    if len(classes) > len(_PRIMES):
        raise ValueError(f"a site group with {len(classes)} classes is not handled")
    central = sum(sqrt(_PRIMES[i]) * sum(0.5 * (dsite[g] + dsite[g].T) for g in c) / len(c)
                  for i, c in enumerate(classes))
    values, vectors = np.linalg.eigh(central)
    scale = max(1.0, float(np.abs(values).max()))
    groups, start = [], 0
    for i in range(1, len(values) + 1):
        if i == len(values) or values[i] - values[i - 1] > _KEY * scale:
            groups.append(vectors[:, start:i])
            start = i
    parts = []
    for v in groups:
        n = v.shape[1]
        chi = np.array([np.trace(v.T @ d @ v) for d in dsite])
        c = float(np.sum(chi ** 2) / len(dsite))
        ratio = n * n / c
        if abs(ratio - 2.0) < 1e-6 and n % 2 == 0:
            kind, dim = "conjugate pair", 2
        else:
            dim = int(round(sqrt(ratio)))
            if abs(dim * dim - ratio) > 1e-6 or n % dim:
                raise ValueError(
                    f"a part of dimension {n} with n^2/c = {ratio:.6f} is neither "
                    f"copies of a real representation nor of a conjugate pair")
            kind = "real"
        parts.append({"space": v, "dimension": dim, "copies": n // dim, "kind": kind})
    return parts


# ----------------------------------------------------------------------------
# the objects


@dataclass(frozen=True)
class Multiplet:
    """One multiplet of a site: a copy of one representation of its site group.

    ``part`` numbers the isotypic part (the representation) and ``copy`` the copy
    inside it, ordered by the eigenvalue ``reference`` of the reference matrix,
    lowest first; ``copies`` is how many copies the part has. ``kind`` is
    ``'real'`` or ``'conjugate pair'`` (two conjugate one-dimensional
    representations, a doublet of a site with no mirror). ``reference`` is
    ``Tr(P X) / dimension`` for a part with one copy.
    """

    index: int
    part: int
    copy: int
    copies: int
    dimension: int
    kind: str
    reference: float

    @property
    def is_doublet(self) -> bool:
        return self.dimension == 2

    @property
    def name(self) -> str:
        names = {1: "singlet", 2: "doublet", 3: "triplet"}
        base = names.get(self.dimension, f"{self.dimension}-fold multiplet")
        if self.kind == "conjugate pair":
            base += " (conjugate pair)"
        return base if self.copies == 1 else f"{base}, copy {self.copy} of {self.copies}"


@dataclass(frozen=True)
class SiteFrame:
    """The operations that name the vectors of one site (S4).

    ``reflection`` and ``turn`` are indices into the basis' group, or ``None``
    when the site has no doublet (or, for ``reflection``, no operation that
    reflects every doublet). The axes are Cartesian and sign-normalised;
    ``turn_angle`` is ``phi`` of the proper part, in radians.
    """

    reflection: int | None
    reflection_axis: tuple | None
    turn: int | None
    turn_axis: tuple | None
    turn_angle: float | None


@dataclass(frozen=True)
class ChannelOrder:
    """The orbital order of one spin channel of one atom.

    ``fillings[k]`` is ``Tr`` of the channel's block on multiplet ``k``.
    ``tau[k]`` is ``(tau^x, tau^y, tau^z)`` of doublet ``k`` (S6), and
    ``theta[k]`` is ``atan2(tau^x, tau^z)`` in radians, ``None`` when
    ``sqrt(tau_x^2 + tau_z^2)`` is below :data:`THETA_THRESHOLD`.
    ``between_copies[(k1, k2)]`` is the Frobenius norm of the block of the
    channel between two copies of one representation, which a per-doublet
    ``tau`` misses. ``blocks[(k1, k2)]``, ``k1 < k2``, is the block itself
    between **any** two multiplets, ``V_k1^T n V_k2`` in the code's layout, so a
    ``(1, 2)`` array between a singlet and a doublet. ``axis`` is the unit spin
    axis of the channel's atom (a spinor run) or ``None``.

    **Why the blocks are there.** On FeO the two ordered states of the
    Stage 1.0 record (``notes/spin-orbital/stage1/FEO-MEASUREMENT.md``, (c) and
    (d)) have the same ``tau`` of the t2g-derived doublet, ``tau_z`` of about
    +0.7 and ``tau_x = 0``, and differ only in the sign of the element between
    a1g and the first vector ``a`` of that doublet, 15 mRy apart at 2x2x2. That
    element is ``blocks[(a1g, eg')][0, 0]``. Its sign is fixed by the sign rule
    of the singlet vector and of ``a`` (S4): here the a1g vector is
    ``-(xy + yz + zx)/sqrt3``, the opposite of the record's, so the element
    reads with the opposite sign to the record's (+0.342 for (c)).
    """

    fillings: tuple
    tau: dict
    theta: dict
    between_copies: dict
    axis: tuple | None = None
    blocks: dict = field(default_factory=dict)


@dataclass(frozen=True, eq=False)
class OrbitalBasis:
    """The multiplets of every correlated site and the two vectors of each doublet.

    Built by :meth:`build` (a ``System``, the atoms with their ``l`` and a
    reference) or :meth:`from_calculation` (the atoms and ``l`` of the
    ``HUBBARD`` card, and the group-averaged occupation matrix of a stated
    ``ns`` as the default reference). Frozen: everything is stored, nothing is
    recomputed.

    * ``vectors[atom]``: one ``(ldim, dimension)`` real array per multiplet. For a
      doublet the columns are ``(a, b)`` of S4; for a singlet the one vector with
      the sign rule of ``a``; for a larger multiplet an orthonormal basis of its
      space that only its projector depends on.
    * ``operations[atom]``: ``(nsym, ndoublet, 2, 2)``, ``O_g`` of every doublet
      from the atom to ``mapping[g, atom]`` (S5).
    * ``representations[atom][k]``: ``(nsym, d, d)``, ``V_{g(i)}^T D_g V_i`` of every
      multiplet ``k``; for a singlet the ``+-1`` character of the operation, which
      the sign rule of the vectors makes ``-1`` on some operations that carry one
      site to another (REVIEW-CODE.md F5). :meth:`transform_block` uses it.
    * ``g_l[atom]``: per doublet, ``<L . n_g0> / tau^y``, the orbital moment of the
      state ``tau^y = +1`` along the axis of ``g0`` (zero for a doublet whose
      ``tau^y`` is an octupole).
    * ``reference[atom]`` the averaged reference and ``reference_residual`` the
      largest Frobenius norm the group average removed from the one given.
    """

    atoms: tuple
    ls: dict
    multiplets: dict
    vectors: dict
    frames: dict
    operations: dict
    representations: dict
    g_l: dict
    reference: dict
    reference_residual: float
    gap: float
    mapping: np.ndarray
    rotations: np.ndarray
    translations: tuple
    operation_keys: tuple
    time_reversed: np.ndarray
    spin_flipped: np.ndarray
    _d: dict = field(repr=False)

    # ------------------------------------------------------------------ build

    @classmethod
    def build(cls, system, ls: dict, reference, gap: float = DEFAULT_GAP,
              group=None) -> "OrbitalBasis":
        """The basis of the atoms ``ls = {atom: l}`` of ``system``.

        ``reference`` is ``{atom: X}`` with ``X`` real symmetric ``(2l+1, 2l+1)``,
        one matrix for every atom of ``ls``, or ``None`` when no site has a
        repeated representation (a reference is never invented). It is averaged
        over the group, ``X_j = (1/N) sum_s D_s X_{s^-1(j)} D_s^T``, so a reference
        from a ``nosym`` run is accepted, and the norm it lost is stored.
        ``group`` defaults to ``system.symmetry_group(parent=True)``; a test
        passes a magnetic or spin-flip group here.
        """
        from defuqumat.paw.symmetry import harmonic_rotations
        from defuqumat.system.symmetry import atom_mapping, cartesian_rotations

        if group is None:
            group = _parent_group(system)
        atoms = tuple(sorted(int(a) for a in ls))
        mapping = np.asarray(atom_mapping(system.cell, system.structure, group))
        for atom in atoms:
            images = set(int(x) for x in mapping[:, atom])
            if not images <= set(atoms):
                raise ValueError(
                    f"atom {atom} is carried onto {sorted(images - set(atoms))}, "
                    f"which are not among the atoms {list(atoms)} of the basis")
            if any(ls[int(j)] != ls[atom] for j in images):
                raise ValueError(f"atom {atom} is carried onto an atom of another l")
        rotations = np.asarray(cartesian_rotations(system.cell, group))
        lmax = max(ls.values())
        dmats = {l: np.asarray(harmonic_rotations(system.cell, group, lmax)[l])
                 for l in set(ls.values())}
        nsym = group.nsym

        averaged, residual = _average_reference(reference, atoms, ls, dmats, mapping)

        multiplets, vectors, frames, operations, g_ls = {}, {}, {}, {}, {}
        representations = {}
        done = set()
        for representative in atoms:
            if representative in done:
                continue
            l = ls[representative]
            d = dmats[l]
            orbit = sorted(set(int(x) for x in mapping[:, representative]))
            site = [s for s in range(nsym) if mapping[s, representative] == representative]
            labels, projectors = _site_multiplets(
                d[site], rotations[site],
                None if averaged is None else averaged[representative], gap,
                representative)
            for j in orbit:
                carrier = next(s for s in range(nsym) if mapping[s, representative] == j)
                moved = [d[carrier] @ p @ d[carrier].T for p in projectors]
                site_j = [s for s in range(nsym) if mapping[s, j] == j]
                frame, columns = _name_vectors(moved, labels, d, rotations, site_j)
                multiplets[j] = labels
                vectors[j] = columns
                frames[j] = frame
                g_ls[j] = _orbital_moments(columns, labels, l, frame)
                done.add(j)
            # The transport fixes the index of a multiplet across the orbit; every
            # operation must agree with it, or the reference was not invariant.
            for j in orbit:
                for s in range(nsym):
                    image = int(mapping[s, j])
                    for k, v in enumerate(vectors[j]):
                        p_image = vectors[image][k] @ vectors[image][k].T
                        moved = d[s] @ v @ v.T @ d[s].T
                        if np.abs(moved - p_image).max() > 1e-8:
                            raise ValueError(
                                f"multiplet {k} of atom {j} is not carried onto "
                                f"multiplet {k} of atom {image} by operation {s}: "
                                "the reference is not invariant under the group")
        for atom in atoms:
            d = dmats[ls[atom]]
            doublets = [k for k, m in enumerate(multiplets[atom]) if m.is_doublet]
            o = np.zeros((nsym, len(doublets), 2, 2))
            for s in range(nsym):
                image = int(mapping[s, atom])
                for n, k in enumerate(doublets):
                    o[s, n] = vectors[image][k].T @ d[s] @ vectors[atom][k]
            if doublets:
                err = np.abs(np.einsum("snab,sncb->snac", o, o) - np.eye(2)).max()
                if err > 1e-8:
                    raise ValueError(
                        f"O_g of atom {atom} is off orthogonal by {err:.2e}: the "
                        "reference is not invariant, or the doublets of two sites "
                        "were ordered differently")
            operations[atom] = o
            representations[atom] = [
                np.stack([vectors[int(mapping[s, atom])][k].T @ d[s] @ vectors[atom][k]
                          for s in range(nsym)])
                for k in range(len(multiplets[atom]))]
        if residual > 1e-3:
            warnings.warn(
                f"the reference is not invariant under the {nsym} operations: the "
                f"group average removed {residual:.3e} (Frobenius norm, the largest "
                "atom), so the multiplets are those of the average. With the ns of "
                "one state as the reference, another state of the cell gets other "
                "copies; read every state of a cell in one basis",
                RuntimeWarning, stacklevel=2)
        return cls(
            atoms=atoms, ls=dict(ls), multiplets=multiplets, vectors=vectors,
            frames=frames, operations=operations, representations=representations,
            g_l=g_ls,
            reference=averaged if averaged is not None else {},
            reference_residual=residual, gap=float(gap), mapping=mapping,
            rotations=rotations, translations=tuple(group.translations),
            operation_keys=tuple(operation_keys(group)),
            time_reversed=np.asarray(group.t_rev_array()),
            spin_flipped=np.asarray(group.spin_flip_array()), _d=dmats,
        )

    @classmethod
    def from_calculation(cls, calculation, ns=None, reference=None,
                         gap: float = DEFAULT_GAP) -> "OrbitalBasis":
        """The basis of the correlated atoms of a ``Calculation``, ``Calculator`` or ``SCFResult``.

        **The reference is named by the caller, never taken from the result
        silently** (REVIEW-CODE.md F4). The copies of a representation are
        ordered by the eigenvalue of the reference, so a basis built on the
        ``ns`` of each state would give the same index to different orbitals in
        two states of one cell. Build one basis per cell, from one stated
        reference (the ``ns`` of one run, or a fixed matrix such as the cubic
        projector), and read every state in it.

        The reference is, in this order: ``reference`` (``{atom: X}``) if given;
        else the spin sum of ``ns`` (collinear ``ns[0] + ns[1]``, or ``2 ns[0]``
        at ``nspin = 1``; spinor the real part of ``total``), symmetrised in the
        orbital index and averaged over the parent group (S3). ``ns`` is the
        occupation matrix of a stated run, for example ``result.ns``. With
        neither, a site with a repeated representation refuses by name.
        """
        if hasattr(calculation, "hubbard_setup"):          # an SCFResult
            setup = calculation.hubbard_setup
        else:
            calculation = getattr(calculation, "calculation", calculation)
            setup = getattr(calculation, "hubbard", None)
        if setup is None:
            raise ValueError("OrbitalBasis.from_calculation needs a run with a Hubbard U")
        system = calculation.system
        ls = {int(atom): int(setup.species[setup.types[slot]].l)
              for slot, atom in enumerate(setup.atoms)}
        if reference is None and ns is not None:
            reference = _reference_from_ns(ns, setup)
        return cls.build(system, ls, reference, gap=gap)

    # ------------------------------------------------------------------ reading

    def doublets(self, atom: int) -> tuple:
        """The indices of the doublets of ``atom``, in multiplet order."""
        return tuple(k for k, m in enumerate(self.multiplets[atom]) if m.is_doublet)

    def doublet_vectors(self, atom: int, doublet: int) -> np.ndarray:
        """``(ldim, 2)``: the columns ``(a, b)`` of multiplet ``doublet``, refused if not a doublet."""
        multiplet = self.multiplets[atom][doublet]
        if not multiplet.is_doublet:
            raise ValueError(
                f"multiplet {doublet} of atom {atom} is a {multiplet.name}, and a "
                "pseudospin is defined only on a doublet")
        return self.vectors[atom][doublet]

    def pseudospin(self, block, atom: int, doublet: int) -> np.ndarray:
        """``(tau^x, tau^y, tau^z)`` of an orbital block in the code's layout (``rho^T``, S6)."""
        b = self.doublet_vectors(atom, doublet)
        n = np.asarray(block)[: b.shape[0], : b.shape[0]]
        small = b.T @ n @ b
        tau_y = 2.0 * float(np.imag(small[0, 1])) if np.iscomplexobj(small) else 0.0
        return np.array([2.0 * float(np.real(small[0, 1])), tau_y,
                         float(np.real(small[0, 0] - small[1, 1]))])

    def operation(self, s: int, atom: int, doublet: int) -> np.ndarray:
        """``O_g`` (2 x 2) of operation ``s`` on doublet ``doublet`` of ``atom``."""
        self.doublet_vectors(atom, doublet)
        return self.operations[atom][s, self.doublets(atom).index(doublet)]

    def turn(self, s: int, atom: int, doublet: int) -> tuple[int, float]:
        """``(det O_g, alpha)`` in radians: ``theta -> theta + 2 alpha`` or ``2 alpha - theta``."""
        o = self.operation(s, atom, doublet)
        return int(round(np.linalg.det(o))), float(np.arctan2(o[1, 0], o[0, 0]))

    def transform_tau(self, tau, s: int, atom: int, doublet: int) -> np.ndarray:
        """``tau`` of the image under operation ``s``, at ``mapping[s, atom]`` (S7).

        ``tau^y`` takes ``det(O) (-1)^t_rev``. On a collinear operation that
        swaps the channels the image is in the other channel; in the labels
        majority and minority nothing changes.
        """
        det, alpha = self.turn(s, atom, doublet)
        tx, ty, tz = (float(x) for x in tau)
        c, sn = np.cos(2 * alpha), np.sin(2 * alpha)
        sign = det * (-1.0 if self.time_reversed[s] else 1.0)
        return np.array([sn * tz + det * c * tx, sign * ty, c * tz - det * sn * tx])

    def transform_block(self, block, s: int, atom: int, k1: int, k2: int) -> np.ndarray:
        """The block between multiplets ``k1`` and ``k2`` of the image under ``s``.

        ``M1 N M2^T`` with ``M`` of :attr:`representations`, at
        ``mapping[s, atom]``: the ``+-1`` of a singlet is part of the law, so the
        sign of the element between a1g and a doublet carries from one site to
        another (REVIEW-CODE.md F5). Collinear: the same channel, or the other
        one on a spin flip.
        """
        m1 = self.representations[atom][k1][s]
        m2 = self.representations[atom][k2][s]
        return m1 @ np.asarray(block) @ m2.T

    def character(self, s: int, atom: int, singlet: int) -> int:
        """The ``+-1`` of a singlet under operation ``s``, from ``atom`` to its image."""
        if self.multiplets[atom][singlet].dimension != 1:
            raise ValueError(f"multiplet {singlet} of atom {atom} is not a singlet")
        return int(round(float(self.representations[atom][singlet][s][0, 0])))

    def has_circle(self, atom: int, doublet: int, group=None) -> bool:
        """Whether ``(tau^z, tau^x)`` of the doublet is a circle under the site group.

        True when some operation that keeps the site turns the doublet by
        ``2 alpha`` other than 0 and 180 degrees (CONVENTIONS.md (v), "no
        circle"). ``group`` restricts the test to the operations of a subgroup in
        force (a seeded run): on a tetragonal site the fourfold axis gives
        ``2 alpha = 180`` degrees, so ``tau^z`` and ``tau^x`` are then two
        separate one-dimensional quantities with no circle.
        """
        keep = None if group is None else operation_keys(group)
        for s in range(len(self.rotations)):
            if self.mapping[s, atom] != atom:
                continue
            if keep is not None and find_operation(keep, self.operation_keys[s]) is None:
                continue
            det, alpha = self.turn(s, atom, doublet)
            twice = (2 * alpha) % (2 * np.pi)
            if det > 0 and min(abs(twice), abs(twice - np.pi), abs(twice - 2 * np.pi)) > _KEY:
                return True
        return False

    def fillings(self, block, atom: int) -> tuple:
        """``Tr(P_k n)`` of every multiplet ``k`` of ``atom``."""
        n = np.asarray(block)
        out = []
        for v in self.vectors[atom]:
            ldim = v.shape[0]
            out.append(float(np.real(np.trace(v.T @ n[:ldim, :ldim] @ v))))
        return tuple(out)

    def blocks(self, block, atom: int) -> dict:
        """``{(k1, k2): V_k1^T n V_k2}`` for every pair ``k1 < k2`` of multiplets of ``atom``.

        The block of an orbital matrix in the code's layout between two
        multiplets. Under an operation it transforms as ``O1 N O2^T``, with the
        ``O`` of each multiplet (``+-1`` on a singlet). Between two
        multiplets of larger dimension than two its entries depend on the basis
        inside them (rule D4); its norm does not.
        """
        n = np.asarray(block)
        vectors = self.vectors[atom]
        out = {}
        for k1 in range(len(vectors)):
            for k2 in range(k1 + 1, len(vectors)):
                ldim = vectors[k1].shape[0]
                out[(k1, k2)] = vectors[k1].T @ n[:ldim, :ldim] @ vectors[k2]
        return out

    def between_copies(self, block, atom: int) -> dict:
        """``{(k1, k2): ||V_k1^T n V_k2||_F}`` for every pair of copies of one representation."""
        n = np.asarray(block)
        labels = self.multiplets[atom]
        out = {}
        for k1, m1 in enumerate(labels):
            for k2 in range(k1 + 1, len(labels)):
                if labels[k2].part != m1.part:
                    continue
                v1, v2 = self.vectors[atom][k1], self.vectors[atom][k2]
                ldim = v1.shape[0]
                out[(k1, k2)] = float(np.linalg.norm(v1.T @ n[:ldim, :ldim] @ v2))
        return out


# ----------------------------------------------------------------------------
# construction helpers


def _parent_group(system):
    """``system.symmetry_group(parent=True)``, for a ``System`` that knows the keyword."""
    try:
        return system.symmetry_group(parent=True)
    except TypeError:
        return system.symmetry_group()


def _reference_from_ns(ns, setup) -> dict:
    """``{atom: X}``: the spin sum of ``ns``, real and symmetric (S3)."""
    from defuqumat.hubbard.occupations import spinor_ns_components

    values = np.asarray(ns)
    if values.shape[0] == 4:
        total, _ = spinor_ns_components(values)
        summed = np.real(np.asarray(total))
    elif values.shape[0] == 1:
        summed = 2.0 * np.real(values[0])
    else:
        summed = np.real(values[0] + values[1])
    out = {}
    for slot, atom in enumerate(setup.atoms):
        ldim = setup.ldims[slot]
        x = summed[slot, :ldim, :ldim]
        out[int(atom)] = 0.5 * (x + x.T)
    return out


def _average_reference(reference, atoms, ls, dmats, mapping):
    """The group average of a reference and the largest norm it removed."""
    if reference is None:
        return None, 0.0
    missing = [a for a in atoms if a not in reference]
    if missing:
        raise ValueError(f"the reference has no matrix for atoms {missing}")
    given = {}
    for atom in atoms:
        x = np.real(np.asarray(reference[atom], dtype=complex))
        ldim = 2 * ls[atom] + 1
        if x.shape != (ldim, ldim):
            raise ValueError(f"the reference of atom {atom} must be ({ldim}, {ldim})")
        given[atom] = 0.5 * (x + x.T)
    nsym = mapping.shape[0]
    out = {atom: np.zeros_like(given[atom]) for atom in atoms}
    for s in range(nsym):
        for atom in atoms:
            d = dmats[ls[atom]][s]
            out[int(mapping[s, atom])] += d @ given[atom] @ d.T
    out = {atom: x / nsym for atom, x in out.items()}
    residual = max(float(np.linalg.norm(out[a] - given[a])) for a in atoms)
    return out, residual


def _range(p: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh(0.5 * (p + p.T))
    return vectors[:, values > 0.5]


def _site_multiplets(dsite, rsite, reference, gap, atom):
    """``(labels, projectors)`` of the multiplets at one site (S2, S3)."""
    parts = _isotypic_parts(dsite, rsite)
    labels, projectors = [], []
    for index, part in enumerate(parts):
        q, dim, copies = part["space"], part["dimension"], part["copies"]
        if copies == 1:
            value = (float(np.trace(q.T @ reference @ q)) / q.shape[1]
                     if reference is not None else float("nan"))
            labels.append(Multiplet(len(labels), index, 0, 1, dim, part["kind"], value))
            projectors.append(q @ q.T)
            continue
        if reference is None:
            raise ValueError(
                f"atom {atom} has {copies} copies of one representation of "
                f"dimension {dim}, and a reference is needed to split them: pass "
                "reference= or the ns of a stated run")
        values, u = np.linalg.eigh(q.T @ reference @ q)
        scale = max(1.0, float(np.abs(values).max()))
        for c in range(copies):
            block = values[c * dim:(c + 1) * dim]
            if block.max() - block.min() > _DEGENERATE * scale:
                raise ValueError(
                    f"atom {atom}: the reference is not {dim} times degenerate on a "
                    f"copy ({block}); it is not invariant under the site group")
        for c in range(copies - 1):
            split = values[(c + 1) * dim] - values[(c + 1) * dim - 1]
            if split < gap:
                raise ValueError(
                    f"atom {atom}: two copies of one representation of dimension "
                    f"{dim} are {split:.3e} apart in the reference, closer than the "
                    f"gap {gap:g}, so the split between them is not defined. Give a "
                    "reference that separates them, or a smaller gap")
        for c in range(copies):
            v = q @ u[:, c * dim:(c + 1) * dim]
            labels.append(Multiplet(len(labels), index, c, copies, dim, part["kind"],
                                    float(np.mean(values[c * dim:(c + 1) * dim]))))
            projectors.append(v @ v.T)
    return labels, projectors


def _sign_rule(a: np.ndarray) -> np.ndarray:
    """The largest component positive, the first in harmonic order on a tie (1e-8)."""
    top = int(np.flatnonzero(np.abs(a) >= np.abs(a).max() - _DEGENERATE)[0])
    return a if a[top] > 0 else -a


def _name_vectors(projectors, labels, dmats, rotations, site):
    """The frame of a site and the vectors of each multiplet (S4)."""
    doublet_spaces = [_range(p) for p, m in zip(projectors, labels) if m.is_doublet]

    def blocks(s):
        return [v.T @ dmats[s] @ v for v in doublet_spaces]

    reflection = turn = None
    reflection_axis = turn_axis = turn_angle = None
    if doublet_spaces:
        keys = []
        for s in site:
            if all(abs(np.linalg.det(b) + 1.0) < _KEY for b in blocks(s)):
                n, phi = axis_angle(rotations[s])
                n = _sign_normalised(n)
                keys.append((0 if abs(phi - np.pi) < _KEY else 1,
                             round(abs(n[2]), 6), round(abs(n[0]), 6), _axis_key(n),
                             0 if np.linalg.det(rotations[s]) > 0 else 1, s))
        if keys:
            reflection = min(keys)[-1]
            reflection_axis = tuple(float(x) for x in
                                    _sign_normalised(axis_angle(rotations[reflection])[0]))
        keys = []
        for s in site:
            bs = blocks(s)
            if not all(abs(np.linalg.det(b) - 1.0) < _KEY and abs(np.trace(b)) < 2 - _KEY
                       for b in bs):
                continue
            n, phi = axis_angle(rotations[s])
            if np.abs(_sign_normalised(n) - n).max() > _KEY:
                continue                       # the inverse of an operation kept
            keys.append((round(phi, 6), _axis_key(n),
                         0 if np.linalg.det(rotations[s]) > 0 else 1, s))
        if not keys:
            raise ValueError(
                "no operation of the site turns every doublet by an angle other "
                "than 0 and 180 degrees, so the sense of the doublets cannot be "
                "named (CONVENTIONS.md S4)")
        turn = min(keys)[-1]
        n, phi = axis_angle(rotations[turn])
        turn_axis, turn_angle = tuple(float(x) for x in n), float(phi)

    columns = []
    for p, m in zip(projectors, labels):
        if m.is_doublet:
            if reflection is not None:
                q = 0.5 * p @ (np.eye(len(p)) + dmats[reflection])
                a = q[:, int(np.argmax(np.linalg.norm(q, axis=0)))]
            else:
                # REVIEW-CODE.md F6: the column of the largest norm, the first
                # within 1e-8. The columns a threefold axis permutes have equal
                # norms exactly, so a mixing of the reference does not move the
                # choice; "the first column above 1e-6" jumped by a threefold
                # turn when the column of d_z2 crossed 1e-6 (1e-7 to 1e-5).
                norms = np.linalg.norm(p, axis=0)
                a = p[:, int(np.flatnonzero(norms >= norms.max() - _DEGENERATE)[0])]
            a = _sign_rule(a / np.linalg.norm(a))
            da = dmats[turn] @ a
            b = da - (a @ da) * a
            norm = np.linalg.norm(b)
            if norm < _KEY:
                raise ValueError("the named rotation does not turn a doublet")
            columns.append(np.stack([a, b / norm], axis=1))
        elif m.dimension == 1:
            a = p[:, int(np.argmax(np.linalg.norm(p, axis=0)))]
            columns.append(_sign_rule(a / np.linalg.norm(a))[:, None])
        else:
            v = _range(p)
            columns.append(np.stack([_sign_rule(v[:, i]) for i in range(v.shape[1])], axis=1))
    frame = SiteFrame(reflection, reflection_axis, turn, turn_axis, turn_angle)
    return frame, columns


def _orbital_moments(columns, labels, l, frame) -> tuple:
    """``g_L = -Im(a^T (n_g0 . L) b)`` of every doublet (S4)."""
    from defuqumat.projwfc.angular_momentum import orbital_matrices

    out = []
    if frame.turn is None:
        return ()
    angular = orbital_matrices(l)
    ln = np.einsum("i,iab->ab", np.asarray(frame.turn_axis), angular)
    for v, m in zip(columns, labels):
        if m.is_doublet:
            out.append(float(-np.imag(v[:, 0] @ ln @ v[:, 1])))
    return tuple(out)


# ----------------------------------------------------------------------------
# seeds


def doublet_seed(basis: OrbitalBasis, atom: int, doublet: int, theta: float,
                 phi: float = 0.0) -> np.ndarray:
    """``cos(theta/2) |a> + e^{i phi} sin(theta/2) |b>`` on the code's harmonics.

    ``(ldim,)`` complex. A seed of this orbital has ``(tau^x, tau^y, tau^z) =
    (sin theta cos phi, sin theta sin phi, cos theta)`` in the convention of S6.
    Pass it to :func:`~defuqumat.hubbard.occupations.seed_occupations` as a
    vector; a collinear run refuses ``phi`` other than 0 or pi by name.
    """
    b = basis.doublet_vectors(atom, doublet)
    return b @ np.array([np.cos(theta / 2.0), np.exp(1j * phi) * np.sin(theta / 2.0)])


def complete_orbitals(vectors) -> np.ndarray:
    """``(ldim, ldim)`` unitary whose first columns are ``vectors`` (orthonormal).

    The rest of the shell, so that a seed can fill five majority orbitals and
    one chosen minority one with one orthonormal set.
    """
    v = np.atleast_2d(np.asarray(vectors, dtype=complex))
    if v.shape[0] == 1 and v.ndim == 2 and v.shape[1] > 1:
        v = v.T
    ldim, k = v.shape
    if np.abs(v.conj().T @ v - np.eye(k)).max() > 1e-10:
        raise ValueError("the vectors are not orthonormal")
    q, _ = np.linalg.qr(np.concatenate([v, np.eye(ldim)], axis=1))
    rest = q[:, k:ldim]
    out = np.concatenate([v, rest], axis=1)
    if not np.any(np.abs(np.imag(out)) > 1e-14):
        out = np.real(out)
    return out


# ----------------------------------------------------------------------------
# reading a result


def ns_channel_blocks(ns, setup, slot: int) -> dict:
    """The orbital blocks of one slot by channel along the atom's own axis (S6).

    Collinear ``nspin = 2``: ``{'majority', 'minority'}``, the channel with the
    larger trace being the majority (up on a tie). ``nspin = 1``: ``{'each'}``,
    the one channel. Spinor: ``(total +- e . m) / 2`` with ``e`` the unit vector
    of ``Tr m`` of the slot, ``z`` when there is no moment; the axis is returned
    under ``'axis'``.
    """
    from defuqumat.hubbard.occupations import spinor_ns_components

    values = np.asarray(ns)
    ldim = setup.ldims[slot]
    if values.shape[0] == 4:
        total, moment = (np.asarray(x) for x in spinor_ns_components(values))
        trace = np.real(np.trace(moment[:, slot], axis1=-2, axis2=-1))
        length = float(np.linalg.norm(trace))
        axis = trace / length if length > 1e-12 else np.array([0.0, 0.0, 1.0])
        along = np.einsum("a,aij->ij", axis, moment[:, slot, :ldim, :ldim])
        return {"majority": 0.5 * (total[slot, :ldim, :ldim] + along),
                "minority": 0.5 * (total[slot, :ldim, :ldim] - along),
                "axis": tuple(float(x) for x in axis)}
    if values.shape[0] == 1:
        return {"each": np.real(values[0, slot, :ldim, :ldim]), "axis": None}
    up = np.trace(values[0, slot]).real >= np.trace(values[1, slot]).real
    major, minor = (0, 1) if up else (1, 0)
    return {"majority": np.real(values[major, slot, :ldim, :ldim]),
            "minority": np.real(values[minor, slot, :ldim, :ldim]), "axis": None}


def orbital_order(ns, setup, basis: OrbitalBasis) -> dict:
    """``{atom: {channel: ChannelOrder}}`` of an occupation matrix in a basis (1b).

    The channels are those of :func:`ns_channel_blocks`. This is a read-out:
    it applies no operation, so a collinear ``ns`` of a group with spin flips
    needs no swap (CONVENTIONS.md S7). The theta of a doublet whose ``tau^x``
    and ``tau^z`` are both below :data:`THETA_THRESHOLD` is ``None``, so no
    angle is reported at a forced zero.
    """
    out = {}
    for slot, atom in enumerate(setup.atoms):
        atom = int(atom)
        if atom not in basis.vectors:
            continue
        channels = ns_channel_blocks(ns, setup, slot)
        axis = channels.pop("axis")
        spinor = np.asarray(ns).shape[0] == 4
        out[atom] = {}
        for name, block in channels.items():
            taus, thetas = {}, {}
            for k in basis.doublets(atom):
                tau = basis.pseudospin(block, atom, k)
                if not spinor:
                    tau[1] = 0.0
                taus[k] = tuple(float(x) for x in tau)
                planar = float(np.hypot(tau[0], tau[2]))
                thetas[k] = (float(np.arctan2(tau[0], tau[2]))
                             if planar > THETA_THRESHOLD else None)
            out[atom][name] = ChannelOrder(
                fillings=basis.fillings(block, atom), tau=taus, theta=thetas,
                between_copies=basis.between_copies(block, atom), axis=axis,
                blocks=basis.blocks(block, atom))
    return out


def ns_distances(start, end, setup) -> dict:
    """``{atom: ||ns_end - ns_start||_F}`` over the packed blocks of each atom (1e).

    The Frobenius norm of the difference does not depend on the layout, so it
    needs no convention (CONVENTIONS.md (v), 1e). Every spin component of the
    slot counts: both channels of a collinear run, the four blocks of a spinor.
    """
    a, b = np.asarray(start), np.asarray(end)
    if a.shape != b.shape:
        raise ValueError(f"the two occupation matrices differ in shape: {a.shape} and {b.shape}")
    return {int(atom): float(np.linalg.norm(b[:, slot] - a[:, slot]))
            for slot, atom in enumerate(setup.atoms)}


# ----------------------------------------------------------------------------
# the group of a seed (1d)


def seed_residual(calculation, ns) -> float:
    """The largest per-atom norm the group in force removes from a starting ``ns``.

    ``||finish(ns) - ns||_F`` per slot, the largest of them, with ``finish``
    :meth:`~defuqumat.scf.driver.Calculation.finish_occupation_matrix`, the
    average the first iteration applies (spin flips, ``t_rev`` and the Kramers
    partner included). ``0.0`` when no average is in force. Host arithmetic
    after the one symmetrisation.
    """
    if getattr(calculation, "hubbard_symmetry", None) is None:
        return 0.0
    values = np.asarray(ns)
    averaged = np.asarray(calculation.finish_occupation_matrix(values))
    return max(float(np.linalg.norm(averaged[:, slot] - values[:, slot]))
               for slot in range(values.shape[1]))


def seed_operations(calculation, ns, threshold: float = 1e-6) -> tuple:
    """The operations of the parent group that keep a seed: ``||g n0 - n0|| <= threshold``.

    ``ns`` is a whole starting occupation matrix; the norm is the Frobenius norm
    over every slot and spin component, in electrons. Each operation acts on
    the whole ``ns`` (atoms move) through
    :meth:`~defuqumat.hubbard.occupations.NsSymmetry.images`, with the channel
    swap of a spin flip and the joint transpose of ``t_rev``. Returns the kept
    operations as keys (:func:`~defuqumat.system.symmetry.operation_key`) for
    :meth:`~defuqumat.system.builder.System.with_kept_operations`.

    The kept set is checked to be a group
    (:func:`~defuqumat.system.symmetry.require_group`, translations matched
    modulo 1 to 1e-5): every product of two kept operations is kept. A
    nonmagnetic spinor run whose Kramers average does not keep the seed is
    refused by name (REVIEW-CODE.md F2). With an exact seed the stabiliser
    is always one, but a converged ``ns`` with a loose ``threshold`` can keep an
    operation and not its inverse, and a k-set reduced with such a set is wrong.
    """
    from defuqumat.hubbard.occupations import build_ns_symmetry

    calculation = getattr(calculation, "calculation", calculation)
    system = calculation.system
    setup = calculation.hubbard
    if setup is None:
        raise ValueError("a seed group needs a run with a Hubbard U")
    group = _parent_group(system)
    symmetry = build_ns_symmetry(setup, system.cell, system.structure, group)
    keys = operation_keys(group)
    values = np.asarray(ns)
    if symmetry is None:
        return tuple(keys)
    images = np.asarray(symmetry.images(values))
    residuals = np.array([float(np.linalg.norm(images[s] - values))
                          for s in range(group.nsym)])
    kept = tuple(keys[s] for s in range(group.nsym) if residuals[s] <= threshold)
    require_group(kept)
    if getattr(calculation.hubbard_symmetry, "kramers", False):
        from defuqumat.hubbard.occupations import NsSymmetry

        partner = 0.5 * (values + np.asarray(NsSymmetry.kramers_image(values)))
        lost = max(float(np.linalg.norm(partner[:, slot] - values[:, slot]))
                   for slot in range(values.shape[1]))
        if lost > threshold:
            raise ValueError(
                f"this nonmagnetic spinor run averages ns with its Kramers partner "
                f"(its k-set is halved by time reversal), and that average removes "
                f"{lost:.3e} electrons from the seed (the largest atom): the part of "
                "a complex orbital, tau^y and its orbital moment, that is not odd "
                "in the spin. The average is not an operation of the group, so no "
                "subgroup keeps the seed. Run with a magnetization (a starting "
                "moment on the atom), with noinv = .true. or with nosym = .true., "
                "each of which switches the average off")
    return kept


def broken_symmetry(calculation, ns, threshold: float = 1e-3) -> tuple[float, str]:
    """``(residual, verdict)`` of a converged ``ns`` under the group of ``calculation``.

    For the comparison of a seeded run with the group that keeps its seed
    against the same seed under ``nosym`` (``plans/spin-orbital-model.md`` 1d):
    a seed on a symmetric line stays on it under that group, so the symmetric
    run can end at a saddle while the ``nosym`` run goes lower. Pass the
    calculation **with the kept group** and the ``ns`` of the ``nosym`` run; a
    ``nosym`` calculation has no group and gives 0 on anything. Above
    ``threshold`` the verdict is ``"the state broke more symmetry than its
    seed"``, which is physics and not a failure of the code.
    """
    residual = seed_residual(calculation, ns)
    verdict = ("the state broke more symmetry than its seed" if residual > threshold
               else "the state keeps the group of its seed")
    return residual, verdict
