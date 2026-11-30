"""The onsite block of the Wannier Hamiltonian on one atom, and that block in local axes.

``H_mn(R = 0)`` restricted to the functions whose trial orbitals sit on one
atom is the crystal field of that atom's shells in the Wannier basis, the
single-particle part of a local model (a multiplet calculation, or the
exchange field ``H_up - H_dn`` of a force-theorem calculation). This module
holds that block (:class:`OnsiteBlock`) and turns it to another set of axes
(:meth:`OnsiteBlock.rotated`).

**What a function is.** Each Wannier function keeps the label of its trial
orbital: a Wannier90 ``(l, mr)`` angular function in that orbital's own
``z``/``x`` frame (:func:`~defuqumat.wannier.trial.angular_parts`, Wannier90's
user guide Tables 3.1 and 3.2), for both given projection lines and the
pseudo-atomic orbitals of ``projections="auto"``. Wannier90's ``l = 2``
functions are ``(dz2, dxz, dyz, dx2-y2, dxy)`` with no sign; the code's own
real harmonics (:func:`~defuqumat.pseudo.harmonics.real_spherical_harmonics`,
the basis of ``ns`` and of :class:`~defuqumat.hubbard.orbitals.OrbitalBasis`)
are ``(z2, -xz, -yz, x2-y2, xy)``, and the ``l = 1`` order is ``(pz, px, py)``
in Wannier90 and ``(z, -x, -y)`` in the code. :attr:`OnsiteBlock.angular` holds
the expansion of every function on the code's harmonics, so that one basis can
be put in the other without a table of signs.

**The rotation.** :meth:`OnsiteBlock.rotated` gives the block on the Wannier90
functions of the same shells evaluated in a local frame ``F`` (rows the local
``x``, ``y``, ``z`` in cartesian coordinates), ``B_j(r) = Y^W90_j(F r)``. With
``A_n`` the angular parts of the functions and ``B_j = sum_n M_jn A_n``, the
block is ``M H M^T``. ``M`` is built through the code's harmonic rotations
(:func:`~defuqumat.paw.symmetry.harmonic_rotation_matrices`, the fit that
``d_matrix.f90`` makes and that :class:`OrbitalBasis` uses), ``Y(F r) = D(F)
Y(r)``: ``M = C0 D(F) C^T`` with ``C`` and ``C0`` the expansions of the
functions and of the standard Wannier90 functions. This is a change of basis
inside the span of the functions, so it needs whole shells on the atom, with
one radial part per shell, and refuses anything else by name. It treats each
Wannier function as having the angular character of its trial orbital, which
is what labelling the block by orbitals means; how far a minimised function
has moved from it is measured by the spreads, not here.

There is no ``pw.x`` or Elk counterpart: Wannier90 writes ``H(R)`` and leaves
the onsite block and its axes to the reader. Host-side NumPy.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field

import numpy as np

from defuqumat.units import RY_TO_EV

__all__ = ["OnsiteBlock", "angular_expansion", "function_names"]

#: Wannier90's names of the ``l = 0..3`` functions, in ``mr`` order.
W90_NAMES = {0: ("s",), 1: ("pz", "px", "py"), 2: ("dz2", "dxz", "dyz", "dx2-y2", "dxy"),
             3: ("fz3", "fxz2", "fyz2", "fz(x2-y2)", "fxyz", "fx(x2-3y2)", "fy(3x2-y2)")}

_HYBRID_NAMES = {-1: "sp", -2: "sp2", -3: "sp3", -4: "sp3d", -5: "sp3d2"}
_LMAX = 3
_NHARM = (_LMAX + 1) ** 2
#: How far ``M M^T`` may be from the identity before the functions are said not
#: to span whole shells.
_SPAN_TOL = 1.0e-8


def _directions(n: int = 302) -> np.ndarray:
    """``n`` well-spread unit vectors (a Fibonacci sphere), deterministic."""
    index = np.arange(n) + 0.5
    z = 1.0 - 2.0 * index / n
    radius = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    phi = np.pi * (1.0 + 5.0 ** 0.5) * index
    return np.stack([radius * np.cos(phi), radius * np.sin(phi), z], axis=1)


def _code_harmonics(directions: np.ndarray) -> np.ndarray:
    """``(ndir, 16)``: the code's real harmonics for ``l = 0..3``, index ``l^2 + m``."""
    import jax.numpy as jnp

    from defuqumat.pseudo.harmonics import real_spherical_harmonics

    return np.asarray(real_spherical_harmonics(jnp.asarray(directions), _LMAX), dtype=float)


def _fit(values: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """``(nfunc, 16)``: the coefficients ``c`` of ``values = Y c^T`` on the harmonics."""
    # Exact: every Wannier90 function (``trial.angular_parts``) has l <= 3, so no
    # residual check is made, since none could fire.
    y = _code_harmonics(directions)
    coef, *_ = np.linalg.lstsq(y, values, rcond=None)      # (16, nfunc)
    coef[np.abs(coef) < 1.0e-13] = 0.0
    return coef.T


def angular_expansion(trial) -> np.ndarray:
    """``(len(trial), 16)``: each trial orbital's angular part on the code's harmonics.

    Row ``n`` holds ``c`` with ``A_n(r) = sum_mu c[mu] Y_mu(r)``, ``mu = l^2 + m``
    in the order of :func:`~defuqumat.pseudo.harmonics.real_spherical_harmonics`.
    """
    from defuqumat.wannier.trial import angular_parts

    d = _directions()
    values = np.array([angular_parts(p.l, p.m, d, p.z_axis, p.x_axis).sum(axis=0)
                       for p in trial]).T                    # (ndir, n)
    return _fit(values.reshape(len(d), len(trial)), d)


@functools.lru_cache(maxsize=None)
def _standard_cached(l: int) -> np.ndarray:
    """``(2l+1, 2l+1)``: Wannier90's ``mr = 1..2l+1`` functions of ``l`` (cartesian
    axes) on the code's ``l`` block. Row ``j`` is function ``mr = j + 1``."""
    from defuqumat.wannier.trial import angular_parts

    d = _directions()
    values = np.array([angular_parts(l, mr, d).sum(axis=0) for mr in range(1, 2 * l + 2)]).T
    return _fit(values, d)[:, l * l:(l + 1) ** 2]


def _standard(l: int) -> np.ndarray:
    """A copy of :func:`_standard_cached` (the fit is made once per ``l``)."""
    return _standard_cached(l).copy()


def function_names(trial) -> tuple:
    """The orbital name of each trial function: Wannier90's ``dxz``, ``sp3-2``, or
    the shell and orbital of a pseudo-atomic orbital, ``3D:dxz``; a spinor
    component ends in ``(u)`` or ``(d)``. Two hydrogenic shells of one ``l``
    (``r=1`` and ``r=2``) get the same name; ``OnsiteBlock.radial`` tells them apart."""
    names = []
    for p in trial:
        if hasattr(p, "name") and hasattr(p, "orbital"):
            name = p.name
        elif p.l >= 0:
            name = W90_NAMES[p.l][p.m - 1]
        else:
            name = f"{_HYBRID_NAMES[p.l]}-{p.m}"
        spin = getattr(p, "spin", None)
        if spin is not None:
            name += "(u)" if spin > 0 else "(d)"   # a spinor component, as Wannier90 writes it
        names.append(name)
    return tuple(names)


def radial_keys(trial) -> tuple:
    """The radial part of each function, as :mod:`~defuqumat.wannier.dmatrix` keys it:
    a rotation mixes only functions that share it."""
    return tuple(getattr(p, "radial_key", None) or (float(p.zona), int(p.radial))
                 for p in trial)


def _check_frame(frame) -> np.ndarray:
    f = np.asarray(frame, dtype=float)
    if f.shape != (3, 3):
        raise ValueError(f"a frame is a 3 x 3 matrix whose rows are the local x, y, z axes, "
                         f"not an array of shape {f.shape}")
    error = np.abs(f @ f.T - np.eye(3)).max()
    if error > 1.0e-8:
        raise ValueError(f"the rows of the frame are not orthonormal (|F F^T - 1| = {error:.1e})")
    if np.linalg.det(f) < 0.0:
        raise ValueError("the frame is left-handed (det F = -1): give the local axes as a "
                         "proper rotation, with z = x cross y")
    return f


@dataclass(frozen=True)
class OnsiteBlock:
    """``H_mn(R = 0)`` on the Wannier functions of one atom, in Ry.

    ``indices`` are the functions' positions in the full set (on a rotated
    block, the functions it is made from, not row by row), ``labels`` the
    orbital name of each row, ``matrix`` the block (``matrix_ev`` in eV), ``spin`` the
    channel at ``nspin = 2`` (``None`` otherwise). ``frame`` is the set of axes
    the labels refer to: the identity for the block of
    :meth:`~defuqumat.workflows.wannier.WannierFunctions.onsite`, whose labels
    are the trial orbitals' own (each in its own ``z``/``x`` frame), and the
    frame given to :meth:`rotated` for a rotated block. ``angular`` is the
    ``(n, 16)`` expansion of each function on the code's real harmonics,
    ``A_n = sum_mu angular[n, mu] Y_mu``, ``mu = l^2 + m``, so that the block on
    a whole shell in the code's basis is ``angular[:, s].T @ matrix @ angular[:, s]``
    (the transpose of ``angular`` on the left). Two conditions: the shell has one
    radial part on the atom (with a 3s beside a 4s the formula adds the two and
    their cross block), and the block compares with ``ns`` as it is only when it
    is real, since the packed ``ns`` is the transpose of the density matrix
    (``notes/spin-orbital/stage1/CONVENTIONS.md``); a collinear block is real to
    the accuracy of the states.
    """

    atom: int
    symbol: str
    spin: int | None
    indices: tuple
    labels: tuple
    matrix: np.ndarray
    angular: np.ndarray = field(repr=False)
    radial: tuple = field(default=(), repr=False)
    frame: np.ndarray = field(default_factory=lambda: np.eye(3), repr=False)
    spinors: bool = False

    @property
    def matrix_ev(self) -> np.ndarray:
        return self.matrix * RY_TO_EV

    @property
    def eigenvalues_ev(self) -> np.ndarray:
        """The levels of the block, eV, ascending (Hermitian part)."""
        h = 0.5 * (self.matrix + np.conj(self.matrix.T))
        return np.linalg.eigvalsh(h) * RY_TO_EV

    def rotation(self, frame) -> np.ndarray:
        """``M`` with ``B_j = sum_n M[j, n] A_n``: the Wannier90 functions of the
        block's shells in ``frame`` on the block's functions. Real and orthogonal."""
        return self._rotation_and_names(_check_frame(frame))[0]

    def rotated(self, frame) -> "OnsiteBlock":
        """The block on Wannier90's functions of the same shells in local axes.

        ``frame`` is ``3 x 3``, its rows the local ``x``, ``y``, ``z`` in
        cartesian coordinates (as Wannier90's ``x=``/``z=`` of a projection,
        ``y = z cross x``), a proper rotation. The labels of the result are
        Wannier90's names (``dz2``, ``dxz``, ...) read in those axes, in ``mr``
        order inside each shell; the shells keep the place of their first
        function in the input, and each radial part (a 3s beside a 4s) is a shell
        of its own. So a block of whole shells listed in Wannier90's order
        (``"Fe:d"`` then ``"Fe:s"`` included) comes back unchanged from the
        identity frame. ``indices`` of the result are still the functions of the
        set the block is made from; its rows are combinations of them. The frame is absolute: turning a turned block gives the functions
        in the new frame, not the composition. Refused: a shell that is not
        whole within one radial part (``t2g`` alone), a left-handed frame, and
        spinors.
        """
        f = _check_frame(frame)
        m = self._rotation_and_names(f)
        matrix = m[0] @ self.matrix @ m[0].T
        angular = m[0] @ self.angular
        return OnsiteBlock(atom=self.atom, symbol=self.symbol, spin=self.spin,
                           indices=self.indices, labels=m[1], matrix=matrix, angular=angular,
                           radial=m[2], frame=f, spinors=self.spinors)

    def _rotation_and_names(self, f):
        from defuqumat.paw.symmetry import harmonic_rotation_matrices

        if self.spinors:
            raise NotImplementedError(
                "the rotation of a spinor onsite block is not implemented: the spin would have "
                "to turn with the orbital (an SU(2) matrix beside D), which this does not carry")
        d_of_l = harmonic_rotation_matrices(f[None], _LMAX)
        keys = self.radial if self.radial else (None,) * len(self.indices)
        n = len(self.indices)
        pieces = []                        # (first input row, rows of M, names, key)
        for key in dict.fromkeys(keys):
            group = [i for i, k in enumerate(keys) if k == key]
            c = self.angular[group]                       # (ng, 16)
            weight = np.array([[np.abs(row[l * l:(l + 1) ** 2]).max() for l in range(_LMAX + 1)]
                               for row in c])             # (ng, lmax + 1)
            shells = [l for l in range(_LMAX + 1) if weight[:, l].max() > 1.0e-8]
            size = sum(2 * l + 1 for l in shells)
            if size != len(group):
                raise ValueError(
                    f"the functions on atom {self.atom + 1} ({self.symbol}) with one radial part "
                    f"are {len(group)} functions of the shells l = {shells}, which hold {size}: "
                    "a block in other axes needs whole shells (give 'd', not a part of it)")
            b = np.zeros((size, _NHARM))
            j = 0
            for l in shells:
                b[j:j + 2 * l + 1, l * l:(l + 1) ** 2] = _standard(l) @ d_of_l[l][0]
                j += 2 * l + 1
            mg = b @ c.T                                  # (size, ng)
            error = np.abs(mg @ mg.T - np.eye(size)).max()
            if error > _SPAN_TOL:
                raise ValueError(
                    f"the functions on atom {self.atom + 1} ({self.symbol}) are not a whole "
                    f"shell of the l = {shells} harmonics (|M M^T - 1| = {error:.1e}), so the "
                    "block cannot be put in other axes by a change of basis")
            prefix = self._prefix(group)
            j = 0
            for l in shells:
                # the shell goes where its first function was in the input
                first = min(group[r] for r in range(len(group)) if weight[r, l] > 1.0e-8)
                row = np.zeros((2 * l + 1, n))
                row[:, group] = mg[j:j + 2 * l + 1]
                pieces.append((first, row, [prefix + name for name in W90_NAMES[l]], key))
                j += 2 * l + 1
        pieces.sort(key=lambda piece: piece[0])
        m = np.vstack([piece[1] for piece in pieces])
        names = [name for piece in pieces for name in piece[2]]
        radial = [piece[3] for piece in pieces for _ in piece[2]]
        return m, tuple(names), tuple(radial)

    def _prefix(self, group) -> str:
        """The shell part of a pseudo-atomic label (``3D:``), kept on the new names."""
        label = self.labels[group[0]]
        return label.split(":")[0] + ":" if ":" in label else ""
