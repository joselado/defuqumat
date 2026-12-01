"""The transport of a converged spin-spiral state from ``q`` to ``q'``, rigid atomic moments.

The convention is derived and measured in
``notes/spin-orbital/stage6/TRANSPORT.md``; this module is its table, written
once. The three mixed objects of a spiral live in two frames:

* **the density** is in the frame that turns with ``q`` (``scf/density.py``):
  ``m'_+ = rho[1] + i rho[2] = 2 conj(U_up) U_dn`` of the periodic parts, and
  the laboratory pair is ``m_+ = m'_+ exp(-i q.r)``. An atom whose moment is
  rigid in the laboratory has ``m'_+ = |m| exp(i phi'_a) exp(+i q.(r - tau_a - R))``
  near the image ``tau_a + R``;
* **``becsum`` and ``ns``** are laboratory values of the atom at its *stored*
  position ``tau_a``: the projections carry the structure factor
  ``exp(-i (k + G).tau_a)`` with the up component on ``k + q/2`` and the down
  on ``k - q/2`` (``pseudo/projectors.py``, ``pseudo/atomic.py``), so the
  spin-flip products ``M_+ = becsum[1] + i becsum[2]`` and ``ns[1] = sum w
  conj(p_up) p_dn`` (packed pair index ``2*0 + 1``, ``hubbard/occupations.py``)
  carry ``exp(i (phi'_a - q.tau_a))``. ``ns[2]`` is ``ns[1]`` daggered.

What "rigid" holds is ``phi'_a``, the turning-frame angle at the centre of each
atom -- the angle ``angle2``, ``STARTING_MOMENTS``, the atomic constraint and
``site_moments`` name. So the state at ``q' = q + dq`` is

* ``rho[0]``, ``rho[3]`` unchanged, ``m'_+ -> F(r) m'_+`` with
  ``F ~ exp(+i dq.(r - tau_a - R))`` near each atom and image;
* ``M_+ -> M_+ exp(-i theta_a)`` with ``theta_a = 2 pi dq . x_a`` (``x_a`` the
  stored crystal position, not folded), which on the real arrays is the turn of
  ``(becsum[1], becsum[2])`` by ``-theta_a``; ``becsum[0]``, ``becsum[3]``
  unchanged;
* ``ns[1] -> ns[1] exp(-i theta_a)``, ``ns[2] -> ns[2] exp(+i theta_a)``,
  ``ns[0]``, ``ns[3]`` unchanged.

**Why ``F`` is built from atomic weights and not a plane wave.**
``exp(i dq.(r - tau_a))`` on the cell ``[0, 1)^3`` is not periodic: it jumps by
``exp(i dq.a_i)`` at a cell face, the face does not move with the atoms, and an
atom near it gets the wrong phase on its far side (0.344 against 0.030 for the
smooth change over one grid step, hydrogen chain at ``dq = 0.06``,
TRANSPORT.md). With Gaussian weights ``g(d) = exp(-|d|^2 / w^2)`` centred on every
atom and every image,

    F(r) = sum_{a,R} g(d_aR) exp(+i dq.d_aR) / sum_{a,R} g(d_aR),   d_aR = r - tau_a - R,

is lattice periodic for any ``dq``, does not depend on which image of an atom
is stored, moves with a common translation of the atoms, and has ``|F| <= 1``,
so ``|m| <= n`` is kept at every point. Between atoms it averages two phases and
its modulus drops (``cos(dq.a / 2)`` halfway between an atom and its image),
which is what a sum of rigid atomic moments does in the interstitial. It is
built in real space, by a direct sum over the images, with the weights taken
relative to the nearest image at each point (:func:`transport_factor`): a
reciprocal-space build would divide two Fourier sums that are both at round-off
far from the atoms, which is where a cell with vacuum lives.

**The copy is not the frozen state for the site objects.** For the density the
copy is the state at frozen periodic parts ``U``, which is what ``dE/dq`` holds
(``forces/spiral.py``). For ``becsum`` and ``ns`` it is not: at frozen ``U`` the
projectors move to the new spheres and the spin-flip product turns by
``exp(-i dq.tau_a)`` at zeroth order in the size of the atom. Measured on the
PAW oxygen chain (TRANSPORT.md, part B): without the site phase the one-iteration
energy at ``q'`` changes by 2.5e-4 Ry under a common translation of the atoms,
a quarter of ``E(q') - E(q)``, and with it by 1.4e-14 Ry.

What is not transported: the wavefunctions (a scan pads every point to one
width, so they can cross as a span, but on spheres centred elsewhere), and the
kinetic energy density of a meta-GGA, whose transverse part pairs gradients of
the two components and whose rule is not derived; a continuation that applies
the transport drops ``tau`` (:func:`~defuqumat.scf.continuation.carried_tau`).

This is a host-side, one-shot operation on a starting guess, so it is NumPy and
not differentiated; the arrays come back in the dtype they came in.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "TRANSPORT_WIDTH",
    "SpiralTransport",
    "site_angles",
    "transport_factor",
    "transport_density",
    "transport_becsum",
    "transport_ns",
    "transport_spiral_state",
]

#: Width ``w`` of the Gaussian weight ``exp(-|d|^2 / w^2)`` of each atom, bohr.
#: TRANSPORT.md measured 1 and 2 bohr on the hydrogen chain: the transported
#: transverse density was 7.2e-3 and 9.5e-3 of its norm from the converged one at
#: ``q'`` with the length change scaled out (the copy 3.68e-2), so the narrower one.
TRANSPORT_WIDTH = 1.0

#: Two wavevectors closer than this, in lattice units, are one: no transport, so
#: the state crosses bit for bit and the span is kept. A wavevector written as
#: ``0.25 + 0.06`` and one written as ``0.31`` differ in the last digit, and an exact
#: comparison would transport between them and drop the span for nothing.
SAME_Q = 1.0e-10

#: An image is summed while its weight is above ``exp(-IMAGE_REACH^2)`` of the
#: nearest image's at that point: 2.3e-16, so a dropped image changes ``F``
#: below round-off.
IMAGE_REACH = 6.0


@dataclass(frozen=True)
class SpiralTransport:
    """What a transport from ``q`` to ``q + dq`` needs to know about the cell.

    ``positions`` are the **stored** crystal positions of the source run, not
    folded into the cell: the site phase of ``becsum`` and ``ns`` is measured
    from them (a folded position puts ``exp(-i q.R)`` on the site objects,
    3.9e-3 Ry for one atom stored one lattice vector away, TRANSPORT.md).
    """

    #: ``(3,)`` ``q' - q`` in lattice coordinates, as ``spiral_q``.
    dq: tuple
    #: ``(nat, 3)`` stored crystal positions.
    positions: np.ndarray
    #: ``(3, 3)`` lattice vectors in bohr, as rows (``Cell.at``).
    lattice: np.ndarray
    width: float = TRANSPORT_WIDTH

    @property
    def is_identity(self) -> bool:
        return float(np.max(np.abs(np.asarray(self.dq, dtype=float)))) < SAME_Q

    @property
    def angles(self) -> np.ndarray:
        return site_angles(self.positions, self.dq)

    @classmethod
    def between(cls, system, q_from, q_to, width: float = TRANSPORT_WIDTH):
        """The transport of ``system``'s state from ``q_from`` to ``q_to``."""
        dq = (np.asarray(q_to, dtype=float).reshape(3)
              - np.asarray(q_from, dtype=float).reshape(3))
        positions = np.asarray(system.structure.positions_crystal(system.cell),
                               dtype=float).reshape(-1, 3)
        lattice = np.asarray(system.cell.at, dtype=float)
        return cls(dq=tuple(float(x) for x in dq), positions=positions,
                   lattice=lattice, width=float(width))


def site_angles(positions, dq) -> np.ndarray:
    """``theta_a = 2 pi dq . x_a`` per atom, from stored crystal positions."""
    positions = np.asarray(positions, dtype=float).reshape(-1, 3)
    return 2.0 * np.pi * positions @ np.asarray(dq, dtype=float).reshape(3)


def _image_range(lattice, reach: float) -> list[np.ndarray]:
    """The lattice vectors (crystal) of every image within ``reach`` of some point of the cell.

    Along lattice direction ``i`` the planes of the cell are ``1 / |b_i|``
    apart (``b`` the reciprocal vectors over ``2 pi``), so ``ceil(reach |b_i|)
    + 1`` cells on each side cover it, the extra one for an atom anywhere in its
    cell and a point anywhere in the home cell.
    """
    reciprocal = np.linalg.inv(lattice).T          # rows b_i / (2 pi)
    counts = [int(np.ceil(reach * np.linalg.norm(b))) + 1 for b in reciprocal]
    return [np.array([i, j, k], dtype=float)
            for i in range(-counts[0], counts[0] + 1)
            for j in range(-counts[1], counts[1] + 1)
            for k in range(-counts[2], counts[2] + 1)]


def transport_factor(shape, transport: SpiralTransport, sign: float = 1.0) -> np.ndarray:
    """``F(r)`` on the FFT grid ``shape``, complex128, ``|F| <= 1``.

    **The weights are taken relative to the nearest image at each point**,
    ``exp(-(|d|^2 - d_min^2) / w^2)``, accumulated as a running log-sum-exp so
    that nothing underflows to 0/0: it is the same ``F`` (a common factor of
    numerator and denominator), and far from every atom, in a vacuum, ``F`` is
    the phase of the nearest atoms. An absolute cut on the weight is wrong for
    the same reason: where every weight is small it changes ``F`` by order one
    (measured: 0.15 on the hydrogen chain's cell, at points far from the chain).
    The images summed are those within ``sqrt(d_min^2 + (IMAGE_REACH w)^2)`` of
    some point, so a dropped one weighs below ``exp(-IMAGE_REACH^2)`` of the
    nearest.

    ``sign = -1`` builds the conjugate factor ``exp(-i dq.d)``; it exists for the
    tests that show the transport tells the two apart, and nothing else uses it.
    """
    lattice = np.asarray(transport.lattice, dtype=float)
    dq = np.asarray(transport.dq, dtype=float)
    width2 = float(transport.width) ** 2
    axes = [np.arange(n, dtype=float) / n for n in shape]
    x = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)      # (n1, n2, n3, 3)
    r = x @ lattice                                                # bohr
    # exp(i s dq.(x - c)) = exp(i s dq.x) exp(-i s dq.c): one grid factor for
    # every image, and a number per image.
    wave = np.exp(sign * 2j * np.pi * (x @ dq))
    # Fold each atom into the cell for the image search only: ``F`` is a sum
    # over all images, so which image is stored does not change it.
    homes = np.asarray(transport.positions, dtype=float).reshape(-1, 3)
    homes = homes - np.floor(homes)

    def distance2(centre):
        return np.sum((r - centre @ lattice) ** 2, axis=-1)

    # An upper bound on the distance from any point to the nearest image of
    # each atom, from the 27 images around the cell (``x - home`` is inside
    # ``(-1, 1)^3``), sets how far the images have to be summed.
    neighbours = _image_range(lattice, 0.0)
    farthest = 0.0
    for home in homes:
        nearest = np.min([distance2(home + s) for s in neighbours], axis=0)
        farthest = max(farthest, float(np.sqrt(np.max(nearest))))
    reach = farthest + IMAGE_REACH * np.sqrt(width2)
    # An image whose centre is farther than ``reach`` from every point of the
    # cell is skipped: the cell lies inside the sphere of its circumradius
    # about its centre.
    middle = 0.5 * np.ones(3) @ lattice
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)],
                       dtype=float) @ lattice
    circumradius = float(np.max(np.linalg.norm(corners - middle, axis=1)))

    lowest = np.full(tuple(shape), np.inf)
    numerator = np.zeros(tuple(shape), dtype=complex)
    denominator = np.zeros(tuple(shape))
    for home in homes:
        for shift in _image_range(lattice, reach):
            centre = home + shift
            if np.linalg.norm(centre @ lattice - middle) > reach + circumradius:
                continue
            d2 = distance2(centre)
            new_lowest = np.minimum(lowest, d2)
            # ``lowest`` is infinite at the first image only, where the sums
            # are zero and the rescale is ``exp(-inf) = 0``.
            rescale = np.exp(-(lowest - new_lowest) / width2)
            weight = np.exp(-(d2 - new_lowest) / width2)
            phase = np.exp(-sign * 2j * np.pi * float(centre @ dq))
            numerator = numerator * rescale + (weight * phase) * wave
            denominator = denominator * rescale + weight
            lowest = new_lowest
    return numerator / denominator


def transport_density(density, transport: SpiralTransport, factor=None):
    """``(4, n1, n2, n3)`` turning-frame density with ``m'_+ -> F m'_+``."""
    if transport.is_identity:
        return density
    values = np.asarray(density)
    if values.shape[0] != 4:
        raise ValueError(
            f"a spiral density has four components (n, m'_x, m'_y, m_z); got "
            f"{values.shape[0]}")
    if factor is None:
        factor = transport_factor(values.shape[1:], transport)
    pair = (values[1] + 1j * values[2]) * factor
    out = np.array(values, copy=True)
    out[1], out[2] = pair.real, pair.imag
    return _like(out, density)


def transport_becsum(becsum, species_atoms, transport: SpiralTransport) -> tuple:
    """Each species' ``(4, nat_t, nh, nh)`` ``becsum`` with ``M_+ -> M_+ exp(-i theta_a)``.

    ``species_atoms[t]`` lists the atom of each row of species ``t``
    (``AugmentationSetup.species_atoms``), so the angle of row ``j`` is the one
    of atom ``species_atoms[t][j]``. ``None`` entries pass through.
    """
    becsum = tuple(becsum or ())
    if transport.is_identity or not becsum:
        return becsum
    angles = transport.angles
    out = []
    for values, atoms in zip(becsum, species_atoms):
        if values is None:
            out.append(None)
            continue
        block = np.asarray(values)
        if block.shape[0] != 4:
            raise ValueError(
                f"a spiral becsum has four components; got {block.shape[0]}")
        if block.shape[1] != len(atoms):
            raise ValueError(
                f"becsum has {block.shape[1]} rows for a species of "
                f"{len(atoms)} atoms")
        theta = angles[np.asarray(atoms, dtype=int)][:, None, None]
        cos, sin = np.cos(theta), np.sin(theta)
        turned = np.array(block, copy=True)
        # (b1 + i b2) exp(-i theta): b1 -> cos b1 + sin b2, b2 -> -sin b1 + cos b2.
        turned[1] = cos * block[1] + sin * block[2]
        turned[2] = -sin * block[1] + cos * block[2]
        out.append(_like(turned, values))
    return tuple(out)


def transport_ns(ns, slot_atoms, transport: SpiralTransport):
    """Spinor ``(4, nslot, ld, ld)`` ``ns`` with ``ns[1] exp(-i theta_a)``, ``ns[2]`` the conjugate.

    ``slot_atoms[s]`` is the atom of slot ``s`` (``HubbardSetup.atoms``).
    """
    if ns is None or transport.is_identity:
        return ns
    values = np.asarray(ns)
    if values.shape[0] != 4:
        raise ValueError(
            f"a spiral ns has four spin pairs (uu, ud, du, dd); got {values.shape[0]}")
    if values.shape[1] != len(slot_atoms):
        raise ValueError(
            f"ns has {values.shape[1]} slots for {len(slot_atoms)} correlated atoms")
    theta = transport.angles[np.asarray(slot_atoms, dtype=int)][:, None, None]
    phase = np.exp(-1j * theta)
    out = np.array(values, copy=True)
    out[1] = values[1] * phase
    out[2] = values[2] * np.conj(phase)
    return _like(out, ns)


def transport_spiral_state(density, becsum, ns, transport: SpiralTransport, *,
                           species_atoms=(), slot_atoms=()):
    """``(density, becsum, ns)`` carried by ``transport``; each may be empty."""
    return (
        None if density is None else transport_density(density, transport),
        transport_becsum(becsum, species_atoms, transport),
        transport_ns(ns, slot_atoms, transport),
    )


def _like(values: np.ndarray, reference):
    """``values`` as the array type and dtype of ``reference``."""
    dtype = getattr(reference, "dtype", values.dtype)
    if isinstance(reference, np.ndarray):
        return values.astype(dtype, copy=False)
    import jax.numpy as jnp

    return jnp.asarray(values, dtype=dtype)
