"""The 2D Coulomb cutoff of ``pw.x``: ``assume_isolated = '2D'``.

A slab in a periodic cell interacts with its own images along z. The cutoff
removes that interaction by replacing ``1/r`` with ``1/r`` truncated at
``|z| > lz``, with ``lz`` half the height of the cell, so a charge sees the
charges of its own layer and of the in-plane images and nothing across the
vacuum. The Fourier transform of the truncated interaction is the 3D kernel
times

    v(G) = 1 - exp(-|G_par| lz) cos(G_z lz),

and on the cell's own G set ``G_z lz = pi n``, so the cosine is ``(-1)^n``.
Transcribed from ``PW/src/Coul_cut_2D.f90``; the method is

    T. Sohier, M. Calandra and F. Mauri, "Density functional perturbation
    theory for gated two-dimensional heterostructures: Theoretical developments
    and application to flexural phonons in graphene", Phys. Rev. B 96, 075448
    (2017), arXiv:1705.04973, Eqs. (24), (32) to (34) and (46).

**Where the factor goes.** Into every Coulomb kernel of the ground state and
nowhere else, as in ``pw.x``: the Hartree potential and energy
(:func:`defuqumat.scf.potential.hartree`, ``cutoff_hartree``), the long-range
part of the local pseudopotential
(:func:`defuqumat.pseudo.formfactors.local_potential_of_g`, ``cutoff_lr_Vloc``)
and the reciprocal Ewald sum (:mod:`defuqumat.scf.ewald`, ``cutoff_ewald``). The
estimate ``dr2`` that ``conv_thr`` is compared with stays ``1/G^2``, as QE's
``rho_ddot`` does. The forces and the stress are ``grad`` of the energy, so they
follow with nothing written: QE's ``cutoff_force_*`` and ``cutoff_stres_*`` are
the derivative of the same three terms.

**``lz`` is a constant of the run.** It is set once from the cell the run
starts with (or from ``System.cutoff_2d_lz``) and the strain derivative is taken
at fixed ``lz``. That is the convention of ``pw.x``'s stress: its ``1 - beta``
factor is ``d/d eps`` of ``v(G)/G^2`` with ``lz`` held, and the ``zz`` component
has no extra term because ``d cos(G_z lz)/d G_z = -lz sin(pi n) = 0``.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from defuqumat.basis.gvectors import modulus

__all__ = ["cutoff_factor", "cutoff_lz_of", "require_a_2d_cell", "refuse_cutoff_2d",
           "ASSUME_ISOLATED"]

#: ``assume_isolated`` values that run here, canonical spelling first. QE's
#: ``input.f90`` matches ``'2D'`` exactly (a ``SELECT CASE`` on the trimmed
#: string); the lower-case form is what :func:`canonical_assume_isolated` keeps.
ASSUME_ISOLATED = ("none", "2d")

#: The largest ``lz`` admitted, as a fraction of the cell height: ``c/2`` is
#: ``pw.x``'s value, and the margin is for a cell compressed by a finite
#: difference with ``lz`` held at the uncompressed ``c/2``.
_LZ_MAX_FRACTION = 0.51

#: How far from the plane ``a1`` and ``a2`` may lean, in bohr. ``cutoff_fact``
#: tests ``|at(3,i)| > 1e-8`` in units of ``alat``.
_PLANE_TOLERANCE = 1.0e-8


def cutoff_factor(gcart: jnp.ndarray, lz: float) -> jnp.ndarray:
    """``v(G) = 1 - exp(-|G_par| lz) cos(G_z lz)`` for cartesian ``G`` in 1/bohr.

    ``|G_par|`` goes through :func:`~defuqumat.basis.gvectors.modulus`, whose
    derivative at the origin is zero rather than ``0 * inf``. Every G along z
    has ``G_par = 0``, so without it the stress would be NaN; a zero there is
    QE's own choice (``beta = 0`` when ``Gp < eps8`` in every
    ``cutoff_stres_*``), the mean of the two one-sided derivatives of
    ``exp(-|G_par| lz)``.
    """
    gpar = modulus(gcart[..., :2])
    return 1.0 - jnp.exp(-gpar * lz) * jnp.cos(gcart[..., 2] * lz)


def cutoff_lz_of(cell) -> float:
    """``pw.x``'s ``lz = at(3,3) alat / 2``: half the height of the cell, in bohr."""
    return 0.5 * float(np.asarray(cell.at)[2, 2])


def require_a_2d_cell(cell, pseudos=(), lz: float | None = None) -> float:
    """The checks ``pw.x`` makes before it uses the cutoff, and one it does not.

    Returns ``lz``. Host-side: it reads the cell as numbers, so it runs where
    the run is built and never inside a traced strain.

    * ``a1`` and ``a2`` in the xy plane. ``cutoff_fact`` only *prints* "2D CODE
      WILL NOT WORK" and runs on; here it is an error, since the factor is then
      the transform of a cut along the wrong axis.
    * ``a3`` along z. ``pw.x`` does not test it. With ``a3`` tilted, ``b1`` and
      ``b2`` gain a z component and ``G_z lz`` is no longer ``pi n``, so the
      factor is not the transform of a truncation at ``|z| = lz`` on that
      lattice; nothing in the reference covers it.
    * ``lz`` at least the radius of every pseudopotential mesh (``r(msh)``,
      10 bohr), ``init_vloc``'s own stop: the short-range part of the local
      potential is integrated out to that radius and would cross the cut.
    """
    at = np.asarray(cell.at, dtype=float)
    for i in (0, 1):
        if abs(at[i, 2]) > _PLANE_TOLERANCE * float(cell.alat):
            raise NotImplementedError(
                f"assume_isolated = '2D' needs the layer in the xy plane: lattice "
                f"vector a{i + 1} = {at[i].tolist()} bohr has a z component. pw.x "
                "prints '2D CODE WILL NOT WORK, 2D MATERIAL NOT IN X-Y PLANE' "
                "(Coul_cut_2D.f90) and runs on; here it is an error")
    if np.hypot(at[2, 0], at[2, 1]) > _PLANE_TOLERANCE * float(cell.alat):
        raise NotImplementedError(
            f"assume_isolated = '2D' needs a3 along z, and a3 = {at[2].tolist()} "
            "bohr: with a tilted a3 the reciprocal vectors b1, b2 gain a z "
            "component, G_z lz is no longer a multiple of pi, and the factor "
            "1 - exp(-|G_par| lz) cos(G_z lz) is not the truncated Coulomb "
            "interaction on this lattice. Write the cell with a3 = (0, 0, c)")
    if at[2, 2] <= 0.0:
        raise NotImplementedError(
            "assume_isolated = '2D' needs a3 pointing along +z")
    lz = cutoff_lz_of(cell) if lz is None else float(lz)
    if lz > _LZ_MAX_FRACTION * float(at[2, 2]):
        raise ValueError(
            f"assume_isolated = '2D': lz = {lz:.4f} bohr is more than "
            f"{_LZ_MAX_FRACTION} of the cell height {float(at[2, 2]):.4f} bohr. A cut "
            "beyond c/2 reaches the periodic copies of the layer, which is what it is "
            "there to remove. System.cutoff_2d_lz exists to hold lz across the small "
            "strains of a finite difference, where it is c/2 of the unstrained cell")
    for pseudo in pseudos:
        radius = float(np.asarray(pseudo.r)[pseudo.msh - 1])
        if radius > lz:
            raise ValueError(
                f"assume_isolated = '2D': the cutoff lz = {lz:.4f} bohr (half the "
                f"cell height) is smaller than the radius {radius:.4f} bohr of the "
                f"radial mesh of {pseudo.element}. pw.x stops here too "
                "('2D cutoff smaller than pseudo cutoff radius: increase "
                "interlayer distance', init_vloc.f90); make the cell taller")
    return lz


def refuse_cutoff_2d(owner, quantity: str, missing: str) -> None:
    """Stop when ``owner`` (a ``Calculation`` or a ``System``) runs with the cutoff.

    For the consumers whose Coulomb kernel is not cut: each states what it
    would take, so the refusal names a term rather than a feature.
    """
    system = getattr(owner, "system", owner)
    if getattr(system, "assume_isolated", "none") == "2d":
        raise NotImplementedError(
            f"{quantity} with the 2D Coulomb cutoff (assume_isolated = '2D') is "
            f"not implemented: {missing}")
