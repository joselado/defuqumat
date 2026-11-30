"""The exchange ``J_ab(q)`` from the static transverse susceptibility and site fields.

The check of the Wannier force theorem (:mod:`defuqumat.workflows.exchange`) that shares no
machinery with it: no Wannier function, the states of a fixed-density solve, and the site
of an atom defined in real space by the weight of
:func:`~defuqumat.scf.locals.build_local_regions` (one inside ``r_m``, falling linearly
to zero at ``1.2 r_m``, the spheres disjoint), as arXiv:2204.04169 does it (its Eqs. 38,
41 and 42). The exchange field of atom ``a`` at ``q`` is ``sum_R exp(-i q.R)
B_a(r - R)`` with ``B_a = w_a B_xc``, the Bloch sum of the turned blocks of the Wannier
route, and its coefficients in the ``exp(-i (q + G).r)`` expansion that
``transverse_response`` uses are

    beta_a(G) = (1/N) sum_r w_a(r) B_xc(r) exp(i q.(tau_a + d_a(r))) exp(i G.r),

``d_a(r)`` the vector from the atom to the point (the weight is zero beyond ``1.2 r_m``,
so it is unique) and ``tau_a`` the position as stored, which defines the home cell of the
atom on both routes. Under a Hubbard U the vector carries the Hubbard channel too:
``hubbard_field`` on the pairs of the slots of atom ``a``, zero on the others, with no
phase, since the atomic orbitals carry the Bloch sum of an orbital at its own position
(arXiv:2507.11374 adds the same term to its site vertex, Eqs. B9 and B11). Then

    X_ab(q) = -Omega conj(beta_a^+ X_0(q, 0) beta_b),        J_ab(q) = s_a s_b X_ab(q),

in Ry, each pair once, ``Omega`` the cell volume. The factor follows from the identity
:func:`~defuqumat.tddft.spinkernel.goldstone_residual` states, ``X_0 B = m``: the row
sum over the whole field is ``-Omega beta_a^+ m = -M_a``, ``M_a = int w_a B_xc m`` (plus
the Hubbard term), the ``-M_a`` of the closure of the Wannier model.

**This is a measurement, not an identity**: a weight in real space on ``B_xc`` is not
the onsite block of an orbital basis, and the response keeps ``nbnd`` bands and a sphere
cut at ``ecut_response``. Host-side NumPy over a computed ``X_0``; the vectors are
``n_site (nm + n_hub)`` complex numbers per ``q``.
"""

from __future__ import annotations

import numpy as np

__all__ = ["site_weights", "site_vectors", "site_energies", "exchange_from_response"]


def site_weights(calculation, sites, regions=None):
    """``(w, d)``: the weight of each site on the dense grid, ``(ns, n1, n2, n3)``, and the
    crystal vector from the atom to each grid point, ``(ns, n1, n2, n3, 3)`` (zero where
    the weight is zero). ``regions`` defaults to ``calculation.local_regions()``."""
    from defuqumat.scf.locals import _grid_points

    regions = calculation.local_regions() if regions is None else regions
    grid = tuple(int(n) for n in regions.grid)
    cell = calculation.system.cell
    at = np.asarray(cell.at, dtype=float)
    positions = np.asarray(calculation.system.structure.positions_crystal(cell)) % 1.0
    points = _grid_points(grid)
    if getattr(regions, "owner", None) is not None:
        owner = np.asarray(regions.owner).ravel()
        taper = np.asarray(regions.taper).ravel()
        weights = np.stack([np.where(owner == a, taper, 0.0) for a in sites])
    else:
        weights = np.asarray(regions.weights).reshape(regions.nat, -1)[list(sites)]
    shifts = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])
    vectors = np.zeros((len(sites), len(points), 3))
    for i, a in enumerate(sites):
        live = np.flatnonzero(weights[i] > 0.0)
        d = points[live] - positions[a]
        d -= np.rint(d)
        candidates = d[:, None, :] + shifts[None]
        norms = np.linalg.norm(candidates @ at, axis=2)
        vectors[i, live] = candidates[np.arange(len(live)), np.argmin(norms, axis=1)]
    return weights.reshape((len(sites),) + grid), vectors.reshape((len(sites),) + grid + (3,))


def site_vectors(calculation, density, chi0, q, sites, ns=None, regions=None) -> np.ndarray:
    """``(n_site, nm [+ n_hub])``: ``beta_a`` of each site on ``chi0``'s channels."""
    from defuqumat.tddft.spinkernel import exchange_field, hubbard_field

    field = np.asarray(exchange_field(calculation, density))
    grid = np.asarray(field.shape)
    weights, vectors = site_weights(calculation, sites, regions)
    cell = calculation.system.cell
    tau = np.asarray(calculation.system.structure.positions_crystal(cell), dtype=float)
    miller = np.asarray(chi0.sphere.miller) % grid
    q = np.asarray(q, dtype=float)
    out = []
    hub = None
    if chi0.hubbard:
        if ns is None:
            raise ValueError("the site vectors of a run with a Hubbard U need ns = scf_result.ns")
        hub = np.asarray(hubbard_field(calculation, ns, chi0))
        slots = np.asarray(chi0.hubbard, dtype=int).reshape(-1, 3)[:, 0]
        slot_atoms = np.asarray(calculation.hubbard.atoms)[slots]
    for i, a in enumerate(sites):
        phase = np.exp(2j * np.pi * ((tau[a] + vectors[i]) @ q))
        u = weights[i] * field * phase
        coefficients = np.conj(np.fft.fftn(np.conj(u))) / float(np.prod(grid))
        beta = coefficients[miller[:, 0], miller[:, 1], miller[:, 2]]
        if hub is not None:
            beta = np.concatenate([beta, np.where(slot_atoms == a, hub, 0.0)])
        out.append(beta)
    return np.array(out)


def site_energies(calculation, density, sites, ns=None, chi0=None, regions=None) -> np.ndarray:
    """``M_a = int w_a B_xc m d^3r`` (plus ``Omega sum_p hubbard_field_p hubbard_moment_p``
    on the pairs of the atom's slots when ``chi0`` has a Hubbard channel), Ry."""
    from defuqumat.tddft.spinkernel import (
        collinear_channels,
        exchange_field,
        hubbard_field,
        hubbard_moment,
    )

    field = np.asarray(exchange_field(calculation, density))
    channels = np.asarray(collinear_channels(calculation, density))
    m = channels[0] - channels[1]
    weights, _ = site_weights(calculation, sites, regions)
    volume = float(calculation.system.cell.volume)
    out = np.array([volume * np.mean(w * field * m) for w in weights])
    if chi0 is not None and chi0.hubbard:
        hub = np.asarray(hubbard_field(calculation, ns, chi0))
        mom = np.asarray(hubbard_moment(calculation, ns, chi0))
        slots = np.asarray(chi0.hubbard, dtype=int).reshape(-1, 3)[:, 0]
        slot_atoms = np.asarray(calculation.hubbard.atoms)[slots]
        for i, a in enumerate(sites):
            out[i] += volume * float(np.real(np.sum(np.where(slot_atoms == a, hub * mom, 0.0))))
    return out


def exchange_from_response(chi0, vectors, volume, index: int = 0, conjugate: bool = True):
    """``X_ab(q) = -Omega conj(beta_a^+ X_0 beta_b)``, ``(n_site, n_site)`` complex, Ry;
    ``J = s_a s_b X``. ``conjugate=False`` drops the conjugation, for the check that a
    generic ``q`` with ``a != b`` sees it."""
    x0 = np.asarray(chi0.x[index])
    m = np.einsum("ag,gh,bh->ab", np.conj(vectors), x0, vectors)
    return -volume * (np.conj(m) if conjugate else m)
