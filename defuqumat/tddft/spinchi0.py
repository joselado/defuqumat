"""The transverse Kohn-Sham spin susceptibility ``X_0^{+-}(q, omega)_{GG'}``.

``PLAN.md`` P63, and the collinear corner of Elk's ``genspchi0.f90``. This is
the object whose pole, once the exchange-correlation kernel has enhanced it, is
the **magnon**.

**For a collinear ground state the 4x4 spin-density response block-diagonalises
and the transverse block decouples**, which is what makes this a plain matrix
in ``(G, G')`` rather than the ``(4 ngrf)^2`` object Elk carries for the general
case. ``tfm2213`` says so: with the local axis along ``z``, every charge-spin
and off-diagonal spin-spin entry of its kernel vanishes and the ``xx`` and
``yy`` entries are equal. Three consequences, each of which *removes* machinery
that :mod:`defuqumat.tddft.chi0` needs:

* **No Coulomb.** The Hartree term belongs to the charge channel alone -- Elk
  adds the regularised interaction to the ``(1,1)`` element only -- so nothing
  is symmetrised with ``sqrt(v)``, there is no ``1/q^2``, and ``G = 0`` is an
  ordinary entry of the matrix rather than a direction-resolved 3x3 head.
* **No velocity operator.** The optical limit is what needed ``dH/dk``; a
  transverse susceptibility is finite and nonzero at ``q = 0``, that being the
  Goldstone mode.
* **No new k-set.** ``q`` is restricted to a difference of two k-points of the
  grid, so ``k + q`` is already in it and the down states the sum needs are the
  ones already computed, read through a permutation. What is left of the
  ``k + q`` problem is an **umklapp shift** of the gather index, which is the
  zone-edge shift ``u_{k+b}(G) = u_k(G+b)`` that :mod:`defuqumat.topology` already
  lives on.

**What is stored is ``X_0 = delta m^- / delta B^-``**, the response of the
magnetization to a transverse field in the pairing ``(v, B)`` conjugate to
``(n, m)`` -- so ``E`` contains ``int (v n + B m)`` and ``v_up = v + B``. In
terms of the bare Adler-Wiser sum over the off-diagonal block of the density
matrix that is a **factor of two**, because ``rho_{up,dn} = m^-/2`` and
``V_{up,dn} = B^-``. Getting it wrong moves the magnon by a factor of two and
nothing about the spectrum looks wrong; the Goldstone identity below is what
catches it.

    X_0(G, G', omega) = (2/Omega) sum_k sum_{nm}
        (f_{nk,up} - f_{m k+q,dn}) conj(M_G) M_G'
        / (omega + eps_{nk,up} - eps_{m k+q,dn} + i eta)

    M_G = <psi_{nk,up}| e^{-i(q+G).r} |psi_{m k+q,dn}>

**Both members of every band pair are summed, and only one ordering.** Unlike
the charge channel, ``+-`` is not symmetric under exchanging the pair: the
reversed pair belongs to ``X^{-+}``, which is a different function with its pole
at the opposite sign of ``omega``. So the pole of a given majority direction is
found at one sign of ``omega`` only, and looking at the other and finding
nothing is not a bug (:func:`transverse_response` takes ``flip`` for that).

**The pairs are all ``nbnd x nbnd``, not occupied times empty**, which is also
why the metal refusal of the charge channel does not transfer. There the
argument is that ``f_i - f_j`` kills the ``i = j`` term and the intraband
response is lost; here the two members of a pair are in *different spin
channels*, ``f_{n,up} - f_{n,dn}`` does not vanish, and that term is the Stoner
continuum. A ferromagnetic metal is the point of this feature, not an
exclusion.

**The degenerate pair is a ``0/0`` and is not left to the broadening.** Where
``eps_{n,up} = eps_{m,dn}`` the weight is the derivative of the occupation with
respect to energy, which is the smearing function itself -- zero to machine
precision for a gapped system and the intraband weight for a metal. Relying on
a finite ``eta`` to hide the division silently drops that term from the
spectrum instead of computing it.

**Cost.** One transform per band pair per k-point, and the matrix is
``nw nm^2`` complex. With the pair axis walked one *up* band at a time the
working set is ``nbnd`` grid-sized fields rather than ``nbnd^2`` of them, which
is what makes an eighteen-band transition metal fit. **The k axis is walked a
chunk at a time** (:mod:`defuqumat.response.walk`): a chunk's majority states at
``k`` and minority states at ``k + q`` cross to the device, with their
projections on an augmented dataset built on their own rows, and the next chunk
follows. The chunk is the calculation's ``k_batch`` and moves the matrix at
round-off, through the order of the k sum.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from defuqumat.basis.fft import g_to_r, r_to_g
from defuqumat.batching import map_k, sum_bands, sum_k
from defuqumat.response.walk import (
    chunk_size, padded, row_leaves, store_rows, walk, with_rows,
)
from defuqumat.scf.occupations import smearing_order, w0gauss
from defuqumat.scf.whole_sphere import unfold_gamma_states
from defuqumat.system.kpoints import is_reduced

__all__ = [
    "SpinSphere",
    "SpinChiZero",
    "spin_response_sphere",
    "transverse_response",
    "require_a_transverse_regime",
    "larmor_frequency",
    "hubbard_pairs",
    "commensurate_shift",
    "occupation_slope",
]

#: How close two crystal coordinates must be to be the same k-point.
_GRID_TOLERANCE = 1.0e-6


class SpinSphere(eqx.Module):
    """The reciprocal lattice vectors the transverse response is a matrix over.

    ``G = 0`` **is** in this set, which is the whole difference from
    :class:`~defuqumat.tddft.chi0.ResponseSphere`: there is no Coulomb
    interaction in this channel, so the ``G = 0`` entry is finite and is in fact
    the one the magnon is read off.
    """

    #: ``(nm,)`` flat indices into the *smooth* FFT box.
    fft_index: jnp.ndarray
    #: ``(nm, 3)`` signed Miller indices. Carried rather than recovered, because
    #: the kernel is assembled on the **dense** box from differences of these.
    miller: jnp.ndarray
    ecut: float = eqx.field(static=True)

    @property
    def nm(self) -> int:
        return self.fft_index.shape[0]


def spin_response_sphere(calculation, ecut: float, q=None, centre: str = "gamma") -> SpinSphere:
    """The G-vectors inside ``ecut`` (Ry), ``G = 0`` first.

    ``centre="gamma"`` (the default) keeps ``|G|^2 <= ecut``, the same set at every ``q``.
    ``centre="q"`` keeps ``|q + G|^2 <= ecut`` instead, ``q`` in crystal coordinates: the
    set of wavevectors ``q + G`` is then the same at ``q`` and at ``q - G0``, so a
    truncated sum is periodic in ``q``, which the default is not. ``G = 0`` is first only
    under the default.
    """
    gvectors = calculation.basis.smooth
    cell = calculation.system.cell
    g2 = np.asarray(gvectors.kinetic(cell))
    if centre not in ("gamma", "q"):
        raise ValueError(f"centre is 'gamma' or 'q', got {centre!r}")
    if centre == "q":
        if q is None:
            raise ValueError("a sphere centred at -q needs q")
        qcart = np.asarray(q, dtype=float).reshape(3) @ np.asarray(cell.bg)
        reach = (np.sqrt(max(ecut, 0.0)) + float(np.linalg.norm(qcart))) ** 2
        if reach > float(np.max(g2)):
            raise ValueError(
                f"the sphere |q+G|^2 <= {ecut} Ry needs G-vectors up to {reach:.1f} Ry, "
                f"beyond the smooth set ({float(np.max(g2)):.1f} Ry)"
            )
        g2 = np.sum((np.asarray(gvectors.cartesian(cell)) + qcart) ** 2, axis=1)
    if ecut < 0.0:
        raise ValueError(
            f"the response cutoff cannot be negative, got {ecut}: it selects "
            "the G-vectors the transverse susceptibility is a matrix over "
            "(Elk's gmaxrf), and zero means G = 0 alone -- the local-field-free "
            "magnon"
        )
    inside = np.flatnonzero(g2 <= ecut)
    return SpinSphere(
        fft_index=jnp.asarray(np.asarray(gvectors.fft_index)[inside]),
        miller=jnp.asarray(np.asarray(gvectors.miller)[inside]),
        ecut=float(ecut),
    )


class SpinChiZero(eqx.Module):
    """``X_0^{+-}`` at every requested frequency, and what built it."""

    #: ``(nw, nm, nm)`` complex.
    x: jnp.ndarray
    #: ``(nw,)`` complex: ``omega + i eta``, Ry.
    frequencies: jnp.ndarray
    sphere: SpinSphere
    #: ``(3,)`` the wavevector in crystal coordinates, as asked for.
    q: tuple = eqx.field(static=True)
    nbnd: int = eqx.field(static=True)
    #: Whether the two spin channels were exchanged, which turns ``X^{+-}``
    #: into ``X^{-+}`` and moves the pole to the other sign of ``omega``.
    flip: bool = eqx.field(static=True, default=False)
    #: The Hubbard channel under a ``U`` (I61): one ``(slot, a, c)`` per entry
    #: of the per-atom blocks, the operator ``|phi_a><phi_c|`` of that slot, in
    #: :meth:`~defuqumat.hubbard.manifold.HubbardSetup.block_indices`' order.
    #: Its entries follow the sphere's ``sphere.nm`` in ``x``; empty without a
    #: ``U``. See :func:`hubbard_pairs`.
    hubbard: tuple = eqx.field(static=True, default=())

    @property
    def nm(self) -> int:
        return self.x.shape[-1]


def occupation_slope(calculation, eigenvalues, levels) -> jnp.ndarray:
    """``w_k df/deps`` at every eigenvalue, the weight a degenerate pair takes.

    The occupation is ``w_k wgauss((ef - eps)/degauss)``, so the derivative is
    ``-w_k w0gauss(...)/degauss`` -- QE's smeared delta function, obtained from
    ``wgauss`` by differentiation rather than transcribed (``w0gauss`` here is
    a ``jvp`` already). The k-point weight is carried because the occupations
    this is compared against carry it too.

    Zero for a fixed-occupation or tetrahedron run: a step function has no
    derivative to speak of and its degenerate pairs contribute nothing but at
    ``omega = 0``, where the transverse response of a gapped system has no
    intraband weight in any case.
    """
    eigenvalues = jnp.asarray(eigenvalues)
    scheme = str(calculation.system.occupations)
    if not scheme.startswith(("smearing", "gaussian", "mp", "mv", "fd")):
        return jnp.zeros_like(eigenvalues)
    degauss = float(calculation.system.degauss)
    ngauss = smearing_order(calculation.system.smearing)
    if "fermi_energy_up" in levels:
        fermi = jnp.asarray(
            [levels["fermi_energy_up"], levels["fermi_energy_down"]]
        )[:, None, None]
    else:
        fermi = jnp.asarray(levels["fermi_energy"])
    weights = jnp.asarray(calculation.system.kpoints.weights)[None, :, None]
    return -weights * w0gauss((fermi - eigenvalues) / degauss, ngauss) / degauss


def require_a_transverse_regime(calculation) -> None:
    """What the transverse susceptibility refuses, on the calculation alone.

    an unpolarized run, or a noncollinear magnetization
        the ground state has to be collinear and polarized for the transverse
        block to decouple. A texture needs Elk's full 4x4 ``genspchi0``, which
        is a different object rather than a spin axis on this one; an
        unpolarized run has ``m = 0`` and no kernel at all. A **spinor** run
        whose moment is collinear along ``z`` is taken (I59), without
        spin-orbit coupling, on a norm-conserving dataset, with no ``U`` and no
        field; the moment's direction is read off the density
        (:func:`~defuqumat.tddft.spinkernel.collinear_channels`).
    PAW
        ``<u_i|e^{-i(q+G).r}|u_j>`` gains the augmentation charge
        ``Q_ij(q+G)`` when the charge is not all in ``|psi|^2``, and that term
        is carried for an **ultrasoft** dataset (see
        :func:`augmentation_factors`). PAW is refused for a *second* term that
        is not this one: its exchange-correlation field has a one-centre part
        on the spheres, ``(ddd_paw_up - ddd_paw_dn)/2`` on the projectors,
        which needs a projector channel beside the plane waves (the Hubbard
        one is the template) with a kernel from sphere integrals of
        ``B^1/m^1``; without it a PAW magnon would carry the right matrix
        element and the wrong enhancement.
    a spin spiral
        the two spinor components live on spheres centred at ``k +- q/2``, and
        the generalized Bloch theorem's rotating frame is not the frame this
        kernel was derived in.
    a Hubbard ``U`` beyond the simplified functional
        the simplified one is taken (I61), with its own channel in the
        response (:func:`hubbard_pairs`); the full functional, ``Hubbard_beta``
        and a tensor-moment constraint are refused.
    a constrained moment, or a per-atom field
        a constraint changes the functional the state is stationary for, and
        a field confined to spheres is not a ``G = 0`` term. A **uniform**
        ``B_field`` is taken (I58): the kernel ``B_xc/m`` is the rotation
        kernel of ``E_xc`` alone and stays right, the fixed-density states
        carry the Zeeman term, and the uniform mode then sits at the Larmor
        frequency :func:`larmor_frequency` rather than at zero, which is
        where the identity is read.
    a potential-only meta-GGA
        there is no ``E_xc`` to be rotationally invariant, and ``v_of_rho``
        would want ``tau``.
    a reduced k-set
        ``X_0(G, G')`` is a matrix in two G indices and symmetrising it rotates
        both at once, which nothing here implements -- and the ``k + q`` fold
        needs the grid to be closed anyway. Run with ``nosym`` and ``noinv``.
    """
    system = calculation.system
    # Gamma-only storage is not refused: :func:`transverse_response` puts the
    # states on the whole sphere before its full-sphere ``g_to_r``, as the
    # unpolarized ``chi0.py`` does (``scf/whole_sphere.py``).
    if calculation.is_paw:
        raise NotImplementedError(
            "a transverse spin susceptibility with a PAW dataset is not "
            "implemented: the matrix element's augmentation charge Q_ij(q+G) "
            "is carried (it is the same one the Berry phase uses), but a PAW "
            "run's exchange-correlation field has a one-centre part on the "
            "spheres, (ddd_paw_up - ddd_paw_dn)/2 on the projectors, which the "
            "response would carry as a projector channel beside the plane "
            "waves (as it carries the Hubbard one) with a kernel from sphere "
            "integrals of B^1/m^1 against partial-wave products, all-electron "
            "minus pseudo -- and that kernel is not written. Without it the "
            "enhancement would be wrong where the matrix element is right. Use "
            "an ultrasoft or norm-conserving dataset"
        )
    # The spiral and ``nosource`` are both noncollinear, so they are asked
    # first: behind the generic noncollinear refusal their own reasons were
    # unreachable (I59, I62).
    if calculation.spiral:
        raise NotImplementedError(
            "a transverse spin susceptibility on a spin spiral is not "
            "implemented: the spinor components live on spheres centred at "
            "k +- q/2, so a plane-wave matrix element is not a single gather, "
            "and the transverse response of a spiral is the 4x4 one taken in "
            "the rotating frame at its own q (notes/MAGNETISM-NEXT.md, D)"
        )
    if getattr(calculation, "source_free", False):
        # The sharpest of the nosource refusals, because the kernel *is* the
        # assumption the projection breaks: f_xc^{+-} = B_xc/m is a scalar only
        # while B_xc is parallel to m, which is exactly what projecting the
        # longitudinal part out stops being true. Dividing the two anyway gives
        # a finite kernel and a plausible magnon.
        raise NotImplementedError(
            "a transverse spin susceptibility under nosource is not "
            "implemented: the kernel B_xc/m is a scalar only because the local "
            "functional makes B_xc parallel to m at every point, and the "
            "source-free projection is precisely what breaks that -- the "
            "quotient is still finite and the magnon it gives is meaningless. "
            "What is missing is a tensor kernel dB_xc/dm in the transverse "
            "plane, on top of the noncollinear response itself"
        )
    if system.noncolin:
        # A spinor run is taken when its moment is collinear along z (I59):
        # the +- block then decouples exactly as it does at nspin = 2, with
        # the up and down components of every spinor band in the two roles.
        # Whether the moment *is* along z is a property of the density, so it
        # is checked where the density is read
        # (:func:`~defuqumat.tddft.spinkernel.collinear_channels`).
        if getattr(system, "lspinorb", False):
            raise NotImplementedError(
                "a transverse spin susceptibility with spin-orbit coupling is "
                "not implemented: the coupling makes H_up - H_dn more than a "
                "local exchange field (the Goldstone proof's first step), "
                "the up and down components of a band are no longer separate "
                "spin channels, and the uniform mode is gapped by the "
                "anisotropy, which this kernel does not carry. A spinor run "
                "without the coupling, with its moment along z, is taken"
            )
        if calculation.nspin_mag != 4:
            raise NotImplementedError(
                "the transverse spin susceptibility needs a magnetization, and "
                "this spinor run carries none (nspin_mag = 1): there is no "
                "transverse channel to separate and no kernel B_xc/m"
            )
        if calculation.augmentation is not None:
            raise NotImplementedError(
                "a transverse spin susceptibility of a spinor run with an "
                "ultrasoft dataset is not implemented: the spinor augmentation "
                "pairs the projections of the two components through "
                "becsum's spin blocks, and only the collinear form of "
                "Q_ij(q+G) is carried. A norm-conserving spinor run is taken, "
                "and an ultrasoft one at nspin = 2"
            )
        if getattr(calculation, "is_hubbard", False):
            raise NotImplementedError(
                "a transverse spin susceptibility of a spinor run with a "
                "Hubbard U is not implemented: the Hubbard channel is carried "
                "at nspin = 2, where ns has one block per spin, and a spinor "
                "ns keeps four"
            )
        if getattr(calculation, "magnetic_field", None) is not None:
            raise NotImplementedError(
                "a transverse spin susceptibility of a spinor run under a "
                "magnetic field is not implemented: a uniform B_field is taken "
                "at nspin = 2"
            )
    elif calculation.nspin != 2:
        raise NotImplementedError(
            f"the transverse spin susceptibility needs nspin = 2 and this run "
            f"has nspin = {calculation.nspin}: without a collinear "
            "magnetization there is no transverse channel to separate and the "
            "kernel B_xc/m does not exist"
        )
    if getattr(calculation, "is_hubbard", False):
        # The simplified functional is taken (I61): its exchange field on the
        # correlated block is linear in the block's moment, so the channel's
        # kernel is one number per atom and the rotation argument holds as it
        # does for B_xc/m. What is still refused, each by name: the full
        # functional, whose field is a contraction with the Slater integrals
        # and has no per-atom constant to check; ``Hubbard_beta``, a field put
        # on the block by hand, which breaks the rotation invariance as an
        # applied field does; and a tensor-moment constraint.
        coefficients = calculation.hubbard_coefficients
        if coefficients["kind"] != 0:
            raise NotImplementedError(
                "a transverse spin susceptibility with the full DFT+U "
                "functional (lda_plus_u_kind = 1, a Hubbard J) is not "
                "implemented: the simplified one is, whose exchange field on "
                "each correlated block is -(U_eff + J0)/2 times the block's "
                "moment, and the full one's field is a contraction with the "
                "Slater integrals that has no such per-atom kernel"
            )
        if np.any(np.asarray(coefficients["beta"]) != 0.0):
            raise NotImplementedError(
                "a transverse spin susceptibility with Hubbard_beta is not "
                "implemented: beta is a field on the correlated block put in "
                "by hand, which breaks the global spin rotation the kernel "
                "rests on, as an applied field does, and unlike a uniform "
                "B_field it has no single Larmor frequency"
            )
        if coefficients.get("constraints") is not None:
            raise NotImplementedError(
                "a transverse spin susceptibility under a TENSOR_MOMENTS or an "
                "orbital constraint is not implemented: the constraint is a penalty on "
                "the occupation matrix, so the ground state is stationary for "
                "a different functional"
            )
    field = getattr(calculation, "magnetic_field", None)
    if field is not None and field.constraint != "none":
        raise NotImplementedError(
            "a transverse spin susceptibility with a constrained moment "
            f"(constrained_magnetization = '{field.constraint}') is not "
            "implemented: a penalty or a feedback field makes the ground state "
            "stationary for a different functional, whose transverse kernel "
            "has the constraint's own second derivative beside B_xc/m, and a "
            "feedback field is itself a response to the moment it holds. A "
            "uniform B_field is taken (the magnon is gapped by its Larmor "
            "frequency, which the states carry)"
        )
    if field is not None and field.atomic is not None:
        raise NotImplementedError(
            "a transverse spin susceptibility with a per-atom field (a "
            "LOCAL_MAGNETIC_FIELDS card) is not implemented: Larmor's theorem "
            "puts the uniform precession at one frequency, 2 B, only when the "
            "applied field is the same everywhere, and a field confined to "
            "spheres has structure in G that no single frequency closes. A "
            "uniform B_field is taken"
        )
    if calculation.functional.is_meta:
        raise NotImplementedError(
            "a transverse spin susceptibility with a potential-only meta-GGA "
            "is not implemented: there is no exchange-correlation energy for "
            "the rotation argument to be about"
        )
    if is_reduced(calculation.system.kpoints):
        raise NotImplementedError(
            "the transverse spin susceptibility needs the full k-grid, not a "
            "symmetry-reduced wedge: X_0(G, G') is a matrix in two G indices, "
            "and the k + q fold needs the set to be closed under translation "
            "by q. Averaging the two G labels is what chi_0 at q -> 0 now does "
            "on a wedge (defuqumat.tddft.chi0._completed); what is missing here "
            "is the other half -- the states at k + q are not in a wedge, and "
            "taking them from their representative means rotating a "
            "wavefunction (a G permutation, a phase and, for the spin, an SU(2) "
            "turn), which nothing in this code does -- together with the "
            "magnetic group of q, whose time-reversed operations swap the "
            "+- and -+ blocks. Run with nosym = .true. and noinv = .true."
        )


def larmor_frequency(field, field_scale: float | None = None,
                     flip: bool = False) -> float:
    """Where the uniform mode of ``X^{+-}`` sits under a uniform field, Ry.

    **Larmor's theorem, in the form the Goldstone proof gives it.** The proof
    (:mod:`defuqumat.tddft.spinkernel`) uses ``H_up - H_dn = 2 B_tot`` with
    ``B_tot`` local, and an applied field adds a constant to it: the field
    enters the potential as ``-B`` (``E = -int B.m``,
    :meth:`~defuqumat.scf.fields.MagneticField.field_energy`), so
    ``B_tot = B_xc - B`` and

        X_0(0, omega) B_xc = m - X_0(0, omega) (omega/2 - B) u,

    ``u`` the ``G = 0`` unit vector. The right-hand side is ``m`` exactly at
    ``omega = 2 B``, so that is where ``1 - X_0 F`` is singular with ``m`` its
    null vector: the uniform precession at the Zeeman energy ``g mu_B B`` with
    ``g = 2``, whatever the exchange splitting. ``flip`` exchanges the
    channels, which turns ``B_tot`` into ``-(B_xc - B)`` and moves the mode to
    ``-2 B``.

    ``field`` is the :class:`~defuqumat.scf.fields.MagneticField` the states
    were solved in (``SCFResult.magnetic_field``) and ``field_scale`` what
    ``reducebf`` left of it; zero when there is no field. Only the uniform
    collinear part is read, which is all :func:`require_a_transverse_regime`
    admits.
    """
    if field is None:
        return 0.0
    scale = 1.0 if field_scale is None else float(field_scale)
    uniform = np.asarray(field.uniform, dtype=float).reshape(-1)
    strength = 2.0 * scale * float(uniform[-1])
    return -strength if flip else strength


def hubbard_pairs(calculation):
    """``((slot, a, c), ...)`` and the ``wfcU`` columns of each, or ``None``.

    **A Hubbard ``U`` puts a nonlocal piece into ``H_up - H_dn``**, the
    separable ``sum |phi_i> (v_up - v_dn)_ij <phi_j|`` of
    :class:`~defuqumat.hubbard.operator.HubbardTerm`, and the Goldstone proof
    (:mod:`defuqumat.tddft.spinkernel`) needs the exchange field to be one
    operator expanded in the channels the response is a matrix over. So the
    response gains one channel per operator ``O_p = |phi_a><phi_c|`` of each
    correlated atom's block, beside the plane waves: its matrix element is
    ``<psi_up|phi_a><phi_c|psi_dn> = conj(<phi_a|psi_up>) <phi_c|psi_dn>``,
    the minority projection taken at ``k + q`` exactly as the ultrasoft term
    takes its ``<beta|psi>`` (the Bloch sum of a projector is the same at
    ``k + q`` and at its grid image), and it enters ``X_0`` with the same
    ``2/Omega`` as every plane wave. The channel's moment is then
    ``(ns_up - ns_dn)_ca / Omega`` and its field ``(v_up - v_dn)_ac / 2``
    (:func:`~defuqumat.tddft.spinkernel.hubbard_moment`, ``hubbard_field``).

    The columns are a correlated atom's own block only, since
    ``lda_plus_u_kind = 0`` has no intersite term, and they include the
    ``(a, c)`` and ``(c, a)`` entries separately: a transverse ``ns^{+-}`` at
    finite ``q`` is not symmetric.
    """
    if not getattr(calculation, "is_hubbard", False):
        return None
    _, slots, rows, columns = calculation.hubbard.block_indices()
    a, c = calculation.hubbard.padded_indices()
    triples = tuple(
        (int(t), int(i), int(j)) for t, i, j in zip(slots, a, c)
    )
    return triples, np.asarray(rows, dtype=np.int32), np.asarray(columns, dtype=np.int32)


def commensurate_shift(calculation, q):
    """``(index, umklapp)``: where ``k + q`` sits in the same k-set.

    Returns ``index`` of shape ``(nk,)`` -- the position of the grid point
    ``k + q`` lands on -- and ``umklapp`` of shape ``(nk, 3)``, the integer
    ``G0 = k + q - k'`` that brings it back. ``q`` is in **crystal**
    coordinates, as ``spiral_q`` is.

    A k-grid is closed under translation by any difference of two of its
    points, so the wavevectors this admits are exactly the ones the grid can
    represent -- Elk's requirement that ``vecql`` be commensurate with the
    mesh, reached here by construction rather than by a check on ``ngridq``.
    """
    cell = calculation.system.cell
    points = np.asarray(calculation.system.kpoints.crystal(cell), dtype=float)
    q = np.asarray(q, dtype=float).reshape(3)

    # A dictionary on the rounded fractional part. Rounding to 1e-6 is what
    # makes two points built by different routes -- one from the grid, one from
    # a sum -- compare equal.
    def key(point):
        folded = point - np.floor(point + 0.5 + _GRID_TOLERANCE)
        return tuple(np.round(folded / _GRID_TOLERANCE).astype(np.int64))

    where = {key(point): n for n, point in enumerate(points)}
    index = np.empty(len(points), dtype=np.int32)
    umklapp = np.empty((len(points), 3), dtype=np.int64)
    for n, point in enumerate(points):
        target = point + q
        found = where.get(key(target))
        if found is None:
            raise NotImplementedError(
                f"q = {tuple(q)} in crystal coordinates does not map the "
                f"k-set onto itself: k = {tuple(point)} goes to "
                f"{tuple(target)}, which is not a k-point of this run. The "
                "transverse susceptibility needs the states at k + q, and it "
                "gets them from the same grid rather than from a second "
                "diagonalisation -- so q must be a difference of two k-points"
            )
        index[n] = found
        umklapp[n] = np.rint(target - points[found]).astype(np.int64)
        if np.max(np.abs(target - points[found] - umklapp[n])) > _GRID_TOLERANCE:
            raise RuntimeError(  # pragma: no cover -- the key matched
                "k + q and its image differ by a non-integer vector"
            )
    return index, umklapp



def augmentation_factors(calculation, q, sphere):
    """``q^a_ij(q + G)`` for every ``G`` of the response sphere, or ``None``.

    An ultrasoft matrix element is not the plane-wave overlap of the pseudo
    states: the charge is not all in ``|psi|^2``, and what is missing is the
    augmentation charge at the *same* wavevector the exponent carries,

        M_G += sum_a sum_ij q^a_ij(q + G) <psi_{nk}|beta^k_i>
                                          <beta^{k+q}_j|psi_{m k+q}>.

    Nothing is derived here. ``q^a_ij(b)`` at an arbitrary wavevector is
    :func:`defuqumat.topology.augmentation.augmentation_at_q`, written for the
    ultrasoft Berry phase (``bp_c_phase.f90``'s ``q_g``) and pinned by ``b -> 0``
    reproducing the projectors' own ``qq`` and by a Chern number coming out an
    exact integer on an ultrasoft dataset. This function calls it once per
    ``G``, which costs 13 ms each after the first on a one-atom transition
    metal, so a sphere of 59 vectors is under a second and is not worth
    batching.

    **The umklapp does not enter.** The plane-wave part reads the pair density
    at ``G + G0``, ``G0`` being the reciprocal lattice vector that brought
    ``k + q`` back into the grid; this term does not, because the wavevector in
    the exponent is the *unwrapped* ``q + G`` and the projections themselves are
    invariant under a ``G0`` shift of the k-point (``beta^{k+G0}(G) =
    beta^k(G + G0)``, and so for ``psi``). Using the folded wavevector here
    instead would be wrong by a whole reciprocal lattice vector in both
    ``Q_ij`` and the structure factor, which is the trap
    :mod:`defuqumat.topology.augmentation` states in its own signature.
    """
    if calculation.augmentation is None:
        return None
    from defuqumat.topology.augmentation import augmentation_at_q

    cell = calculation.system.cell
    # **Both wavevectors through the same matrix**, and that is not a
    # simplification: ``Cell.k_to_cartesian`` returns QE's ``xk``, in units of
    # ``2 pi / alat``, where ``cell.bg`` is in 1/bohr, so adding one to the
    # other is out by ``tpiba`` -- a factor of 0.94 on this cell, which is
    # invisible at ``q = 0`` (the Goldstone check) and wrong everywhere else.
    bg = np.asarray(cell.bg)
    qcart = np.asarray(q, dtype=float).reshape(3) @ bg
    miller = np.asarray(sphere.miller, dtype=float)
    blocks = [
        augmentation_at_q(calculation, qcart + row @ bg) for row in miller
    ]
    if any(block is None for block in blocks):
        return None
    return jnp.stack([jnp.asarray(block) for block in blocks])


def state_projections(calculation, coefficients):
    """``<beta^k_i|psi_{nk}>`` for every k-point: ``(nk, nbnd, npol, nkb)``."""
    from defuqumat.topology.states import _project

    npol = int(calculation.npol)
    projectors = calculation.projectors
    if projectors.is_lazy:
        # One k-point's projectors built at a time rather than the whole-k
        # ``vkb`` stacked (``notes/GPU-MEMORY-NEXT.md`` item 7).
        return map_k(
            lambda ik: _project(coefficients[ik], projectors.at_k(ik), npol),
            jnp.arange(coefficients.shape[0]), batch=calculation.k_batch)
    return jax.vmap(lambda c, v: _project(c, v, npol))(
        coefficients, projectors.vkb
    )


def transverse_response(
    calculation,
    wavefunctions,
    eigenvalues,
    q,
    frequencies,
    *,
    ecut_response: float,
    broadening: float,
    flip: bool = False,
    k_batch: int | None | str = "default",
    sphere_centre: str = "gamma",
) -> SpinChiZero:
    """``X_0^{+-}(q, omega)`` over a response sphere and a frequency grid.

    Args:
        calculation: the :class:`~defuqumat.scf.driver.Calculation` the states
            belong to, on the **whole** k-grid.
        wavefunctions: ``(2, nk, nbnd, npwx)`` from a fixed-density run.
        eigenvalues: ``(2, nk, nbnd)``, Ry.
        q: the wavevector in crystal coordinates. It must be a difference of
            two k-points of the grid -- see :func:`commensurate_shift`.
        frequencies: ``(nw,)`` Ry, real or complex; ``broadening`` is added.
        ecut_response: the cutoff (Ry) selecting the matrix's G-vectors.
        broadening: ``eta``, Ry. Unlike the charge channel this is **not**
            added to a static point behind the caller's back: the Goldstone
            identity is exact only at ``eta = 0`` and an ``O(eta)`` error in it
            reads as an assembly bug.
        flip: exchange the two spin channels, giving ``X^{-+}``. Which of the
            two carries the magnon at positive ``omega`` depends on the
            majority direction, and the cheap way to find out is to look.
        sphere_centre: ``"gamma"`` keeps ``|G|^2 <= ecut_response``, ``"q"`` keeps
            ``|q + G|^2 <= ecut_response`` (:func:`spin_response_sphere`).
    """
    require_a_transverse_regime(calculation)
    calculation, wavefunctions = unfold_gamma_states(calculation, wavefunctions)

    # The states stay where they are, a streamed store in host memory or a
    # device array, and cross to the device a k-chunk at a time below.
    eigenvalues = jnp.asarray(eigenvalues)
    # **A spinor run (I59) has one channel of bands with two components each**,
    # and with the moment along z the up component of every band is its
    # majority part and the down component its minority part: the +- block is
    # then the sum over *all* band pairs at k and k + q of
    # <psi_n^up| e^{-i(q+G).r} |psi_m^dn>, which for pure-spin bands is the
    # nspin = 2 sum term by term (a pair of two up bands has no down
    # component and adds nothing) and is unchanged by any mixing a degenerate
    # solve leaves inside the band set (rule D4), being a trace over it.
    spinor = bool(getattr(calculation, "noncolin", False))
    npwx = int(calculation.basis.planewaves.npwx)
    if spinor:
        if wavefunctions.ndim == 3:
            wavefunctions = wavefunctions[None]
        if eigenvalues.ndim == 2:
            eigenvalues = eigenvalues[None]
        if wavefunctions.ndim != 4 or wavefunctions.shape[-1] != 2 * npwx:
            raise ValueError(
                "the transverse susceptibility of a spinor run needs its "
                f"spinor bands, (1, nk, nbnd, 2 npwx); got {wavefunctions.shape}"
            )
        # The channel both roles read, and which component each takes.
        majority = minority = 0
        up_part, down_part = (1, 0) if flip else (0, 1)
    else:
        if wavefunctions.ndim != 4 or wavefunctions.shape[0] != 2:
            raise ValueError(
                "the transverse susceptibility needs both spin channels' "
                f"wavefunctions, (2, nk, nbnd, npwx); got {wavefunctions.shape}"
            )
        majority, minority = (1, 0) if flip else (0, 1)
        up_part = down_part = 0

    def component(states, part):
        # A spinor band's ``part`` component, or the channel's states as they are.
        return states[..., part * npwx:(part + 1) * npwx] if spinor else states

    sphere = spin_response_sphere(calculation, ecut_response, q=q, centre=sphere_centre)
    precision = calculation.system.cell.precision
    index, umklapp = commensurate_shift(calculation, q)

    weights, info = calculation.occupations(eigenvalues)
    weights = jnp.asarray(weights)

    grid = calculation.basis.smooth.grid
    volume = calculation.system.cell.volume
    mask = np.asarray(calculation.basis.planewaves.mask)
    fft_index = np.asarray(calculation.fft_index)

    # The gather index of the *shifted* sphere, one per k-point: the matrix
    # element reads the pair density at ``G + G0`` rather than at ``G``, and
    # ``G0`` is which reciprocal lattice vector brought ``k + q`` back into the
    # grid. This is the zone-edge shift of the Berry-phase machinery, and
    # without it a magnon dispersion is smooth, positive and wrong wherever
    # ``k + q`` leaves the first zone -- which is most of the grid.
    miller = np.asarray(sphere.miller)
    box = np.asarray(grid)
    shifted = (miller[None, :, :] + umklapp[:, None, :]) % box
    flat = (shifted[..., 0] * box[1] + shifted[..., 1]) * box[2] + shifted[..., 2]

    zomega = jnp.asarray(frequencies) + 1j * precision.as_real(broadening)
    zomega = zomega.astype(precision.complex)
    slope = occupation_slope(calculation, eigenvalues, info)

    # ``q^a_ij(q + G)``, once for the whole run: it depends on the wavevector
    # and the geometry and on nothing that varies with k or with the band.
    factors = augmentation_factors(calculation, q, sphere)
    augmented = factors is not None
    # The Hubbard channel (I61): ``None`` without a ``U``, which keeps the
    # placeholder below out of every contraction exactly as ``augmented`` does.
    pairs = hubbard_pairs(calculation)
    hub_rows = hub_cols = None
    if pairs is not None:
        triples, hub_rows, hub_cols = pairs
        wfcU = calculation.wfcU
    else:
        triples = ()
    if not augmented:
        # A norm-conserving run carries no augmentation, and the projections it
        # would contract are not built either -- there is nothing to project on.
        # The placeholder keeps the k and band axes the walkers scan over, and
        # ``augmented`` is static so nothing is contracted with it.
        factors = jnp.zeros((sphere.nm, 1, 1), dtype=wavefunctions.dtype)

    def one_k(arrays):
        (psi_up, index_up, mask_up, eig_up, occ_up, slope_up, bec_up,
         psi_dn, index_dn, mask_dn, eig_dn, occ_dn, bec_dn, gather,
         wfc_up, wfc_dn) = arrays
        return _one_k_terms(
            psi_up, index_up, mask_up, eig_up, occ_up, slope_up, bec_up,
            psi_dn, index_dn, mask_dn, eig_dn, occ_dn, bec_dn,
            gather, grid, volume, zomega, factors, augmented,
            wfc_up, wfc_dn, hub_rows, hub_cols,
        )

    batch = chunk_size(calculation, k_batch)

    def share(psi_up, index_up, mask_up, eig_up, occ_up, slope_up,
              psi_dn, index_dn, mask_dn, eig_dn, occ_dn, gather,
              wfc_up, wfc_dn, *rowsets):
        """One chunk's share of ``(nw, nm, nm)``: majority at ``k``, minority at ``k + q``."""
        if augmented:
            # ``<beta|psi>`` on each channel's own rows, the minority's at
            # ``k + q``, from the chunk's own projectors.
            up, down = rowsets
            bec_up = state_projections(with_rows(calculation, up), psi_up)
            bec_dn = state_projections(with_rows(calculation, down), psi_dn)
        else:
            bec_up = bec_dn = jnp.zeros(psi_up.shape[:2] + (1, 1), dtype=psi_up.dtype)
        return sum_k(one_k, (
            psi_up, index_up, mask_up, eig_up, occ_up, slope_up, bec_up,
            psi_dn, index_dn, mask_dn, eig_dn, occ_dn, bec_dn, gather,
            wfc_up, wfc_dn,
        ), batch=batch)

    eig_up, eig_dn = (np.asarray(eigenvalues[spin]) for spin in (majority, minority))
    occ_up, occ_dn = (np.asarray(weights[spin]) for spin in (majority, minority))
    slope_up = np.asarray(slope[majority])

    def arguments(rows, live):
        # ``rows`` are the majority's k-points and ``index[rows]`` the
        # minority's at ``k + q``, a padded chunk's repeat carried through both.
        # Its rows carry zero occupation in **both** channels and zero slope:
        # the pair weight is ``f_up - f_dn``, or the slope where the pair is
        # degenerate, so zeroing one channel alone would leave ``-f_dn``.
        down = index[rows]
        args = (
            component(store_rows(wavefunctions, rows, majority), up_part),
            jnp.asarray(fft_index[rows]),
            jnp.asarray(mask[rows]), jnp.asarray(eig_up[rows]),
            jnp.asarray(padded(occ_up, rows, live)),
            jnp.asarray(padded(slope_up, rows, live)),
            component(store_rows(wavefunctions, down, minority), down_part),
            jnp.asarray(fft_index[down]),
            jnp.asarray(mask[down]), jnp.asarray(eig_dn[down]),
            jnp.asarray(padded(occ_dn, down, live)), jnp.asarray(flat[rows]),
        )
        # The Hubbard projectors at ``k`` and ``k + q``, the chunk's rows as
        # arguments rather than the whole ``wfcU`` closed over (a compiled
        # program keeps the constants it was traced with).
        if pairs is not None:
            args = args + (wfcU[jnp.asarray(rows)], wfcU[jnp.asarray(down)])
        else:
            placeholder = jnp.zeros((len(rows), 1, 1), dtype=precision.complex)
            args = args + (placeholder, placeholder)
        if augmented:
            args = args + (row_leaves(calculation, rows), row_leaves(calculation, down))
        return (args,)  # one stage: the projections are a chunk's few numbers

    x = walk(int(index.shape[0]), batch, arguments, share)
    return SpinChiZero(
        x=2.0 * x,
        frequencies=zomega,
        sphere=sphere,
        q=tuple(float(component) for component in np.asarray(q).reshape(3)),
        nbnd=int(eigenvalues.shape[-1]),
        flip=bool(flip),
        hubbard=triples,
    )


def _one_k_terms(psi_up, index_up, mask_up, eig_up, occ_up, slope_up, bec_up,
                 psi_dn, index_dn, mask_dn, eig_dn, occ_dn, bec_dn,
                 gather, grid, volume, zomega, factors, augmented,
                 wfc_up=None, wfc_dn=None, hub_rows=None, hub_cols=None):
    """One k-point's contribution, walked one majority band at a time.

    The pair axis is ``nbnd^2`` and a pair density is a whole FFT box, so
    forming them all at once is ``nbnd^2`` grid-sized fields. Walking the
    majority band makes the working set ``nbnd`` of them instead, at no cost in
    flops -- the transforms are the same ones.

    **The walk accumulates rather than stacks**, which is the whole of its
    memory saving and was missing. ``jax.lax.map`` is a scan whose per-iteration
    output is written into a full ``ys`` buffer, so the band loop built
    ``nbnd`` copies of the ``(nw, nm, nm)`` answer and summed them afterwards:
    on fcc Ni at ``ecut_response = 60`` (``nm = 561``) and nine frequencies that
    is 1.36 GB of intermediate for a 45 MB result. :func:`sum_bands` carries one
    running total instead. It changes the order the band contributions are added
    in and nothing else.

    **``batch = 1`` and not the band dial's default**, which is the one place
    this walk is not a dial. The default on an accelerator is ``None`` -- every
    band at once, which is what a GPU wants of ``h_psi`` -- and here that routes
    through a ``vmap``, which turns ``conj(field)[None] * fields_dn`` into
    ``nbnd^2`` grid-sized fields: exactly what the paragraph above says this
    walk exists to avoid, and what the module docstring calls "what makes an
    eighteen-band transition metal fit". Measured on the cell the numbers above
    come from, ``temp_size_in_bytes`` is 2,593,296 at ``batch = 1`` and
    **15,558,912** at ``None`` -- worse than the stacking form this replaced.
    So the sequential walk is kept on every platform, as the ``lax.map`` had it.
    """
    # The padding must be zeroed before the scatter: every padding entry
    # shares the flat index of ``G = 0``, so an unmasked coefficient lands on
    # top of a real one. **Both spheres are masked with their own mask**, the
    # down states living at ``k + q`` and therefore on a different sphere.
    fields_up = g_to_r(psi_up * mask_up[None, :], index_up, grid)
    fields_dn = g_to_r(psi_dn * mask_dn[None, :], index_dn, grid)

    # ``<phi_i|psi>`` in each channel, the minority's at ``k + q``, gathered
    # onto the Hubbard channel's pairs: the bra's column ``a`` and the ket's
    # ``c`` of every ``O_p = |phi_a><phi_c|`` (:func:`hubbard_pairs`).
    hubbard = hub_rows is not None
    if hubbard:
        proj_up = jnp.einsum("gi,bg->bi", jnp.conj(wfc_up), psi_up * mask_up[None, :])
        proj_dn = jnp.einsum("gi,bg->bi", jnp.conj(wfc_dn), psi_dn * mask_dn[None, :])
        hub_up = proj_up[:, hub_rows]  # (nbnd, np)
        hub_dn = proj_dn[:, hub_cols]  # (nbnd, np)
    else:
        hub_up = jnp.zeros((psi_up.shape[0], 1), dtype=psi_up.dtype)

    def one_band(carry):
        field, energy, occupation, slope, projection, hub = carry
        # ``M_G = <psi_up| e^{-i(q+G).r} |psi_dn>`` for every minority band, at
        # the shifted gather.
        matrix = r_to_g(jnp.conj(field)[None] * fields_dn, gather)  # (nbnd, nm)
        if augmented:
            # The ultrasoft term, contracted exactly as the Berry phase's
            # augmented overlap contracts it -- the bra's projection conjugated,
            # the ket's not, and the block matrix between them. Here it carries
            # a ``G`` index as well, because the exponent does.
            matrix = matrix + jnp.einsum(
                "ai,gij,maj->mg", jnp.conj(projection),
                factors.astype(matrix.dtype), bec_dn,
            )
        if hubbard:
            # ``<psi_up|phi_a><phi_c|psi_dn>``, the Hubbard channel's entries
            # after the sphere's.
            matrix = jnp.concatenate(
                [matrix, jnp.conj(hub)[None, :].astype(matrix.dtype) * hub_dn], axis=1)

        difference = occupation - occ_dn  # f_up - f_dn, (nbnd,)
        denominator = zomega[:, None] + (energy - eig_dn)[None, :]

        # **The pair that is degenerate at omega = 0 is a 0/0 and takes the
        # occupation's own derivative.** As the two channels' eigenvalues come
        # together, ``f_up - f_dn -> (df/deps) (eps_up - eps_dn)``, so the whole
        # scalar tends to ``df/deps`` -- the smeared delta function, which is
        # the intraband weight of the Stoner continuum and is zero to machine
        # precision for a gapped system. It happens only where ``omega`` and the
        # gap vanish together, which for an antiferromagnet is *every* diagonal
        # pair at *every* k-point, by translation-plus-spin-flip. Leaving it to
        # a finite broadening drops the term silently instead of computing it.
        singular = jnp.abs(denominator) < _DEGENERACY_TOLERANCE
        safe = jnp.where(singular, 1.0, denominator)
        scalars = jnp.where(
            singular, jnp.broadcast_to(slope, difference.shape)[None, :],
            difference[None, :] / safe,
        ) / volume
        return jnp.einsum("wp,pa,pb->wab", scalars, jnp.conj(matrix), matrix)

    return sum_bands(
        one_band, (fields_up, eig_up, occ_up, slope_up, bec_up, hub_up), batch=1
    )


#: Two eigenvalues closer than this (Ry) are treated as degenerate, and their
#: pair takes the smearing derivative instead of the ratio.
#: P149's one rule for a degeneracy tolerance (:func:`~defuqumat.solvers.davidson.resolve_degeneracy_tol`) does not reach this one, on fable's review: the two branches agree at the
#: switch to ``O(gap)`` (``f' + f'' gap/2`` against ``f'``), so the step is not a
#: discontinuity, the divided difference is already the exact kernel, and the
#: solver's promise does not enter.
_DEGENERACY_TOLERANCE = 1.0e-8
