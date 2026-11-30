"""The transverse exchange-correlation kernel, ``f_xc^{+-}(r) = B_xc(r)/m(r)``.

``PLAN.md`` P63, and Elk's ``genspfxcr.f90``/``genspfxcg.f90`` -- of which this
is the collinear, transverse corner. It is the one ingredient of a magnon
calculation that is not a sum over states, and it is written down rather than
differentiated, because **it is not a second derivative of anything**:

    a rigid rotation of the whole magnetization by an angle ``theta`` takes
    ``delta m_perp = theta m`` and ``delta B_xc,perp = theta B_xc``, so the
    transverse response of the exchange-correlation field to the magnetization
    is ``delta B_perp = (B_xc/m) delta m_perp``.

That argument is exact and uses nothing but rotational invariance of
``E_xc[n, |m|]``, so the kernel is ``B_xc/m`` whatever the functional --
including a gradient-corrected one, where the *longitudinal* kernel is not
local at all. What the argument does not give is the transverse kernel's action
on anything other than the rotation mode; taking it to be the same
multiplication operator is the adiabatic local approximation, and it is what
makes the Goldstone theorem hold **by construction** here rather than by
cancellation. That is worth knowing before reading the Goldstone check as a
test of the kernel: it tests the *matrix* -- the transform, the ``G - G'``
folding and the sphere truncation -- and not the physics of ``f_xc``.

**``B_xc`` is the spin splitting of the self-consistent potential.** Hartree and
the local pseudopotential are spin-independent, so

    B_xc = (v_scf^up - v_scf^dn) / 2

exactly, with no separate exchange-correlation call and no functional-specific
branch -- a gradient correction is inside ``v_scf`` already. The potential is
rebuilt here from the density with **no magnetic field**, which matters: an
external or constrained field is added inside the driver's ``v_of_rho`` and is
not part of ``B_xc``, and including it would put the *applied* field into the
rotation argument, where it does not belong (an applied field breaks the
rotational symmetry, which is exactly why a magnon in a field is gapped).

**The node is where this gets interesting, and Elk gets it wrong.**
``tfm2213`` sets the transverse entry to zero wherever ``|m| < 1e-14``. The
limit is not zero: as ``m -> 0`` at fixed ``n``,

    B_xc/m  ->  dB_xc/dm  =  (f_uu - 2 f_ud + f_dd) / 4

which is Elk's own *longitudinal* entry -- the two kernels coincide at a node.
An antiferromagnet has exact nodal planes by symmetry (translation-plus-spin-
flip), so this is not a corner case there, and it is the ``abs`` trap of
``PLAN.md`` P28a one more time. Here the limit is taken by differentiating the
functional (:func:`node_limit`), so the ratio and its limit come from one
functional and agree by construction where they meet.


**The identity's proof names a condition, and it is what decides which regimes are taken.**
Step one is `F m = B_xc`, exact by construction. Step two is
`X_0(0,0) B_xc = m`, and it goes through because

    <n up| B_xc |m dn> = (1/2) <n up| (H_up - H_dn) |m dn>
                       = (1/2) (eps_n^up - eps_m^dn) <n up|m dn>,

the energy denominator cancelling exactly, after which two closure sums over the minority
manifold give `n_up - n_dn`. That first line needs `H_up - H_dn` to be `2 B` for a `B` the
response is a matrix over. On a norm-conserving dataset that is the local `B_xc(r)` and the
plane waves. On an **ultrasoft** one the spin-dependent part of `D_ij` is `int B_xc Q_ij`, the
augmentation of the same local field, so the augmented matrix element `M_G + Q_ij(q+G)` term
carries it and nothing else is needed (P93). Under a **Hubbard U** it is not: the simplified
functional adds `sum |phi_a> (v_up - v_dn)_ac <phi_c|`, so the response gains one channel per
`|phi_a><phi_c|` of each correlated block and the kernel a block there (I61,
:func:`hubbard_kernel`). Under a **uniform applied field** the field adds a constant to `B`,
which moves the identity to the Larmor frequency (I58,
:func:`~defuqumat.tddft.spinchi0.larmor_frequency`). **PAW** adds the one-centre
`(ddd_paw_up - ddd_paw_dn)/2` on the projectors, a channel of the Hubbard kind whose kernel is
not a constant but the sphere integral of `B^1/m^1` against products of partial waves,
all-electron minus pseudo, which is not written (I60). Spin-orbit coupling breaks the step
outright.

**And the vacuum is where it has to be clipped, which is measured rather than
feared.** ``B_xc/m`` grows without bound as the density falls -- exchange alone
gives ``-n^{-2/3}`` -- so a cell with vacuum has a kernel that is enormous where
there is nothing to respond. Below ``density_threshold`` the kernel is held at
zero. That is a convergence aid rather than an approximation, because the pair
densities that multiply it vanish there too, but it is a *stated* one and the
check is that the answer does not move when the threshold does.

**On a hydrogen chain it does move, and that is why a cell with vacuum is the
wrong cell for this quantity.** With 8 bohr between images ``|B_xc/m|`` reaches
**173** in the tail against 21 in the core, and the leading eigenvalue of
``X_0 F`` -- the number that decides where the magnon is -- runs
**1.129, 1.033, 0.924** as the threshold moves 1e-6, 1e-3, 1e-2. On a compact
fcc cell of the same element the same eigenvalue moves by two per cent over the
same range. This is ``PLAN.md`` P45's "the screening kernel of a magnetic system
with vacuum is not finite" arriving in the transverse channel, and it is a
reason to choose the cell rather than to tune the clip.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from defuqumat.scf.potential import v_of_rho

__all__ = [
    "transverse_kernel_field",
    "collinear_channels",
    "transverse_kernel_matrix",
    "exchange_field",
    "goldstone_residual",
    "node_limit",
    "hubbard_field",
    "hubbard_kernel",
    "hubbard_moment",
    "response_kernel",
]

#: Below this density (electrons/bohr^3) the kernel is held at zero. QE's own
#: small-density branches sit at 1e-10 (``VANISHING_CHARGE``); this is looser
#: because what is being guarded is a *ratio* rather than a functional value.
DENSITY_THRESHOLD = 1.0e-6

#: Below this spin polarization ``|m|/n`` the ratio is replaced by its limit.
#: The two branches agree to ``O(zeta^2)``, so the crossover is not sharp and
#: its position is not a tuned number -- moving it two orders either way is
#: worth nothing, which is the check.
POLARIZATION_THRESHOLD = 1.0e-4


#: How large ``m_x`` and ``m_y`` may be, against ``max |m_z|``, for a spinor
#: run's moment to count as collinear along ``z``.
COLLINEAR_TOLERANCE = 1.0e-6


def collinear_channels(calculation, density):
    """``(n_up, n_dn)`` of a collinear density, ``(2, ...)``, from either regime.

    A spinor run's density is ``(n, m_x, m_y, m_z)``; with its moment along
    ``z`` it is the collinear pair ``((n + m_z)/2, (n - m_z)/2)`` (I59), and
    anything else is a texture, refused here because this is where the
    density is first read: the ``+-`` block of a texture does not decouple.
    """
    density = jnp.asarray(density)
    if density.shape[0] == 2:
        return density
    if density.shape[0] != 4:
        raise ValueError(
            "the transverse kernel needs a spin-polarized density, (2, ...) "
            f"or (4, ...); got leading axis {density.shape[0]}"
        )
    if isinstance(density, jax.core.Tracer):
        # Under a trace the check has no value to read; the untraced call that
        # every entry point makes first has already made it.
        return jnp.stack([0.5 * (density[0] + density[3]), 0.5 * (density[0] - density[3])])
    transverse = float(jnp.max(jnp.abs(density[1:3])))
    longitudinal = float(jnp.max(jnp.abs(density[3])))
    if transverse > COLLINEAR_TOLERANCE * max(longitudinal, 1.0e-300):
        raise NotImplementedError(
            "a transverse spin susceptibility of a noncollinear magnetization "
            f"is not implemented: max |m_x|, |m_y| = {transverse:.3e} against "
            f"max |m_z| = {longitudinal:.3e}, so the moment is not along z and "
            "the 4x4 spin-density response no longer block-diagonalises (Elk's "
            "genspchi0 carries all sixteen blocks). A spinor run whose moment "
            "is collinear along z (angle1 = 0 or 180) is taken"
        )
    return jnp.stack([0.5 * (density[0] + density[3]), 0.5 * (density[0] - density[3])])


def exchange_field(calculation, density) -> jnp.ndarray:
    """``B_xc(r)``, ``(n1, n2, n3)`` in Ry, from a converged collinear density.

    The spin splitting of the self-consistent potential, halved. No magnetic
    field is applied -- see the module docstring. A spinor run's density
    (``(4, ...)``, moment along ``z``) gives ``B_z`` of its own potential, the
    field the spinor Hamiltonian carries as ``sigma_z B_z``, so a functional
    whose spinor form is not the collinear one (``noncollinear_gga``) is read
    as the states felt it.
    """
    density = jnp.asarray(density)
    if density.shape[0] == 4:
        collinear_channels(calculation, density)  # refuses a texture
        from defuqumat.scf.driver import _potential_of_rho

        potential = _potential_of_rho(
            density, calculation.basis.dense, calculation.system.cell,
            calculation.rho_core, calculation.functional, calculation.rho_core_g,
            calculation._axis_argument(), None, calculation.source_free,
            calculation.noncollinear_gga, calculation._spiral_q_argument(),
            calculation.cutoff_lz,
        )
        return potential.v_scf[3]
    if density.shape[0] != 2:
        raise ValueError(
            "the transverse kernel needs a collinear spin-polarized density, "
            f"(2, ...); got leading axis {density.shape[0]}"
        )
    # ``v_of_rho`` directly rather than ``Calculation.potential``, which adds
    # the converged magnetic field: this has to be field-free by construction
    # and not by the caller remembering.
    potential = v_of_rho(
        density,
        calculation.basis.dense,
        calculation.system.cell,
        calculation.rho_core,
        calculation.functional,
        calculation.rho_core_g,
        calculation.quantization_axis,
    )
    return 0.5 * (potential.v_scf[0] - potential.v_scf[1])


def transverse_kernel_field(
    calculation,
    density,
    *,
    density_threshold: float = DENSITY_THRESHOLD,
    polarization_threshold: float = POLARIZATION_THRESHOLD,
) -> jnp.ndarray:
    """``f_xc^{+-}(r) = B_xc(r)/m(r)`` on the dense grid, ``(n1, n2, n3)``, Ry.

    Three branches, and only the first is the formula:

    * ``|m| > polarization_threshold n``: the ratio itself;
    * ``|m|`` below that but the density above ``density_threshold``: the
      ``m -> 0`` limit, :func:`node_limit`;
    * density below ``density_threshold``: zero.
    """
    field = exchange_field(calculation, density)
    density = collinear_channels(calculation, density)
    charge = density[0] + density[1]
    magnetization = density[0] - density[1]

    dense = charge > density_threshold
    polarized = jnp.abs(magnetization) > polarization_threshold * jnp.abs(charge)

    # The double ``where``: the *denominator* is made safe before the division
    # so that neither branch ever evaluates a division by zero. Taking only the
    # outer ``where`` leaves a NaN that survives the selection.
    safe = jnp.where(polarized, magnetization, 1.0)
    ratio = field / safe

    # **The limit at the density ``B_xc`` was built at**, which under a
    # nonlinear core correction is the valence plus the core: ``exchange_field``
    # evaluates the functional at ``n + n_core``, so the ratio tends to
    # ``dB/dm`` there, and the limit at the valence alone is a step at the
    # window (local exchange scales as ``n^(-2/3)``, so 1.59x where the core
    # equals the valence; AUDIT-2026-11-20b #15). The masks stay on the
    # valence density, which is what ``m`` is measured against.
    total = charge
    if calculation.rho_core is not None:
        total = charge + jnp.real(jnp.asarray(calculation.rho_core))
    limit = node_limit(calculation.functional, total)
    return jnp.where(dense, jnp.where(polarized, ratio, limit), 0.0)


def node_limit(functional, charge) -> jnp.ndarray:
    """``dB_xc/dm`` at ``m = 0``, which is what ``B_xc/m`` tends to.

    One directional derivative of the functional's own spin potential along
    ``(+1/2, -1/2)`` in the two channel densities -- the direction that changes
    ``m`` at fixed ``n``. ``B_xc = (v_up - v_dn)/2``, so the limit is half the
    splitting's derivative, and that is exactly Elk's longitudinal entry
    ``(f_uu - 2 f_ud + f_dd)/4`` written as a derivative instead of as four
    second derivatives.

    **The local part only**, and deliberately: for a gradient-corrected
    functional the true limit carries gradient terms, and evaluating them means
    differentiating through ``gradcorr`` at exactly the points where ``|m|``
    has a node -- which is P45's diverging ``dv_of_drho``, the object that has
    NaNs on 1504 of triplet O2's grid points. The local limit is finite there
    and is right to the order the local part dominates. It is used on a set of
    measure zero plus a window, so what it must be is *finite and of the right
    size*, not exact.
    """
    charge = jnp.asarray(charge)
    half = 0.5 * charge

    def splitting(pair):
        potential = functional.spin_potential(pair)
        return 0.5 * (potential[0] - potential[1])

    channels = jnp.stack([half, half])
    tangent = jnp.stack([0.5 * jnp.ones_like(half), -0.5 * jnp.ones_like(half)])
    _, derivative = jax.jvp(splitting, (channels,), (tangent,))
    return derivative


def transverse_kernel_matrix(calculation, density, sphere, **kwargs) -> jnp.ndarray:
    """``F(G, G') = ftilde(G' - G)`` over the response sphere, ``(nm, nm)``.

    The index order is the transposed one and it is not a slip. A transverse
    perturbation of wavevector ``q`` and the ``rho_up,dn`` block it drives are
    both expanded in ``e^{-i(q+G).r}`` -- the up state sits at ``k`` and the
    down state at ``k + q``, so their product carries ``-q`` -- and multiplying
    such an expansion by a lattice-periodic ``F(r)`` gives
    ``(F g)_G = sum_G' ftilde(G' - G) g_G'``. Since ``F`` is real,
    ``ftilde(-K) = conj(ftilde(K))``, so getting this backwards conjugates the
    kernel: invisible on any centrosymmetric cell and wrong elsewhere.
    """
    field = transverse_kernel_field(calculation, density, **kwargs)
    grid = np.asarray(calculation.basis.dense.grid)
    coefficients = jnp.fft.fftn(field) / float(np.prod(grid))

    miller = np.asarray(sphere.miller)
    index = (miller[None, :, :] - miller[:, None, :]) % grid
    return coefficients[index[..., 0], index[..., 1], index[..., 2]]


def _pairs(chi0):
    triples = np.asarray(chi0.hubbard, dtype=int).reshape(-1, 3)
    return triples[:, 0], triples[:, 1], triples[:, 2]


def hubbard_moment(calculation, ns, chi0) -> np.ndarray:
    """``(ns_up - ns_dn)_ca / Omega`` on the Hubbard channel's pairs, ``(np,)``.

    The channel's half of the target ``m`` of the identity, from the closure
    sum: the entry for ``O_p = |phi_a><phi_c|`` is ``<O_p^dagger>/Omega``
    summed over the occupied states of each channel, and
    ``<psi|phi_c><phi_a|psi>`` is ``ns_ca`` in
    :func:`~defuqumat.hubbard.occupations.occupation_matrix`'s convention
    (``ns_ac = sum w conj(<phi_a|psi>) <phi_c|psi>``). The ``1/Omega`` is what
    puts the channel on the plane waves' footing, ``m(G)`` being a density.
    """
    ns = np.asarray(ns)
    slot, a, c = _pairs(chi0)
    volume = float(calculation.system.cell.volume)
    return (ns[0, slot, c, a] - ns[1, slot, c, a]) / volume


def hubbard_field(calculation, ns, chi0) -> np.ndarray:
    """``(v_up - v_dn)_ac / 2`` on the Hubbard channel's pairs, ``(np,)``, Ry.

    The coefficient of ``O_p = |phi_a><phi_c|`` in ``(H_up - H_dn)/2``, since
    :class:`~defuqumat.hubbard.operator.HubbardTerm` applies
    ``sum v_ac |phi_a><phi_c|``: the channel's half of ``B``, with the
    potential differentiated from the energy as the SCF does it.
    """
    from defuqumat.hubbard.energy import hubbard_potential

    potential = np.asarray(
        hubbard_potential(jnp.asarray(ns), calculation.hubbard_coefficients))
    slot, a, c = _pairs(chi0)
    return 0.5 * (potential[0, slot, a, c] - potential[1, slot, a, c])


def hubbard_kernel(calculation, chi0) -> np.ndarray:
    """The Hubbard channel's kernel, ``(np,)``: ``-(U_eff + J0) Omega / 2``.

    **The rotation argument of the module docstring, on the correlated
    block.** The simplified functional's spin-dependent part is
    ``-(U_eff/2) sum_s Tr(ns_s ns_s) + (J0/2) sum_s Tr(ns_s ns_-s)``, whose
    derivative makes ``(v_up - v_dn)/2 = -(U_eff + J0)/2 (ns_up - ns_dn)^T``:
    linear in the block's moment, with one coefficient per atom. A rotation
    of the moment rotates that field with it, so the transverse kernel is the
    same coefficient, and with the channel's moment carrying ``1/Omega``
    (:func:`hubbard_moment`) it is multiplied by the volume. ``U_eff`` and
    ``J0`` are ``coefficients_from_setup``'s ``2 quadratic`` and
    ``2 exchange``.

    The other flavours are refused in
    :func:`~defuqumat.tddft.spinchi0.require_a_transverse_regime`, and
    :func:`response_kernel` checks the relation on the converged ``ns``
    before trusting it.
    """
    coefficients = calculation.hubbard_coefficients
    per_slot = np.asarray(coefficients["quadratic"]) + np.asarray(coefficients["exchange"])
    slot, _, _ = _pairs(chi0)
    return -per_slot[slot] * float(calculation.system.cell.volume)


def response_kernel(calculation, density, chi0, ns=None, **kwargs) -> np.ndarray:
    """The whole kernel over ``chi0``'s channels, ``(nm, nm)``.

    ``F(G, G')`` (:func:`transverse_kernel_matrix`) on the plane waves and,
    under a Hubbard ``U``, :func:`hubbard_kernel` on the diagonal of the
    Hubbard channel, with no coupling between the two: the Hubbard energy is a
    functional of ``ns`` alone and ``E_xc`` of the grid density alone. Before
    the Hubbard block is used, ``K m = B`` is checked on the converged ``ns``
    (it is ``F m = B_xc`` for that channel), which is what would catch a
    functional whose field is not linear in the block's moment.
    """
    grid_part = np.asarray(
        transverse_kernel_matrix(calculation, jnp.asarray(density), chi0.sphere, **kwargs))
    if not chi0.hubbard:
        return grid_part
    if ns is None:
        raise ValueError(
            "the kernel of a run with a Hubbard U needs the converged "
            "occupation matrix: pass ns = scf_result.ns"
        )
    kernel = hubbard_kernel(calculation, chi0)
    field = hubbard_field(calculation, ns, chi0)
    moment = hubbard_moment(calculation, ns, chi0)
    scale = max(float(np.abs(field).max()), 1.0e-12)
    if np.abs(kernel * moment - field).max() > 1.0e-8 * scale:
        raise RuntimeError(  # pragma: no cover -- the flavours are refused
            "the Hubbard channel's exchange field is not -(U_eff + J0)/2 times "
            "its moment on this occupation matrix, so its kernel is not the "
            "one hubbard_kernel writes down"
        )
    nm = grid_part.shape[0]
    total = np.zeros((nm + kernel.size,) * 2, dtype=grid_part.dtype)
    total[:nm, :nm] = grid_part
    total[nm:, nm:] = np.diag(kernel)
    return total


def goldstone_residual(chi0, calculation, density, index: int = 0, ns=None,
                       **kwargs) -> float:
    """How far ``X_0 B_xc = m`` is from holding, relative to ``|m|``.

    **The one check on a magnon that needs no second code and has no free
    parameter.** A global spin rotation costs no energy, so the interacting
    transverse response must have a pole at ``omega = 0`` when ``q = 0``:
    ``1 - X_0 F`` is singular there, with ``m`` its null vector. Since
    ``F m = B_xc`` identically, that is the same statement as

        X_0(q = 0, omega = 0) B_xc = m.

    It is exact only with a complete band set *and* a complete G-set, so what
    comes back is a **double truncation** and it converges in both: on a
    ferromagnetic hydrogen chain, 8.0 -> 0.50 per cent over ``nbnd`` 12 -> 140
    at a fixed sphere, and 20 -> 2 per cent over ``ecut_response`` 2 -> 16 Ry at
    a fixed band count. Read it before believing a dispersion; a factor of two
    in the response's normalisation fails it by a factor of two.

    ``index`` selects the frequency, which must be ``omega = 0`` with **no
    broadening** -- an ``eta`` puts an ``O(eta)`` error into the identity that
    reads as an assembly bug. Under a uniform applied field it is the Larmor
    frequency instead, ``2 B``
    (:func:`~defuqumat.tddft.spinchi0.larmor_frequency`): ``B_xc`` here is
    field-free, the states are not, and the identity closes where the Zeeman
    term in ``H_up - H_dn`` is cancelled by the frequency.
    """
    field = np.asarray(exchange_field(calculation, jnp.asarray(density)))
    channels = np.asarray(collinear_channels(calculation, density))
    magnetization = channels[0] - channels[1]
    grid = np.asarray(calculation.basis.dense.grid)
    miller = np.asarray(chi0.sphere.miller) % grid

    def plus(f):
        # The coefficient in an ``e^{-i(q+G).r}`` expansion, which for a real
        # field is the conjugate of the ordinary transform -- the same
        # convention :func:`transverse_kernel_matrix` transposes for.
        coefficients = np.fft.fftn(f) / float(np.prod(grid))
        return np.conj(coefficients[miller[:, 0], miller[:, 1], miller[:, 2]])

    target = plus(magnetization)
    source = plus(field)
    if chi0.hubbard:
        # The Hubbard channel's halves of ``m`` and ``B`` (I61): the identity
        # is one equation over every channel ``X_0`` is a matrix over, and
        # without them ``H_up - H_dn`` is not ``2 B`` and it does not close.
        if ns is None:
            raise ValueError(
                "the Goldstone identity of a run with a Hubbard U needs the "
                "converged occupation matrix: pass ns = scf_result.ns"
            )
        target = np.concatenate([target, hubbard_moment(calculation, ns, chi0)])
        source = np.concatenate([source, hubbard_field(calculation, ns, chi0)])
    got = np.asarray(chi0.x[index]) @ source
    return float(np.linalg.norm(got - target) / np.linalg.norm(target))
