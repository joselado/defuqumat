"""Turning each magnetic atom during a noncollinear SCF: Stage 6d of
``plans/spin-orbital-model.md``, designed in ``notes/spin-orbital/stage6/TURN-DESIGN.md``.

**What is slow, and why the mixer cannot fix it.** When two magnetic sublattices
start at a relative angle away from their fixed point, the output moment of each
atom leans off its input only by the exchange between the atoms over the onsite
splitting. On the iron pair started 90 degrees apart this lean is a fraction of a
degree per iteration, so a mixer that takes a fraction ``beta`` of the residual
turns the pair slowly, and ``dr2``, which goes as the square of the lean, can fall
below ``conv_thr`` with the angle still moving (``PLAN.md`` P187).

**What is done instead.** Each turned atom ``a`` gets a rotation vector
``omega_a`` and a weight ``w_a(r)``, a partition of unity over the turned atoms.
After the mix the input magnetization at ``r`` is rotated by ``Omega(r) =
sum_a w_a(r) omega_a`` (a rotation at every point, so ``n`` and ``|m|`` are kept
pointwise), ``becsum`` and ``ns`` of atom ``b`` rigidly by ``Omega(tau_b)``, and
the mixer's history with them. The rotation vectors come from one joint
quasi-Newton step over all atoms, driven by the residual torque

    T_a = integral of w_a (m_out - m_in) x B_in

plus its PAW and Hubbard partners. ``T_a`` is minus the gradient of the
Harris-Foulkes energy in ``omega_a`` for LSDA and ``'kubler'`` (the field turns
with ``m`` at every point), and a search direction that vanishes with the
residual for any other field. It is linear in the residual, so it is zero at
self-consistency whatever the weights are, no step is taken there, and the fixed
point cannot move.

**The partition is a smoothed Voronoi cell.** ``w_a`` is the softmax of
``-d_a^2 / 2 s^2``; across the bisector of two atoms a distance ``L`` apart it goes
from 0.12 to 0.88 over ``4 s^2 / L`` (0.42 bohr on the iron pair at the default
``s = 0.7``), so every point follows its nearest turned atom, and equal turns of
every atom are the global rotation exactly.

**The band limit.** A product of a weight and the magnetization has Fourier
components outside the dense sphere, which neither the stopping test nor the
default fit reads. So the *change* a turn makes is projected on the sphere the
magnetization lives on (the dense list, or on a spiral the displaced list of the
transverse pair), and the rest of the field is left as it was.

The driver wiring is in :func:`~defuqumat.scf.driver.run_scf` (``turn_sites``).
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from defuqumat.scf.orientation import MIN_SECANT, rotate_ns, spin_turned_ns

__all__ = [
    "SiteWeights", "SiteStepper", "SiteTurn", "TURN_SIGN", "build_site_weights",
    "rotation_field", "turn_vectors", "turn_density", "rotation_matrices",
    "turn_becsum", "turn_ns", "turned_ns_first_order", "site_torques",
    "atom_pairing_torques", "site_frozen_rows", "update_mask", "turned_start",
    "projected_gradient", "resolve_site_torque_conv_thr",
    "refuse_turning_sites", "SITE_TURN_HISTORIES",
]

#: The sign of the step against the torque. ``+1`` steps along ``+T_a``, which
#: is down the Harris-Foulkes energy. Kept as a module constant so that the test
#: of the sign can run with ``-1``, as ``HUBBARD_TORQUE`` is kept in the driver.
TURN_SIGN = 1.0

#: Whether the PAW one-centre and the Hubbard shares are added to the grid
#: torque. Kept as switches only for the tests that measure what each share is
#: worth, as I112 measured it for the global torque.
PAW_SHARE = True
HUBBARD_SHARE = True

#: Below this smallest own weight inside a PAW sphere the setup warns.
PAW_WEIGHT_FLOOR = 0.9

#: The width ``s`` of the partition, bohr.
DEFAULT_WIDTH = 0.7

#: Below this ``theta^2`` the Rodrigues coefficients are their series.
_SERIES = 1.0e-8

#: ``site_turn_history``: what the mixer's history does at a turn.
SITE_TURN_HISTORIES = ("rotate", "drop")

#: An inactive atom becomes active again only above this multiple of
#: ``site_moment_min``, so a moment at the threshold does not flip the mask at
#: every iteration.
MASK_HYSTERESIS = 1.25


class SiteWeights(eqx.Module):
    """The partition of unity over the turned atoms.

    ``weights`` is ``(N_t, n1, n2, n3)`` on the dense grid and sums to one at
    every point; ``at_atoms`` is ``(N_t, nat)``, ``w_a(tau_b)``, which is how a
    quantity of atom ``b`` (its ``becsum``, its ``ns``) takes the rotation field.
    """

    weights: jnp.ndarray
    at_atoms: jnp.ndarray
    atoms: tuple = eqx.field(static=True)
    width: float = eqx.field(static=True)


def _softmax_weights(distances: np.ndarray, width: float) -> np.ndarray:
    """``exp(-d_a^2/2s^2) / sum_b exp(-d_b^2/2s^2)`` per row, shifted for range."""
    logits = -0.5 * (distances / width) ** 2
    logits = logits - logits.max(axis=1, keepdims=True)
    values = np.exp(logits)
    return values / values.sum(axis=1, keepdims=True)


def build_site_weights(cell, structure, grid, atoms, width: float = DEFAULT_WIDTH
                       ) -> SiteWeights:
    """The weights of :class:`SiteWeights`, on the host, in the cell's real dtype.

    ``d_a`` is the minimum-image distance of ``scf/locals.py`` (the eight corners
    of the folded difference), so the weights are periodic.
    """
    from defuqumat.scf.locals import _grid_points, _minimum_image_distances

    atoms = tuple(int(a) for a in atoms)
    width = float(width)
    if width <= 0.0:
        raise ValueError(f"site_turn_width = {width} must be positive (bohr)")
    at = np.asarray(cell.at)
    positions = np.asarray(structure.positions_crystal(cell)) % 1.0
    centres = positions[list(atoms)]
    grid = tuple(int(n) for n in grid)
    distances = _minimum_image_distances(_grid_points(grid), centres, at)
    weights = _softmax_weights(distances, width).T.reshape((len(atoms),) + grid)
    at_atoms = _softmax_weights(
        _minimum_image_distances(positions, centres, at), width).T
    real = cell.precision.real
    return SiteWeights(jnp.asarray(weights, dtype=real),
                       jnp.asarray(at_atoms, dtype=real), atoms, width)


def rotation_field(weights, omegas) -> jnp.ndarray:
    """``Omega(r) = sum_a w_a(r) omega_a``, ``(3, n1, n2, n3)``."""
    weights = jnp.asarray(weights)
    omegas = jnp.asarray(omegas).astype(weights.dtype)
    return jnp.einsum("a...,ac->c...", weights, omegas)


def _rodrigues(theta2):
    """``sin t / t`` and ``(1 - cos t) / t^2`` as functions of ``t^2``.

    Their series below :data:`_SERIES`, under a ``jnp.where`` whose other branch
    gets a safe argument, so that no norm of ``Omega`` is ever taken at zero (the
    trap of ``abs`` at a forced zero: the tests differentiate through
    ``omega = 0``).
    """
    small = theta2 < _SERIES
    safe = jnp.where(small, jnp.ones_like(theta2), theta2)
    theta = jnp.sqrt(safe)
    a = jnp.where(small, 1.0 - theta2 / 6.0 + theta2 ** 2 / 120.0,
                  jnp.sin(theta) / theta)
    b = jnp.where(small, 0.5 - theta2 / 24.0 + theta2 ** 2 / 720.0,
                  (1.0 - jnp.cos(theta)) / safe)
    return a, b


def turn_vectors(vectors, omega) -> jnp.ndarray:
    """``exp([Omega]x) v`` pointwise; ``vectors`` and ``omega`` are ``(3, ...)``."""
    vectors = jnp.asarray(vectors)
    omega = jnp.asarray(omega).astype(vectors.dtype)
    a, b = _rodrigues(jnp.sum(omega * omega, axis=0))
    cross = jnp.cross(omega, vectors, axis=0)
    double = jnp.cross(omega, cross, axis=0)
    return vectors + a * cross + b * double


def turn_density(rho, omega_field) -> jnp.ndarray:
    """The four-channel density with its magnetization turned by ``Omega(r)``."""
    rho = jnp.asarray(rho)
    return jnp.concatenate([rho[:1], turn_vectors(rho[1:4], omega_field)])


def rotation_matrices(omegas) -> jnp.ndarray:
    """``exp([w]x)`` for ``(..., 3)`` rotation vectors, traceable, ``(..., 3, 3)``."""
    omegas = jnp.asarray(omegas)
    a, b = _rodrigues(jnp.sum(omegas * omegas, axis=-1))
    zero = jnp.zeros_like(omegas[..., 0])
    x, y, z = omegas[..., 0], omegas[..., 1], omegas[..., 2]
    k = jnp.stack([jnp.stack([zero, -z, y], -1),
                   jnp.stack([z, zero, -x], -1),
                   jnp.stack([-y, x, zero], -1)], -2)
    eye = jnp.eye(3, dtype=omegas.dtype)
    return eye + a[..., None, None] * k + b[..., None, None] * (k @ k)


def turn_becsum(becsum, species_atoms, omega_at) -> tuple:
    """Channels 1 to 3 of each atom's ``becsum`` turned by ``R(omega_at[atom])``.

    ``becsum`` is one ``(nspin_mag, nat_t, nh, nh)`` array per species (``None``
    for a norm-conserving one), ``omega_at`` is ``(nat, 3)``.
    """
    omega_at = jnp.asarray(omega_at)
    out = []
    for values, atoms in zip(becsum, species_atoms):
        if values is None or not len(atoms):
            out.append(values)
            continue
        values = jnp.asarray(values)
        turns = rotation_matrices(omega_at[np.asarray(atoms)]).astype(values.dtype)
        moment = jnp.einsum("nij,jn...->in...", turns, values[1:4])
        out.append(jnp.concatenate([values[:1], moment]))
    return tuple(out)


#: :func:`turn_becsum` compiled once per species layout (``species_atoms`` static):
#: eager, the becsum blocks were most of what was left of a turn of the history.
_turn_becsum_compiled = jax.jit(turn_becsum, static_argnums=(1,))


def turn_ns(ns, slot_atoms, omega_at) -> np.ndarray:
    """Each slot of a spinor ``ns`` turned by :func:`rotate_ns` at its atom's vector."""
    ns = np.array(ns, copy=True)
    omega_at = np.asarray(omega_at)
    for slot, atom in enumerate(slot_atoms):
        ns[:, slot:slot + 1] = rotate_ns(ns[:, slot:slot + 1], omega_at[atom])
    return ns


def turned_ns_first_order(ns, slot_atoms, omega_at) -> jnp.ndarray:
    """:func:`turn_ns` to first order, traceable (:func:`spin_turned_ns` per slot)."""
    ns = jnp.asarray(ns)
    omega_at = jnp.asarray(omega_at)
    blocks = [spin_turned_ns(ns[:, slot:slot + 1], omega_at[atom])
              for slot, atom in enumerate(slot_atoms)]
    return jnp.concatenate(blocks, axis=1)


def site_torques(weights, rho_in, rho_out, v_in, volume) -> jnp.ndarray:
    """The grid block of ``T_a``, ``(N_t, 3)`` in Ry per radian.

    ``(Omega/n) sum_r w_a (m_out - m_in) x B_in``, with ``B_in`` the components
    1 to 3 of the input potential. It is the derivative at ``omega = 0`` of
    ``<B_in, turn_density(m_out - m_in)>`` (``test_site_turn.py`` holds the two
    to each other).
    """
    weights = jnp.asarray(weights)
    delta = jnp.real(jnp.asarray(rho_out)[1:4] - jnp.asarray(rho_in)[1:4])
    field = jnp.real(jnp.asarray(v_in)[1:4])
    cross = jnp.cross(delta, field, axis=0)
    scale = volume / cross[0].size
    return scale * jnp.einsum("a...,c...->ac", weights, cross)


def atom_pairing_torques(pairing, nat: int, dtype) -> jnp.ndarray:
    """``(nat, 3)``: the derivative of ``pairing(omega_at)`` per atom and axis, at zero.

    ``pairing`` takes one rotation vector per atom; this is ``tau_b`` of a block
    of atom quantities, and ``T_a = sum_b w_a(tau_b) tau_b`` follows by
    ``at_atoms @``. Forward mode, ``3 nat`` columns.
    """
    return jax.jacfwd(pairing)(jnp.zeros((nat, 3), dtype=dtype))


def site_frozen_rows(moments, active, common: bool = True,
                     phase_only: bool = False) -> np.ndarray:
    """Orthonormal rows ``(k, 3 N_t)`` that the stepper does not move along.

    Every component of a masked atom; for each active atom the rotation about
    its own site moment, which moves nothing; the common rotations of the active
    atoms, the zero modes without spin-orbit coupling; and on a spiral
    (``phase_only``) the ``x`` and ``y`` components of every atom and the common
    phase, so that only relative phases about the spiral axis are left.
    """
    moments = np.asarray(moments, dtype=float).reshape(-1, 3)
    active = np.asarray(active, dtype=bool).reshape(-1)
    n = len(moments)
    rows = []

    def unit(a, c):
        row = np.zeros((n, 3))
        row[a, c] = 1.0
        return row.ravel()

    for a in range(n):
        if not active[a]:
            rows.extend(unit(a, c) for c in range(3))
        elif phase_only:
            rows.extend(unit(a, c) for c in (0, 1))
        else:
            length = float(np.linalg.norm(moments[a]))
            if length > 0.0:
                row = np.zeros((n, 3))
                row[a] = moments[a] / length
                rows.append(row.ravel())
    if common and active.any():
        for c in ((2,) if phase_only else (0, 1, 2)):
            row = np.zeros((n, 3))
            row[active, c] = 1.0
            rows.append(row.ravel())
    if not rows:
        return np.zeros((0, 3 * n))
    q, r = np.linalg.qr(np.array(rows).T)
    keep = np.abs(np.diag(r)) > 1.0e-10
    return q[:, keep].T.copy()


def update_mask(lengths, previous, minimum: float) -> np.ndarray:
    """Which atoms are turned: ``|M_a|`` above ``minimum``, with hysteresis.

    An active atom stays active down to ``minimum``; an inactive one comes back
    only above ``MASK_HYSTERESIS * minimum``.
    """
    lengths = np.asarray(lengths, dtype=float)
    if previous is None:
        return lengths >= minimum
    previous = np.asarray(previous, dtype=bool)
    return np.where(previous, lengths >= minimum,
                    lengths > MASK_HYSTERESIS * minimum)


def resolve_site_torque_conv_thr(threshold, conv_thr: float) -> float:
    """``site_torque_conv_thr`` for a run: the number asked for, or ``sqrt(conv_thr)``.

    **Why the default follows ``conv_thr``, and not an angle.** The residual
    torque is linear in the residual and ``dr2`` is quadratic in it, so a torque
    threshold of ``sqrt(conv_thr)`` asks for a residual of the order ``conv_thr``
    already asks for. Measured on the arms of the record (the second read,
    ``review_turn/traces.log``), the median of ``T / sqrt(dr2)`` is 0.19 on the
    iron pair, 0.07 to 0.15 on the ultrasoft spiral and 0.01 on the PAW + U
    chain, all below one, so the torque stop holds none of them past
    ``conv_thr``; the absolute 1e-6 of the first version held the iron pair to
    ``dr2`` of 4e-12 to 1e-11 whatever ``conv_thr`` was. It still holds a run
    whose residual is mostly the turn of the angles, the case the stop is for.
    An angle on the step the stepper would take was the other choice, and it is
    not taken: that step comes from the BFGS curvature, which near convergence
    is measured on the step alone while the mixer also moves the angles, and on
    the iron pair it was 40 times too small (a step of 9e-4 rad at a torque of
    1.1e-6, ``TURN-RECORD.md``), so an angle tolerance would have held the run
    on the stepper's error.
    """
    if threshold is None:
        return float(np.sqrt(float(conv_thr)))
    threshold = float(threshold)
    if threshold <= 0.0:
        raise ValueError(f"site_torque_conv_thr = {threshold} must be positive "
                         "(Ry per radian), or None for sqrt(conv_thr)")
    return threshold


def projected_gradient(torques, moments, previous_active, moment_min: float,
                       phase_only: bool = False):
    """What the stepper moves along and what the stop reads, from the torques.

    ``torques`` is ``T_a`` ``(N_t, 3)``, ``moments`` the input site moments
    ``(N_t, 3)``. Returns ``(gradient, frozen, active, largest)``: ``dE/domega =
    -TURN_SIGN T_a`` with the masked atoms, the turn about each moment and the
    common rotations taken out (:func:`site_frozen_rows`), the frozen rows, the
    mask (:func:`update_mask` against ``previous_active``), and the largest
    per-atom norm of the gradient, which is what ``site_torque_conv_thr`` is
    compared with (the Opus review of the design: the raw ``|T_a|`` carries the
    common rotation, the solver's noise without the coupling).
    """
    moments = np.asarray(moments, dtype=float).reshape(-1, 3)
    active = update_mask(np.linalg.norm(moments, axis=1), previous_active, moment_min)
    n = 3 * len(moments)
    frozen = (site_frozen_rows(moments, active, phase_only=phase_only)
              if active.any() else np.eye(n))
    gradient = (-TURN_SIGN * np.asarray(torques, dtype=float)).reshape(-1)
    gradient = (gradient - frozen.T @ (frozen @ gradient)).reshape(-1, 3)
    return gradient, frozen, active, float(np.linalg.norm(gradient, axis=1).max())


class SiteStepper:
    """The joint quasi-Newton step over every turned atom's rotation vector.

    ``propose(gradient, accuracy, frozen, active)`` takes ``dE/domega``
    ``(N_t, 3)`` in Ry per radian (minus the torque) and returns the rotation
    vectors ``(N_t, 3)`` to turn the input by, or ``None``. The rules of
    :class:`~defuqumat.scf.orientation.OrientationStepper` are kept (the first
    step along ``-g``, BFGS with its three conditions, the fall back when the
    quasi-Newton step is not a descent direction), and three are changed
    (``TURN-DESIGN.md``, "The step"):

    * the bound is per atom, on the largest ``|omega_a|``;
    * the radius is halved when the gradient changed sign along the last step,
      ``g . s > 0``, to half that step's largest per-atom length (floor
      ``trust / 1024``), and grows by 1.5 otherwise; the global rule, halve when
      the torque did not fall, stalls on a cosine started past 90 degrees;
    * where no curvature is known the step along ``-g`` starts at
      ``first_step`` and grows by 1.5 a step, so a concave stretch, where every
      secant has ``s . y < 0`` and is skipped, is crossed at the radius.

    When the set of active atoms changes, the inverse Hessian and the previous
    pair are forgotten and the radius goes back to ``trust``.
    """

    #: ``'overshoot'`` halves on ``g . s > 0``; ``'no-fall'`` is the global
    #: stepper's rule, halve when ``|g|`` did not fall, kept only for the test
    #: that shows it stalls past 90 degrees.
    _halve_on = "overshoot"

    def __init__(self, n_sites: int, trust: float = 0.3, first_step: float = 0.05,
                 start: float = 1.0e-3):
        self.n = 3 * int(n_sites)
        self.trust = float(trust)
        self.first_step = float(first_step)
        self.start = float(start)
        if self.trust <= 0.0:
            raise ValueError(f"site_turn_trust = {trust} must be positive (radians)")
        self.radius = self.trust
        self.inverse_hessian = None
        self.previous_gradient = None
        self.previous_step = None
        self.active = None
        self.steps = 0

    def _forget(self):
        self.inverse_hessian = None
        self.previous_gradient = None
        self.previous_step = None
        self.radius = self.trust

    @staticmethod
    def _largest(vector) -> float:
        return float(np.linalg.norm(np.asarray(vector).reshape(-1, 3), axis=1).max())

    def propose(self, gradient, accuracy: float, frozen, active=None):
        g = np.asarray(gradient, dtype=float).reshape(self.n)
        frozen = np.asarray(frozen, dtype=float).reshape(-1, self.n)
        project = np.eye(self.n) - frozen.T @ frozen
        g = project @ g
        if active is not None:
            key = tuple(bool(x) for x in np.asarray(active).reshape(-1))
            if self.active is not None and key != self.active:
                self._forget()
            self.active = key
        if accuracy > self.start:
            # The previous pair is kept across the iterations in which no step
            # is taken, as the global stepper keeps it.
            return None
        if self.previous_step is not None:
            s = self.previous_step
            y = g - self.previous_gradient
            if self._halve_on == "overshoot":
                halve = float(g @ s) > 0.0
                shorter = 0.5 * min(self.radius, self._largest(s))
            else:
                halve = float(np.linalg.norm(g)) >= float(
                    np.linalg.norm(self.previous_gradient))
                shorter = 0.5 * self.radius
            if halve:
                self.radius = max(shorter, self.trust / 1024.0)
            else:
                self.radius = min(1.5 * self.radius, self.trust)
            sy = float(s @ y)
            if (float(np.linalg.norm(s)) > MIN_SECANT and sy > 0.0
                    and sy > 1.0e-12 * float(np.linalg.norm(s) * np.linalg.norm(y))):
                if self.inverse_hessian is None:
                    self.inverse_hessian = (sy / float(y @ y)) * np.eye(self.n)
                rho = 1.0 / sy
                left = np.eye(self.n) - rho * np.outer(s, y)
                self.inverse_hessian = (left @ self.inverse_hessian @ left.T
                                        + rho * np.outer(s, s))
        if float(np.linalg.norm(g)) == 0.0:
            return None
        step = None
        if self.inverse_hessian is not None:
            step = -project @ (self.inverse_hessian @ g)
            if float(step @ g) >= 0.0:
                step = None
        if step is None:
            length = self.first_step
            if self.previous_step is not None:
                length = max(self.first_step, 1.5 * self._largest(self.previous_step))
            step = -g * (length / self._largest(g))
        largest = self._largest(step)
        if largest > self.radius:
            step = step * (self.radius / largest)
        self.previous_gradient = g
        self.previous_step = step
        self.steps += 1
        return step.reshape(-1, 3)


def refuse_turning_sites(calculation, *, mixing_mode, scf_solver, mixing_space,
                         rotate_moments, pools, atoms, history="rotate") -> tuple:
    """Every regime ``turn_sites`` does not take, by name; returns the turned atoms.

    ``TURN-DESIGN.md``, "Guards", one clause each. ``atoms`` is ``True`` (the atoms
    with a nonzero starting moment of the *system*, ``System.local_moments``) or a
    list of atom indices. So a run seeded by ``starting_density`` on a system with
    no starting moments is refused as having fewer than two turned atoms under
    ``True``; name the atoms then. ``mixing_space`` is resolved as the driver
    resolves it (``None`` is ``DEFAULT_MIXING_SPACE``), so a default that moved
    to ``'g'`` would be refused here too.
    """
    from defuqumat.scf.solvers import get_scf_solver

    if str(history).lower() not in SITE_TURN_HISTORIES:
        raise ValueError(
            f"site_turn_history = {history!r}; it takes "
            f"{', '.join(repr(h) for h in SITE_TURN_HISTORIES)}")
    system = calculation.system
    if not calculation.noncolin or calculation.nspin_mag != 4:
        raise ValueError(
            "turn_sites needs a noncollinear run with a magnetization (noncolin = "
            ".true. and a starting moment): a collinear run has one axis, so there "
            "is no relative angle to turn")
    nat = int(system.structure.nat)
    if atoms is True:
        moments = _starting_moments(system)
        chosen = tuple(int(a) for a in range(nat) if np.linalg.norm(moments[a]) > 0.0)
    else:
        chosen = tuple(sorted({int(a) for a in atoms}))
        bad = [a for a in chosen if not 0 <= a < nat]
        if bad:
            raise ValueError(f"turn_sites names atoms {bad}, and the cell has {nat}")
    if len(chosen) < 2:
        raise ValueError(
            f"turn_sites needs at least two turned atoms, and {len(chosen)} were "
            "found: the turn of one atom is the global rotation, which without "
            "spin-orbit coupling is a zero mode")
    if rotate_moments:
        raise ValueError(
            "turn_sites together with rotate_moments: two steppers would move the "
            "same coordinates")
    if bool(system.lspinorb) and float(system.soc_scale) != 0.0:
        raise NotImplementedError(
            "turn_sites with spin-orbit coupling: the physics allows it, but on a "
            "fully relativistic ultrasoft or PAW dataset becsum is not a vector "
            "under a spin rotation and the per-atom turn has no turned states to "
            "correct it with, and no canted norm-conserving cell is checked; it is "
            "Stage 7's")
    field = calculation.magnetic_field
    if field is not None:
        raise NotImplementedError(
            "turn_sites with a magnetic field or a constraint on the moments: a "
            "constraining field is not parallel to m and changes between "
            "iterations, so the residual torque is not the gradient of one energy; "
            "turning the free rows of 'atomic fsm direction' is an open point")
    hubbard = getattr(calculation, "hubbard", None)
    if calculation.is_hubbard and getattr(hubbard, "constraints", None) is not None:
        raise NotImplementedError(
            "turn_sites with a constraint on ns (TENSOR_MOMENTS or an orbital "
            "constraint): the constraint holds the shell while the step turns it")
    if bool(getattr(system, "nosource", False)):
        raise NotImplementedError(
            "turn_sites with nosource: the source-free field has no energy, so the "
            "torque is not the gradient of anything")
    functional = calculation.functional
    if functional.is_meta:
        raise NotImplementedError(
            f"turn_sites with a meta-GGA ({functional.name}): tau has a vector part "
            "that the turn does not rotate")
    if (functional.is_gradient and calculation.noncollinear_gga == "kubler"
            and calculation.quantization_axis is not None):
        raise NotImplementedError(
            "turn_sites under noncollinear_gga = 'kubler' with a signed axis: the "
            "axis is static and is right only for a texture that stays collinear, "
            "and the turn makes it noncollinear; use 'grad_m' or a start that is "
            "not collinear")
    if not system.nosym:
        raise ValueError(
            "turn_sites needs nosym = .true.: an operation of the group maps one "
            "atom on another and would tie their turns")
    if calculation.berry_field is not None:
        raise NotImplementedError(
            "turn_sites with lelfield: the energy is a Berry phase of the states")
    if str(mixing_mode).lower() == "robust":
        raise NotImplementedError(
            "turn_sites with mixing_mode = 'robust': the supervisor judges each "
            "trial on one functional, and the turn moves the input between them")
    if get_scf_solver(scf_solver) is not None:
        raise NotImplementedError(
            f"turn_sites with scf_solver = {scf_solver!r}: the turn acts after the "
            "mix, and a residual solver has no mix")
    from defuqumat.scf.mixing import DEFAULT_MIXING_SPACE, MIXING_SPACES

    space = (DEFAULT_MIXING_SPACE if mixing_space is None
             else MIXING_SPACES.get(str(mixing_space).lower(), str(mixing_space)))
    if space == "g":
        raise NotImplementedError(
            "turn_sites with mixing_space = 'g': the stored density is the smooth "
            "sphere with the shell rebuilt from becsum, and a turn in real space of "
            "that layout is not written")
    if pools is not None and getattr(pools, "size", 1) > 1:
        raise NotImplementedError(
            "turn_sites with k-point pools: not measured; run with one pool")
    return chosen


def _starting_moments(system) -> np.ndarray:
    """``(nat, 3)`` starting moment direction times length, per atom, from the system."""
    return np.asarray(system.local_moments, dtype=float).reshape(-1, 3)


class SiteTurn:
    """The setup of the per-atom turn for one calculation: weights, projection, maps.

    Built once by the driver; every method acts on host or device arrays of the
    loop and returns new ones.
    """

    def __init__(self, calculation, atoms, width: float = DEFAULT_WIDTH):
        from defuqumat.scf.driver import _spiral_pair_index

        self.calculation = calculation
        system = calculation.system
        self.nat = int(system.structure.nat)
        dense = calculation.basis.dense
        self.grid = tuple(int(n) for n in dense.grid)
        self.weights = build_site_weights(system.cell, system.structure, self.grid,
                                          atoms, width)
        self.atoms = self.weights.atoms
        self.volume = float(system.cell.volume)
        self.spiral = bool(calculation.spiral)
        self.fft_index = jnp.asarray(dense.fft_index)
        self.pair_index = None
        if self.spiral:
            index, _ = _spiral_pair_index(calculation)
            self.pair_index = jnp.asarray(index)
        augmentation = getattr(calculation, "augmentation", None)
        self.species_atoms = (tuple(augmentation.species_atoms)
                              if augmentation is not None else ())
        self.slot_atoms = (tuple(int(a) for a in calculation.hubbard.atoms)
                           if calculation.is_hubbard else ())
        self._turn_grid = None

    def paw_sphere_weights(self) -> dict:
        """``{atom: smallest w_a inside its own PAW sphere}`` for each turned PAW atom.

        Inside the sphere the grid density turns by ``Omega(r)`` and ``becsum`` by
        ``Omega(tau_a)``; where the sphere reaches the taper the two differ, which
        is first order in the step and zero at the fixed point (``TURN-DESIGN.md``,
        "``becsum`` and ``ns``"). The radius is the dataset's ``cutoff_r``. Measured
        0.995 on the PAW oxygen chain (``turn_runs/pawweights.log``).
        """
        from defuqumat.scf.locals import _grid_points, _minimum_image_distances

        system = self.calculation.system
        pseudos = getattr(self.calculation, "pseudos", ())
        types = np.asarray(system.structure.types, dtype=int)
        positions = np.asarray(system.structure.positions_crystal(system.cell)) % 1.0
        out = {}
        points = None
        for a, atom in enumerate(self.atoms):
            pseudo = pseudos[types[atom]] if len(pseudos) > types[atom] else None
            paw = getattr(pseudo, "paw", None)
            if paw is None:
                continue
            radius = float(np.asarray(pseudo.r)[min(int(paw.cutoff_index), len(pseudo.r)) - 1])
            if points is None:
                points = _grid_points(self.grid)
            distance = _minimum_image_distances(points, positions[[atom]],
                                                np.asarray(system.cell.at))[:, 0]
            inside = distance <= radius
            if inside.any():
                out[int(atom)] = float(np.asarray(self.weights.weights[a]).reshape(-1)[inside].min())
        return out

    def warn_on_paw_spheres(self, floor: float = PAW_WEIGHT_FLOOR) -> dict:
        """Warn when a turned atom's own weight falls below ``floor`` inside its PAW sphere."""
        import warnings

        weights = self.paw_sphere_weights()
        low = {atom: w for atom, w in weights.items() if w < floor}
        if low:
            warnings.warn(
                f"turn_sites: inside the PAW sphere of atom(s) {sorted(low)} the atom's "
                f"own weight falls to {min(low.values()):.3f} (below {floor}), so the grid "
                f"density and becsum turn by different vectors there; a smaller "
                f"site_turn_width keeps the sphere inside the atom's cell",
                RuntimeWarning, stacklevel=3)
        return weights

    # -- the operation ---------------------------------------------------
    def omega_at(self, omegas) -> np.ndarray:
        """``Omega(tau_b)``, ``(nat, 3)``, the rotation vector at every atom."""
        return np.asarray(self.weights.at_atoms).T @ np.asarray(omegas, dtype=float)

    def project(self, change) -> jnp.ndarray:
        """The magnetization part of a density change on the sphere it lives on.

        Away from a spiral the three components on the dense list; on a spiral
        the transverse pair as one complex field on its displaced list, and
        ``m_z`` and the charge untouched (a phase turn does not change them).
        """
        from defuqumat.basis.fft import g_to_r, r_to_g

        change = jnp.asarray(change)
        if self.spiral:
            from defuqumat.scf.mixing import _from_pair, _to_pair

            pair = _from_pair(_to_pair(change[1:3], self.pair_index, self.grid),
                              self.pair_index, self.grid).astype(change.dtype)
            return jnp.concatenate([change[:1], pair, change[3:4]])
        back = jnp.real(g_to_r(r_to_g(change[1:4], self.fft_index),
                               self.fft_index, self.grid)).astype(change.dtype)
        return jnp.concatenate([change[:1], back])

    def turn_grid(self, rho, omegas) -> jnp.ndarray:
        """``rho`` with its magnetization turned by ``Omega(r)``, the change projected.

        One compiled program per ``SiteTurn`` (built once by the driver), called for
        the input and for every stored entry of the history at a turn: eager, the
        turn of an eight-entry history cost 0.23 s on the iron pair, a fifth of an
        iteration (the second read).
        """
        if self._turn_grid is None:
            def program(rho, omegas):
                turned = turn_density(rho, rotation_field(self.weights.weights, omegas))
                return rho + self.project(turned - rho)

            self._turn_grid = jax.jit(program)
        rho = jnp.asarray(rho)
        return self._turn_grid(rho, jnp.asarray(omegas, dtype=rho.dtype))

    def turn(self, rho, becsum, ns, omegas):
        """The next input turned: ``(rho, becsum, ns)``."""
        omega_at = self.omega_at(omegas)
        rho = self.turn_grid(rho, omegas)
        if becsum:
            becsum = _turn_becsum_compiled(tuple(None if b is None else jnp.asarray(b)
                                                 for b in becsum),
                                           self.species_atoms, jnp.asarray(omega_at))
        if ns is not None and self.slot_atoms:
            ns = jnp.asarray(turn_ns(np.asarray(ns), self.slot_atoms, omega_at))
        return rho, becsum, ns

    # -- what the stepper reads ------------------------------------------
    def site_moments(self, rho) -> np.ndarray:
        """``M_a = integral of w_a m``, ``(N_t, 3)`` in Bohr magnetons."""
        rho = jnp.asarray(rho)
        scale = self.volume / rho[0].size
        return np.asarray(scale * jnp.einsum("a...,c...->ac", self.weights.weights,
                                             jnp.real(rho[1:4])))

    def torques(self, rho_in, rho_out, v_in, *, becsum_in=(), becsum_out=(),
                deband=None, ns_in=None, ns_out=None, v_ns=None) -> np.ndarray:
        """``T_a``, ``(N_t, 3)`` in Ry per radian: the grid, PAW and Hubbard blocks.

        ``deband(becsum)`` is the pairing of the input ``ddd_paw`` with a
        ``becsum`` (the driver's ``_paw_deband``), given on PAW only.
        """
        total = site_torques(self.weights.weights, rho_in, rho_out, v_in, self.volume)
        at_atoms = self.weights.at_atoms
        if deband is not None and becsum_in and PAW_SHARE:
            delta = tuple(None if a is None else jnp.asarray(o) - jnp.asarray(a)
                          for a, o in zip(becsum_in, becsum_out))
            dtype = next(d for d in delta if d is not None).dtype

            def pairing(omega_at):
                return deband(turn_becsum(delta, self.species_atoms, omega_at))

            total = total + at_atoms @ atom_pairing_torques(pairing, self.nat, dtype)
        if (ns_in is not None and v_ns is not None and self.slot_atoms
                and HUBBARD_SHARE):
            delta_ns = jnp.asarray(ns_out) - jnp.asarray(ns_in)
            v_ns = jnp.asarray(v_ns)

            def pairing_ns(omega_at):
                turned = turned_ns_first_order(delta_ns, self.slot_atoms, omega_at)
                return jnp.real(jnp.sum(turned * v_ns))

            total = total + at_atoms @ atom_pairing_torques(
                pairing_ns, self.nat, delta_ns.real.dtype)
        return np.asarray(total)


def turned_start(calculation, result, omegas, atoms=None, width: float = DEFAULT_WIDTH):
    """A result's density, ``becsum`` and ``ns`` turned atom by atom.

    Returned as ``(starting_density, starting_becsum, starting_ns)`` for
    :func:`~defuqumat.scf.driver.run_scf`: the displaced starts of the tests and
    the measurement, and the seed for a chosen relative angle. ``atoms`` defaults
    to every atom with a nonzero starting moment; ``omegas`` is ``(N_t, 3)``.
    """
    system = calculation.system
    if atoms is None:
        moments = _starting_moments(system)
        atoms = [a for a in range(len(moments)) if np.linalg.norm(moments[a]) > 0.0]
    turn = SiteTurn(calculation, atoms, width)
    becsum = tuple(getattr(result, "becsum", ()) or ())
    ns = getattr(result, "ns", None)
    return turn.turn(result.density, becsum, ns, omegas)
