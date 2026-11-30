"""Fixing a tensor moment, and letting the SCF find the state that has it.

The decomposition of :mod:`defuqumat.hubbard.tensormoments` says what is in an
occupation matrix. This *chooses* what is in it: name one moment
``w^{kpr}_t``, give it a value, and the self-consistent field converges to a
state carrying it. That selects an orbital or multipolar ordering the SCF would
not find on its own -- there is usually more than one solution and the one a run
lands in is decided by where it starts -- and the energy against the
unconstrained state is what the constraint is for.

Elk's ``ftmtype``/``tm3fix`` (``vmatmtftm.f90``). ``pw.x`` has nothing of the
kind, and the *quantity* it constrains does not exist there either.

**The penalty is written down and the potential is ``jax.grad`` of it**, which
is P18's rule for the constrained moments and is the one deviation from Elk
here: ``vmatmtftm`` accumulates a potential by proportional feedback --
measure the moment, subtract the target, scale by ``tauftm``, add to a running
matrix -- which is the same scheme ``bfieldfsm.f90`` uses for a fixed spin
moment and is a controller rather than a functional. Written as

    E_ftm = (lambda / 2) sum_i ( w_i - w_i^target )^2

the potential is a derivative of something, the constraint has a stationary
point rather than a fixed point of an iteration, and the two are the same
answer wherever the controller converges.

**The penalty's energy is not part of the reported total**, and that is P18's
convention as well: a constrained run is a run of a different functional, and
adding the penalty to the total would make the two incomparable. Nothing
subtracts it by hand: there is one ``v_ns``, which carries the penalty's
potential, and ``deband`` removes ``sum(ns_out * v_ns)`` whole, so
``total_energy`` is ``E`` at the output state. The penalty is reported beside it,
``SCFResult.ns_penalty_energy``, and at convergence it is what says how hard the
constraint had to push -- a penalty energy near zero means the state was there
anyway.

**A collinear run holds an orbital order the same way** (Stage 2 of
``plans/spin-orbital-model.md``, ``notes/spin-orbital/stage2/DESIGN.md``). A
collinear ``ns`` is real and symmetric, so a constraint there is a penalty on
``w = sum_s Tr(Gamma_s n_s)`` with one real symmetric ``Gamma`` per spin channel
(:class:`CollinearConstraint`). The pseudospin of a doublet ``(a, b)`` of
:class:`~defuqumat.hubbard.orbitals.OrbitalBasis` is two such forms,
``Gamma_z = a a^T - b b^T`` and ``Gamma_x = a b^T + b a^T``; the direction of
``tau`` is held by one row ``Gamma_perp`` with target 0, and ``|tau|`` is free.
``Gamma_x`` is written out symmetric, never as ``2 N_01``: on a symmetric ``ns``
the two give one number, but the gradient of ``2 N_01`` is ``2 a b^T``, which is
not symmetric and is not a Hermitian operator. The card's ``p = 0`` moments of
even ``k`` and ``(0, 1, 1)_0`` are rows too; the other labels are refused by
name (:func:`build_constraints`).
"""

from __future__ import annotations

from dataclasses import dataclass

import equinox as eqx
import numpy as np

__all__ = [
    "CollinearConstraint",
    "OrbitalConstraintRecord",
    "TensorMomentConstraint",
    "build_constraints",
    "collinear_constraint_energy",
    "constraint_energy",
    "orbital_constraint_entries",
    "orbital_constraint_records",
    "require_kept_targets",
]

#: The asymmetry of a collinear row above which it is refused: a real ``v_ns``
#: is a Hermitian operator, and ``sum v Re n`` is ``Tr(V rho)``, only for a
#: symmetric ``Gamma`` (``notes/spin-orbital/stage2/DESIGN.md`` point 1).
SYMMETRIC_ROW = 1e-12

#: A card label whose real symmetric spin-diagonal blocks are both below this is
#: identically zero on a collinear ``ns``; one whose spin-flip blocks are above
#: it has a gradient a collinear Hamiltonian cannot hold.
VANISHING_ROW = 1e-12

#: How far an operation may move the target arrays of a collinear constraint and
#: still be counted as keeping them (``require_kept_targets``).
KEPT_TARGET = 1e-8

#: The largest angle between ``tau`` and its target, in radians, at which a
#: doublet is still ``'held'`` (:func:`orbital_constraint_records`); beyond it
#: the verdict is ``'off target'``. A penalty does not reach its target, and on
#: FeO the largest miss measured was 2.1 degrees (lambda = 0.25 Ry at 40
#: degrees, 2x2x2), and 0.13 at 1 Ry on 4x4x4. 5 degrees is 2.4 times the first;
#: a run beyond it wants a larger ``lambda``.
HELD_ANGLE = 5.0 * 3.141592653589793 / 180.0

#: The polarization of the doublet, ``|tau| / Tr N`` with ``N`` its 2 x 2 block,
#: below which a doublet is ``'collapsed'``. ``|tau| <= Tr N`` for a positive
#: block, so this is the fraction of the doublet's electrons that the order
#: carries, a floor tied to the doublet and not to ``THETA_THRESHOLD`` (which
#: decides only when an angle is printed). The held FeO states carry 0.77 to
#: 0.83; the a1g state of the Stage 1.0 record, which holds nothing, 1e-6.
COLLAPSED_POLARIZATION = 0.05


class TensorMomentConstraint:
    """The constraints of a run, resolved onto slots and moment matrices.

    ``gamma`` is ``(nfix, 4, ldmx, ldmx)`` complex -- the moment matrix of each
    constrained moment, padded to the largest manifold -- ``slot`` says which
    correlated atom each belongs to, and ``target`` what it is fixed at.
    """

    __slots__ = ("gamma", "slot", "target", "penalty", "labels", "scale")

    def __init__(self, gamma, slot, target, penalty, labels, scale):
        self.gamma = gamma
        self.slot = slot
        self.target = target
        self.penalty = penalty
        self.labels = labels
        #: ``sqrt(2(2l+1))`` per entry: ``vmatmtftm``'s "conventional
        #: normalisation", which is what makes a full shell's ``w^{000}_0`` the
        #: number of electrons rather than that over ``sqrt(2(2l+1))``. The
        #: targets are stored *divided* by it and reported multiplied, so the
        #: input and the output speak the same units and only this module sees
        #: the basis's own.
        self.scale = scale

    def __len__(self) -> int:
        return len(self.target)




class CollinearConstraint(eqx.Module):
    """The constraints of a collinear run, as rows ``w_c = sum Gamma_c . ns``.

    ``gamma`` is ``(nfix, 2, ldmx, ldmx)`` real: one real symmetric matrix per
    spin channel of each row, padded with zeros to the largest manifold.
    ``slot`` says which correlated atom each row belongs to, ``target`` and
    ``penalty`` (Ry) its ``t_c`` and ``lambda_c``. The energy is
    :func:`collinear_constraint_energy`.

    ``scale`` is the card's ``sqrt(2(2l+1))`` for a ``TENSOR_MOMENTS`` row and 1
    for an orbital row. ``orbital`` is the ``HubbardInput.orbital_constraints``
    entries the rows were built from, which is what the read-out
    (:func:`orbital_constraint_records`) measures against. ``direction`` is the
    ``ns``-shaped sum of ``Gamma_parallel`` over the direction rows, the array
    whose invariance says that the group keeps the target directions
    (:func:`require_kept_targets`).
    """

    gamma: np.ndarray
    target: np.ndarray
    penalty: np.ndarray
    scale: np.ndarray
    direction: np.ndarray
    slot: tuple = eqx.field(static=True)
    labels: tuple = eqx.field(static=True)
    orbital: tuple = eqx.field(static=True)

    def __len__(self) -> int:
        return len(self.slot)


def _doublet_gammas(a, b, theta):
    """``(Gamma_parallel, Gamma_perp)`` of the doublet ``(a, b)`` at the angle ``theta``.

    ``Gamma_z = a a^T - b b^T``, ``Gamma_x = a b^T + b a^T`` (symmetric, so its
    gradient is itself), and the pair turned by ``theta``:
    ``Tr(Gamma_par n) = |tau| cos(theta_n - theta)`` and
    ``Tr(Gamma_perp n) = |tau| sin(theta_n - theta)``.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    gz = np.outer(a, a) - np.outer(b, b)
    gx = np.outer(a, b) + np.outer(b, a)
    c, s = np.cos(theta), np.sin(theta)
    return c * gz + s * gx, -s * gz + c * gx


def _place(block, spin, ldmx):
    """``(2, ldmx, ldmx)``: ``block`` in channel ``spin`` (0, 1 or ``'sum'``), zeros elsewhere."""
    out = np.zeros((2, ldmx, ldmx))
    width = block.shape[0]
    channels = (0, 1) if spin == "sum" else (int(spin),)
    for s in channels:
        out[s, :width, :width] = block
    return out


def build_constraints(setup, entries, penalty: float, names, orbital=(),
                      nspin=None):
    """Resolve the constraints of a run against the setup.

    ``entries`` are the ``TENSOR_MOMENTS`` card's ``(species, n, l, k, p, r, t,
    value)``; ``names`` is the ``ATOMIC_SPECIES`` list, which is what the card's
    labels refer to -- the two magnetic sublattices of an antiferromagnet are
    different species precisely so that they can be constrained differently.
    ``orbital`` are ``HubbardInput.orbital_constraints`` entries ``(atom, spin,
    a, b, theta, penalty, length)``. ``None`` comes back when there is nothing
    to fix, which is what makes every call site's test a single ``is None``.

    A spinor run gets the :class:`TensorMomentConstraint` of the card, and
    refuses an orbital entry (it can arrive through ``with_spin(4)``). A
    collinear run gets a :class:`CollinearConstraint`. Refused there, by name:
    ``nspin = 1`` (how the halving of the per-channel energy treats a penalty is
    not measured), an odd-``k`` ``p = 0`` label (identically zero on a
    collinear ``ns``), a label with spin-flip blocks (its gradient is not a
    collinear potential, so the collinear state would not be stationary for the
    penalised functional), and two rows on one atom, channel and doublet.
    """
    if not entries and not orbital:
        return None
    if setup.noncolin:
        if orbital:
            raise NotImplementedError(
                "an orbital constraint (Calculator.with_orbital_constraint) is "
                "built for a collinear nspin = 2 run, and this run is a spinor: "
                "a spinor ns has no minority channel along a fixed axis, and the "
                "pseudospin penalty there is not measured. Drop it with "
                "without_orbital_constraints(), or use the TENSOR_MOMENTS card"
            )
        return _spinor_constraints(setup, entries, penalty, names)
    if nspin == 1:
        raise NotImplementedError(
            "a constraint on the occupation matrix (TENSOR_MOMENTS or an orbital "
            "constraint) is not implemented at nspin = 1: the Hubbard energy is "
            "then twice that of the one channel, and how a penalty enters that "
            "rule is not measured. Use nspin = 2"
        )
    return _collinear_constraints(setup, entries, penalty, names, orbital)


def _resolve_label(setup, names, species, n, l, k, p, r, t):
    """``(slots, label, matrices)`` of one card entry, refused where it names nothing."""
    from defuqumat.hubbard.manifold import manifold_label
    from defuqumat.hubbard.tensormoments import MomentLabel, moment_labels, moment_matrices

    if species not in names:
        raise ValueError(
            f"TENSOR_MOMENTS names {species!r}, which is not in ATOMIC_SPECIES"
        )
    kind = names.index(species)
    found = [slot for slot, other in enumerate(setup.types) if other == kind]
    item = setup.species[kind]
    if not found or item is None or (item.n, item.l) != (n, l):
        raise ValueError(
            f"{species} has no Hubbard {manifold_label(n, l)} manifold to fix "
            "a tensor moment of"
        )
    label = MomentLabel((k, p, r, t))
    catalogue = moment_labels(l)
    if label not in catalogue:
        raise ValueError(
            f"{label} is not a moment of an l = {l} shell: k runs 0..{2 * l}, "
            "p is 0 or 1, r runs |k-p|..k+p and t runs -r..r"
        )
    return found, label, moment_matrices(l)[catalogue.index(label)]   # (2, 2, ldim, ldim)


def _spinor_constraints(setup, entries, penalty, names):
    gammas, slots, targets, labels, scales = [], [], [], [], []
    for species, n, l, k, p, r, t, value in entries:
        found, label, basis = _resolve_label(setup, names, species, n, l, k, p, r, t)
        width = basis.shape[-1]
        padded = np.zeros((4, setup.ldmx, setup.ldmx), dtype=complex)
        padded[:, :width, :width] = basis.reshape(4, width, width)
        scale = np.sqrt(2.0 * (2 * l + 1))
        for slot in found:
            gammas.append(padded)
            slots.append(slot)
            targets.append(value / scale)
            scales.append(scale)
            labels.append((setup.atoms[slot], label))

    return TensorMomentConstraint(
        gamma=np.stack(gammas),
        slot=np.asarray(slots, dtype=int),
        target=np.asarray(targets, dtype=float),
        penalty=float(penalty),
        labels=tuple(labels),
        scale=np.asarray(scales, dtype=float),
    )


def _plain(entry):
    """An orbital entry in plain Python values, so that no array sits in a static field."""
    atom, spin, a, b, theta, lam, length = entry[:7]
    role = entry[7] if len(entry) > 7 else None
    return (int(atom), spin if spin == "sum" else int(spin),
            tuple(float(x) for x in a), tuple(float(x) for x in b), float(theta),
            float(lam), None if length is None else float(length), role)


def _collinear_constraints(setup, entries, penalty, names, orbital):
    ldmx, nslot = setup.ldmx, len(setup.atoms)
    gammas, slots, targets, penalties, scales, labels = [], [], [], [], [], []
    direction = np.zeros((2, nslot, ldmx, ldmx))

    for species, n, l, k, p, r, t, value in entries:
        found, label, basis = _resolve_label(setup, names, species, n, l, k, p, r, t)
        flip = max(np.abs(basis[0, 1]).max(), np.abs(basis[1, 0]).max())
        if flip > VANISHING_ROW:
            raise NotImplementedError(
                f"TENSOR_MOMENTS {label} has spin-flip blocks, and a collinear run "
                "cannot hold it: the gradient of its penalty has spin-flip blocks, "
                "which a collinear Hamiltonian has no place for, so the collinear "
                "state would not be stationary for the penalised functional. A "
                "collinear run holds the p = 0 moments of even k and (0, 1, 1)_0; "
                "this one needs noncolin = .true."
            )
        width = basis.shape[-1]
        blocks = np.zeros((2, ldmx, ldmx))
        for s in (0, 1):
            real = np.real(basis[s, s])
            blocks[s, :width, :width] = 0.5 * (real + real.T)
        if np.abs(blocks).max() < VANISHING_ROW:
            raise ValueError(
                f"TENSOR_MOMENTS {label} is identically zero on a collinear "
                "occupation matrix (a real symmetric ns has no odd-k p = 0 "
                "moment), so there is nothing to fix"
            )
        scale = np.sqrt(2.0 * (2 * l + 1))
        for slot in found:
            gammas.append(blocks)
            slots.append(slot)
            targets.append(value / scale)
            penalties.append(float(penalty))
            scales.append(scale)
            labels.append((setup.atoms[slot], label))

    held = []
    for entry in orbital:
        atom, spin, a, b, theta, lam, length = entry[:7]
        atom = int(atom)
        if atom not in setup.atoms:
            raise ValueError(
                f"an orbital constraint names atom {atom}, which has no Hubbard "
                f"manifold (the correlated atoms are {list(setup.atoms)})"
            )
        slot = list(setup.atoms).index(atom)
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        ldim = setup.ldims[slot]
        if a.shape != (ldim,) or b.shape != (ldim,):
            raise ValueError(
                f"an orbital constraint on atom {atom} has vectors of length "
                f"{a.shape[0]}, and its manifold has {ldim} orbitals"
            )
        projector = np.outer(a, a) + np.outer(b, b)
        for other_slot, other_spin, other_projector in held:
            same_channel = "sum" in (spin, other_spin) or spin == other_spin
            if (other_slot == slot and same_channel
                    and np.abs(projector - other_projector).max() < 1e-8):
                raise ValueError(
                    f"two orbital constraints on atom {atom}, channel {spin}, hold "
                    "the same doublet: the second would fight the first. Give one "
                    "target per doublet"
                )
        held.append((slot, spin, projector))
        parallel, perpendicular = _doublet_gammas(a, b, float(theta))
        gammas.append(_place(perpendicular, spin, ldmx))
        slots.append(slot)
        targets.append(0.0)
        penalties.append(float(lam))
        scales.append(1.0)
        labels.append((atom, "direction", spin))
        direction[:, slot] += _place(parallel, spin, ldmx)
        if length is not None:
            gammas.append(_place(parallel, spin, ldmx))
            slots.append(slot)
            targets.append(float(length))
            penalties.append(float(lam))
            scales.append(1.0)
            labels.append((atom, "length", spin))

    gamma = np.stack(gammas)
    asymmetry = np.abs(gamma - np.swapaxes(gamma, -1, -2)).max()
    if asymmetry > SYMMETRIC_ROW:
        raise ValueError(
            f"a collinear constraint row is not symmetric ({asymmetry:.1e}): a real "
            "v_ns is a Hermitian operator only when it is symmetric"
        )
    return CollinearConstraint(
        gamma=gamma,
        target=np.asarray(targets, dtype=float),
        penalty=np.asarray(penalties, dtype=float),
        scale=np.asarray(scales, dtype=float),
        direction=direction,
        slot=tuple(int(x) for x in slots),
        labels=tuple(labels),
        orbital=tuple(_plain(entry) for entry in orbital),
    )


def collinear_constraint_energy(ns, constraint):
    """``sum_c (lambda_c / 2) (w_c - t_c)^2`` in Ry, differentiable in a collinear ``ns``.

    No norm, no ``abs`` and no ``atan2``: ``w`` is linear in ``ns``, so the
    forced zero of a symmetric state is a regular point. Its gradient is
    ``lambda_c (w_c - t_c) Gamma_c``, real and symmetric, with no factor of 2.
    """
    import jax.numpy as jnp

    gamma = jnp.asarray(constraint.gamma, dtype=ns.dtype)      # (nfix, 2, ldmx, ldmx)
    blocks = ns[:, np.asarray(constraint.slot, dtype=int)]     # (2, nfix, ldmx, ldmx)
    w = jnp.einsum("isab,siab->i", gamma, blocks)
    lam = jnp.asarray(constraint.penalty, dtype=ns.dtype)
    target = jnp.asarray(constraint.target, dtype=ns.dtype)
    return 0.5 * jnp.sum(lam * (w - target) ** 2)


def constraint_energy(ns, constraint):
    """``(lambda/2) sum (w - w_target)^2`` in Ry, differentiable in ``ns``.

    Dispatches on the constraint: a :class:`CollinearConstraint` on a two-channel
    ``ns``, the card's :class:`TensorMomentConstraint` on a spinor one.
    """
    import jax.numpy as jnp

    if constraint is None:
        return jnp.asarray(0.0)
    if isinstance(constraint, CollinearConstraint):
        return collinear_constraint_energy(ns, constraint)
    blocks = ns[:, constraint.slot]                    # (4, nfix, ldmx, ldmx)
    measured = jnp.real(
        jnp.einsum("isab,siab->i", jnp.conj(constraint.gamma), blocks)
    )
    return 0.5 * constraint.penalty * jnp.sum(
        (measured - constraint.target) ** 2
    )


def measured_moments(ns, constraint) -> np.ndarray:
    """The constrained rows of an occupation matrix, the card's in Elk's normalisation.

    For a collinear constraint one value per row: a card row times its
    ``scale``, an orbital row as it is (``tau_perp`` of a direction row,
    ``tau_parallel`` of a length row).
    """
    if constraint is None:
        return np.zeros(0)
    if isinstance(constraint, CollinearConstraint):
        blocks = np.asarray(ns)[:, np.asarray(constraint.slot, dtype=int)]
        measured = np.einsum("isab,siab->i", np.asarray(constraint.gamma), blocks)
        return measured * np.asarray(constraint.scale)
    blocks = np.asarray(ns)[:, constraint.slot]
    measured = np.real(
        np.einsum("isab,siab->i", np.conj(constraint.gamma), blocks)
    )
    return measured * constraint.scale


# ----------------------------------------------------------------------------
# the read-out of a held doublet


@dataclass(frozen=True)
class OrbitalConstraintRecord:
    """What one held doublet ended at (``DESIGN.md`` point 2).

    The angles are in radians, the energies and the gradient in Ry.
    ``gradient`` is ``(dE/dtau^z, dE/dtau^x)`` of the energy minimised over
    everything but this ``tau``, ``-lambda tau_perp e_perp`` (plus
    ``-lambda (tau_par - tau_0) e_par`` with a length row), which is the slope of
    the reported energy at the **measured** ``tau``, not at the target.
    ``verdict``, tested in this order:

    * ``'collapsed'``: the polarization of the doublet ``|tau| / Tr N`` is below
      :data:`COLLAPSED_POLARIZATION`, a state that pays no penalty for any target
      and holds nothing (``tau_perp = 0`` has this solution beside the target);
    * ``'channel flipped'``: the entry asked for the minority (or majority)
      channel, and the held channel is no longer it, so the row holds the other
      kind of electron;
    * ``'opposite ray'``: ``tau_par < 0``, the other solution of ``tau_perp = 0``;
    * ``'off target'``: ``|theta - theta_target|`` above :data:`HELD_ANGLE` (or
      the ``held_angle`` given), a penalty too weak for the slope;
    * ``'held'`` otherwise.

    ``miss`` is ``theta - theta_target`` folded into ``(-pi, pi]``, ``None`` with
    no angle; ``polarization`` is ``|tau| / Tr N``; ``role`` is the channel the
    entry asked for (``'minority'``, ``'majority'`` or ``None`` for a named one).
    """

    atom: int
    spin: object
    is_minority: bool | None
    theta_target: float
    penalty: float
    length_target: float | None
    tau: tuple
    length: float
    theta: float | None
    tau_par: float
    tau_perp: float
    gradient: tuple
    slope_theta: float | None
    slope_length: float | None
    potential: float
    penalty_energy: float
    verdict: str
    miss: float | None = None
    polarization: float = 0.0
    role: str | None = None


def orbital_constraint_records(ns, constraint, held_angle: float = HELD_ANGLE) -> tuple:
    """One :class:`OrbitalConstraintRecord` per orbital entry of a collinear constraint.

    Host arithmetic on the final ``ns``; ``()`` for no constraint or one with no
    orbital entry. ``held_angle`` (radians) is the largest miss of a ``'held'``
    doublet.
    """
    from defuqumat.hubbard.orbitals import THETA_THRESHOLD

    if not isinstance(constraint, CollinearConstraint):
        return ()
    values = np.real(np.asarray(ns))
    records = []
    slot_of = {int(label[0]): slot
               for slot, label in zip(constraint.slot, constraint.labels)}
    for entry in constraint.orbital:
        atom, spin, a, b, theta0, lam, length = entry[:7]
        role = entry[7] if len(entry) > 7 else None
        atom = int(atom)
        slot = slot_of[atom]
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        width = a.shape[0]
        block = (values[0, slot] + values[1, slot] if spin == "sum"
                 else values[int(spin), slot])[:width, :width]
        gz = np.outer(a, a) - np.outer(b, b)
        gx = np.outer(a, b) + np.outer(b, a)
        tz, tx = float(np.sum(gz * block)), float(np.sum(gx * block))
        theta0, lam = float(theta0), float(lam)
        e_par = np.array([np.cos(theta0), np.sin(theta0)])
        e_perp = np.array([-np.sin(theta0), np.cos(theta0)])
        tau = np.array([tz, tx])
        tau_par, tau_perp = float(tau @ e_par), float(tau @ e_perp)
        gradient = -lam * tau_perp * e_perp
        energy = 0.5 * lam * tau_perp ** 2
        if length is not None:
            gradient = gradient - lam * (tau_par - float(length)) * e_par
            energy += 0.5 * lam * (tau_par - float(length)) ** 2
        size = float(np.hypot(tz, tx))
        if size > THETA_THRESHOLD:
            angle = float(np.arctan2(tx, tz))
            e_r = np.array([np.cos(angle), np.sin(angle)])
            e_theta = np.array([-np.sin(angle), np.cos(angle)])
            slope_theta = float(gradient @ e_theta) * size
            slope_length = float(gradient @ e_r)
        else:
            angle = slope_theta = slope_length = None
        if spin == "sum":
            minority = None
        else:
            own = float(np.trace(values[int(spin), slot]))
            other = float(np.trace(values[1 - int(spin), slot]))
            minority = own < other
        filling = float(np.trace(np.outer(a, a) @ block + np.outer(b, b) @ block))
        polarization = size / filling if filling > 1e-12 else 0.0
        miss = (None if angle is None
                else float((angle - theta0 + np.pi) % (2.0 * np.pi) - np.pi))
        flipped = ((role == "minority" and minority is False)
                   or (role == "majority" and minority is True))
        if polarization < COLLAPSED_POLARIZATION or angle is None:
            verdict = "collapsed"
        elif flipped:
            verdict = "channel flipped"
        elif tau_par < 0.0:
            verdict = "opposite ray"
        elif abs(miss) > held_angle:
            verdict = "off target"
        else:
            verdict = "held"
        records.append(OrbitalConstraintRecord(
            atom=atom, spin=spin, is_minority=minority, theta_target=theta0,
            penalty=lam, length_target=None if length is None else float(length),
            tau=(tz, tx), length=size, theta=angle, tau_par=tau_par,
            tau_perp=tau_perp, gradient=(float(gradient[0]), float(gradient[1])),
            slope_theta=slope_theta, slope_length=slope_length,
            potential=lam * abs(tau_perp), penalty_energy=float(energy),
            verdict=verdict, miss=miss, polarization=float(polarization), role=role))
    return tuple(records)


# ----------------------------------------------------------------------------
# the group in force against the targets


def require_kept_targets(constraint, symmetry) -> None:
    """Refuse a collinear constraint whose targets the group in force does not keep.

    The guard is on the **direction**, an angle modulo ``2 pi``, and not on the
    penalty alone, which depends on ``Gamma_perp`` only through
    ``Gamma_perp x Gamma_perp`` and so is kept modulo ``pi``: on FeO a group of
    four keeps the penalty of the target 30 degrees and reverses its direction,
    and averages a state at 30 degrees to ``tau = 0``, which pays no penalty and
    converges with nothing held (``DESIGN.md`` point 3). Three arrays must be
    invariant under every operation, to :data:`KEPT_TARGET`: the target
    directions ``D``, the linear part ``L = sum lambda t gamma`` and the
    quadratic part ``Q = sum lambda gamma gamma^T`` of the penalty.
    ``symmetry`` is the run's :class:`~defuqumat.hubbard.occupations.NsSymmetry`;
    ``None`` (``nosym``, a trivial group) has nothing to test. A spinor
    constraint is not tested here.
    """
    if symmetry is None or not isinstance(constraint, CollinearConstraint):
        return
    nslot = constraint.direction.shape[1]
    ldmx = constraint.direction.shape[-1]
    rows = np.zeros((len(constraint.slot), 2, nslot, ldmx, ldmx))
    for c, slot in enumerate(constraint.slot):
        rows[c, :, slot] = constraint.gamma[c]
    lam = np.asarray(constraint.penalty)
    linear = np.einsum("c,c,c...->...", lam, np.asarray(constraint.target), rows)
    flat = rows.reshape(len(rows), -1)

    direction_images = np.asarray(symmetry.images(constraint.direction))
    linear_images = np.asarray(symmetry.images(linear))
    row_images = np.stack([np.asarray(symmetry.images(row)) for row in rows], axis=1)
    nsym = direction_images.shape[0]
    broken, worst = 0, 0.0
    for s in range(nsym):
        moved = row_images[s].reshape(len(rows), -1)
        # ``Q' - Q = R'^T L R' - R^T L R`` lives in the span of the rows and of
        # their images, so it is compared there, on a basis of side at most
        # ``2 nfix``: never the dense ``Q`` of side ``2 nslot ldmx^2``, which is
        # 800 MB for 200 correlated d atoms, and no difference of squared norms,
        # which would cancel to sqrt(eps).
        basis, _ = np.linalg.qr(np.concatenate([flat, moved]).T)
        small, small_moved = flat @ basis, moved @ basis
        quadratic_residual = float(np.abs(
            np.einsum("c,ci,cj->ij", lam, small_moved, small_moved)
            - np.einsum("c,ci,cj->ij", lam, small, small)).max())
        residual = max(
            float(np.abs(direction_images[s] - constraint.direction).max()),
            float(np.abs(linear_images[s] - linear).max()),
            quadratic_residual,
        )
        worst = max(worst, residual)
        if residual > KEPT_TARGET:
            broken += 1
    card = [label for label in constraint.labels if not isinstance(label[1], str)]
    if broken and card:
        names = ", ".join(sorted({str(label[1]) for label in card}))
        raise ValueError(
            f"the group in force does not keep the TENSOR_MOMENTS moments {names} of "
            f"this collinear run: {broken} of its {nsym} operations change them "
            f"(largest residual {worst:.3e}), so the penalty is not invariant and the "
            "average over the group would fight it. A card line sets one target on "
            "every atom of its species, so the moment must be one the site group of "
            "each such atom keeps (the charge (0,0,0) and the spin moment (0,1,1)_0 "
            "always are; a quadrupole or hexadecapole component in general is not), "
            "and a spin flip that swaps two atoms of the species needs the same value "
            "on both. Run with nosym = .true., or give the atoms their own species"
        )
    if broken:
        raise ValueError(
            f"the group in force does not keep the targets of the orbital "
            f"constraint: {broken} of its {nsym} operations move them (largest "
            f"residual {worst:.3e}). An operation that turns a target direction "
            "would average the held state away, possibly to tau = 0, which pays "
            "no penalty. Build the constraint on a calculator whose group keeps "
            "the seed, Calculator.with_seed_group(starting_ns) before "
            "with_orbital_constraint, or run with nosym = .true."
        )


# ----------------------------------------------------------------------------
# the entries of a calculator


def orbital_constraint_entries(calculation, basis, targets, penalty=1.0,
                               channel="minority", length=None,
                               existing=()) -> tuple:
    """The ``HubbardInput.orbital_constraints`` entries of ``targets``, merged with ``existing``.

    ``targets`` maps an atom to ``(doublet, theta)``: the multiplet index of
    ``basis`` and the target angle in radians, the angle of
    :func:`~defuqumat.hubbard.orbitals.orbital_order` and of
    :func:`~defuqumat.hubbard.orbitals.doublet_seed`. ``penalty`` (Ry) and
    ``length`` (``None``, a number, or a map per atom) may be maps per atom.
    ``channel`` is ``'minority'``, ``'majority'``, ``'sum'`` (one ``Gamma`` in
    both channels) or a spin index 0 or 1.

    The channel is resolved **here, once**, from ``calculation.starting_ns()``
    with the rule of :func:`~defuqumat.hubbard.occupations.seed_occupations`
    (the larger trace is the majority), because a penalty that chose it from
    the measured ``ns`` would branch on a traced value; a tie is refused. The
    read-out says when the converged trace disagrees (``is_minority``). The
    entry stores the two vectors and not the basis, so the system stays a
    static pytree. A repeated atom, doublet and channel replaces its entry in
    ``existing`` (a ``'sum'`` entry overlaps both channels); the same doublet in
    the other channel is a second row. Each entry is ``(atom, spin, a, b, theta,
    penalty, length, role)``, ``role`` the channel asked for when it was
    ``'minority'`` or ``'majority'``, which the verdict checks at the end.
    """
    calculation = getattr(calculation, "calculation", calculation)
    setup = getattr(calculation, "hubbard", None)
    if setup is None:
        raise ValueError("an orbital constraint needs a run with a Hubbard U")
    if setup.noncolin or int(calculation.nspin) != 2:
        raise NotImplementedError(
            "an orbital constraint is built for a collinear nspin = 2 run, and "
            f"this one has nspin = {int(calculation.nspin)}: the pseudospin is "
            "read in one spin channel along the atom's own axis"
        )
    if isinstance(channel, (bool, np.bool_)) or channel not in ("minority", "majority", "sum", 0, 1):
        raise ValueError(
            f"channel = {channel!r}; expected 'minority', 'majority', 'sum', 0 or 1"
        )
    if not isinstance(channel, str):
        channel = int(channel)          # a numpy integer would be a static leaf

    def per_atom(value, atom, name):
        if isinstance(value, dict):
            if atom not in value:
                raise ValueError(f"{name} is a map with no entry for atom {atom}")
            return value[atom]
        return value

    start = np.real(np.asarray(calculation.starting_ns()))
    new = []
    for atom, (doublet, theta) in targets.items():
        atom = int(atom)
        if atom not in setup.atoms:
            raise ValueError(
                f"atom {atom} has no Hubbard manifold (the correlated atoms are "
                f"{list(setup.atoms)}), so it has no occupation matrix to hold"
            )
        vectors = basis.doublet_vectors(atom, doublet)       # refuses a non-doublet
        slot = list(setup.atoms).index(atom)
        if channel in ("minority", "majority"):
            up, down = (float(np.trace(start[s, slot])) for s in (0, 1))
            if abs(up - down) < 1e-12:
                raise ValueError(
                    f"atom {atom} starts with no moment (Tr ns_up = Tr ns_down = "
                    f"{up:.6f}), so it has no {channel} channel. Give it a starting "
                    "magnetization, or name the channel (0, 1 or 'sum')"
                )
            majority = 0 if up > down else 1
            spin = majority if channel == "majority" else 1 - majority
        else:
            spin = channel
        lam = float(per_atom(penalty, atom, "penalty"))
        if lam <= 0.0:
            raise ValueError(f"the penalty of atom {atom} is {lam}; it must be positive")
        size = per_atom(length, atom, "length")
        a, b = (tuple(float(x) for x in vectors[:, i]) for i in (0, 1))
        new.append((atom, spin, a, b, float(theta), lam,
                    None if size is None else float(size),
                    channel if channel in ("minority", "majority") else None))

    def same(one, other):
        """One atom, one doublet and one channel: the same row, which is replaced."""
        if int(one[0]) != int(other[0]):
            return False
        if not ("sum" in (one[1], other[1]) or one[1] == other[1]):
            return False
        pa = np.outer(one[2], one[2]) + np.outer(one[3], one[3])
        pb = np.outer(other[2], other[2]) + np.outer(other[3], other[3])
        return np.abs(pa - pb).max() < 1e-8

    kept = [entry for entry in existing if not any(same(entry, n) for n in new)]
    return tuple(kept) + tuple(new)
