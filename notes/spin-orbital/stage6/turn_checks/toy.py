"""A mean-field Hubbard chain as a stand-in SCF map for the per-atom turn (Stage 6d).

The map has the structure the design argues about: a local field parallel to the
local magnetization (as LSDA), stiff onsite directions, and soft relative angles
held by a small exchange between magnetic sites. It is used with the code's own
mixer classes (``defuqumat.scf.mixing``), on the flat fit.

State ``x`` is ``(4, nsite)``: charge and three magnetization components per site.
Mean-field Hamiltonian: ``eps_i + U_i n_i / 2 - U_i m_i . sigma / 2`` on site ``i``
and hoppings ``t`` along a chain with ``nsite`` sites per cell. So the potential is
``v_i = U_i n_i / 2`` and the field is ``B_i = -U_i m_i / 2``, and the double
counting is ``sum_i U_i (n_i^2 - |m_i|^2) / 4``.
"""
from __future__ import annotations

import numpy as np

SIGMA = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=complex)


def rotation(omega):
    """``exp([w]x)`` for a batch of rotation vectors ``(..., 3)``, as ``(..., 3, 3)``."""
    omega = np.asarray(omega, dtype=float)
    angle = np.linalg.norm(omega, axis=-1)
    safe = np.where(angle > 1e-14, angle, 1.0)
    axis = omega / safe[..., None]
    k = np.zeros(omega.shape[:-1] + (3, 3))
    k[..., 0, 1], k[..., 0, 2] = -axis[..., 2], axis[..., 1]
    k[..., 1, 0], k[..., 1, 2] = axis[..., 2], -axis[..., 0]
    k[..., 2, 0], k[..., 2, 1] = -axis[..., 1], axis[..., 0]
    s, c = np.sin(angle)[..., None, None], np.cos(angle)[..., None, None]
    out = np.eye(3) + s * k + (1 - c) * (k @ k)
    out[angle <= 1e-14] = np.eye(3)
    return out


class Chain:
    def __init__(self, eps, u, hops, nelec, nk=48, temperature=0.02):
        self.eps = np.asarray(eps, float)
        self.u = np.asarray(u, float)
        self.ns = len(self.eps)
        self.nelec = float(nelec)
        self.kT = float(temperature)
        ks = (np.arange(nk) + 0.5) / nk * 2 * np.pi
        self.h0 = np.zeros((nk, 2 * self.ns, 2 * self.ns), complex)
        for i, j, t, shift in hops:
            phase = np.exp(1j * ks * shift)
            for s in range(2):
                self.h0[:, 2 * i + s, 2 * j + s] += t * phase
                self.h0[:, 2 * j + s, 2 * i + s] += t * np.conj(phase)
        self.nk = nk

    def hamiltonian(self, x):
        h = self.h0.copy()
        for i in range(self.ns):
            block = (self.eps[i] + 0.5 * self.u[i] * x[0, i]) * np.eye(2) \
                - 0.5 * self.u[i] * np.einsum("a,ast->st", x[1:4, i], SIGMA)
            h[:, 2 * i:2 * i + 2, 2 * i:2 * i + 2] += block
        return h

    def solve(self, x):
        """``(x_out, free energy of the Harris-Foulkes functional at x)``."""
        e, v = np.linalg.eigh(self.hamiltonian(x))
        lo, hi = e.min() - 1.0, e.max() + 1.0
        for _ in range(200):
            mu = 0.5 * (lo + hi)
            f = 1.0 / (1.0 + np.exp(np.clip((e - mu) / self.kT, -60, 60)))
            if f.sum() / self.nk > self.nelec:
                hi = mu
            else:
                lo = mu
        psi = v.reshape(self.nk, self.ns, 2, -1)
        out = np.empty((4, self.ns))
        out[0] = np.einsum("kisn,kn,kisn->i", psi.conj(), f, psi).real / self.nk
        out[1:4] = np.einsum("kisn,kn,ast,kitn->ai", psi.conj(), f, SIGMA, psi).real / self.nk
        g = np.clip(f, 1e-300, 1.0)
        h = np.clip(1.0 - f, 1e-300, 1.0)
        entropy = -np.sum(g * np.log(g) + h * np.log(h)) / self.nk
        band = np.sum(f * e) / self.nk
        double = np.sum(self.u * (x[0] ** 2 - np.sum(x[1:4] ** 2, axis=0))) / 4.0
        return out, band - self.kT * entropy - double

    def field(self, x):
        """``B_i = -U_i m_i / 2``, ``(3, nsite)``: the field the input makes."""
        return -0.5 * self.u * x[1:4]


def turn(x, weights, omegas):
    """The per-atom turn: site ``i`` is rotated by ``sum_a w_a(i) omega_a``."""
    field = np.einsum("ai,ac->ic", weights, omegas)
    r = rotation(field)
    out = np.array(x, copy=True)
    out[1:4] = np.einsum("icd,di->ci", r, x[1:4])
    return out


def torque(model, weights, x_in, x_out, residual_form=True):
    """``T_a = sum_i w_a(i) (m_out - m_in)_i x B_in,i``, ``(nat, 3)``; ``dE/dw_a = -T_a``."""
    b = model.field(x_in)
    m = x_out[1:4] - x_in[1:4] if residual_form else x_out[1:4]
    cross = np.cross(m.T, b.T)                      # (nsite, 3)
    return weights @ cross


def site_moments(weights, x):
    return weights @ x[1:4].T


class SiteStepper:
    """The joint quasi-Newton step over every unmasked atom's rotation vector."""

    def __init__(self, nat, trust=0.3, first_step=0.05, start=1e-5, steady=0.1,
                 start_rule="steady", halve_on="overshoot", grow=False):
        self.grow = grow
        self.n = 3 * nat
        self.trust, self.first_step, self.start = trust, first_step, start
        self.steady, self.start_rule, self.halve_on = steady, start_rule, halve_on
        self.inverse_hessian = None
        self.previous_gradient = None
        self.previous_step = None
        self.last_seen = None
        self.since = 10 ** 6
        self.radius = trust
        self.steps = 0

    def ready(self, gradient, accuracy, floor):
        seen, self.last_seen = self.last_seen, gradient.copy()
        self.since += 1
        if accuracy <= self.start:
            return True
        if self.start_rule != "steady" or seen is None or self.since < 2:
            return False
        return np.linalg.norm(gradient - seen) <= self.steady * max(
            np.linalg.norm(gradient), floor)

    def propose(self, gradient, accuracy, frozen, floor=0.0):
        """``gradient`` is ``dE/dw`` ``(nat, 3)``; ``frozen`` orthonormal rows ``(k, 3 nat)``."""
        g = np.asarray(gradient, float).ravel()
        frozen = np.asarray(frozen, float).reshape(-1, self.n)
        project = np.eye(self.n) - frozen.T @ frozen
        g = project @ g
        if not self.ready(g, accuracy, floor):
            return None
        if self.previous_step is not None:
            s, y = self.previous_step, g - self.previous_gradient
            if self.halve_on == "overshoot":
                overshoot = float(g @ s) > 0.0
            else:
                overshoot = np.linalg.norm(g) >= np.linalg.norm(self.previous_gradient)
            if overshoot:
                self.radius = max(0.5 * min(self.radius, np.abs(s.reshape(-1, 3)).max()
                                            if self.halve_on == "overshoot" else self.radius),
                                  self.trust / 64.0)
            else:
                self.radius = min(1.5 * self.radius, self.trust)
            sy = float(s @ y)
            if (np.linalg.norm(s) > 1e-8 and sy > 0
                    and sy > 1e-12 * np.linalg.norm(s) * np.linalg.norm(y)):
                if self.inverse_hessian is None:
                    self.inverse_hessian = (sy / float(y @ y)) * np.eye(self.n)
                rho = 1.0 / sy
                left = np.eye(self.n) - rho * np.outer(s, y)
                self.inverse_hessian = left @ self.inverse_hessian @ left.T + rho * np.outer(s, s)
        norm = np.linalg.norm(g)
        if norm == 0.0:
            return None
        if self.inverse_hessian is not None:
            step = -project @ (self.inverse_hessian @ g)
        if self.inverse_hessian is None or float(step @ g) >= 0.0:
            # No curvature yet, or not a descent direction: along -g, with the
            # largest per-atom turn first_step, grown by 1.5 at each step that
            # did not overshoot (``grow``) so that a concave stretch, where no
            # secant is accepted, is crossed at the trust radius.
            if self.grow:
                length = self.first_step
                if self.previous_step is not None:
                    last = np.linalg.norm(self.previous_step.reshape(-1, 3), axis=1).max()
                    length = max(self.first_step, 1.5 * last)
                step = -g * (length / np.linalg.norm(g.reshape(-1, 3), axis=1).max())
            else:
                # the rule of OrientationStepper, which the table of
                # check_history.log was made with
                step = -self.first_step * g / norm
        largest = np.linalg.norm(step.reshape(-1, 3), axis=1).max()
        if largest > self.radius:
            step *= self.radius / largest
        self.previous_gradient, self.previous_step = g, step
        self.since = 0
        self.last_seen = None
        self.steps += 1
        return step.reshape(-1, 3)


def frozen_rows(moments, mask, global_modes=True):
    """Own-axis turns of each atom, masked atoms, and the three common rotations."""
    nat = len(moments)
    rows = []
    for a in range(nat):
        if not mask[a]:
            for c in range(3):
                row = np.zeros((nat, 3)); row[a, c] = 1.0; rows.append(row.ravel())
        else:
            row = np.zeros((nat, 3)); row[a] = moments[a] / np.linalg.norm(moments[a])
            rows.append(row.ravel())
    if global_modes:
        for c in range(3):
            row = np.zeros((nat, 3)); row[mask, c] = 1.0; rows.append(row.ravel())
    rows = np.array(rows)
    # orthonormalise
    q, r = np.linalg.qr(rows.T)
    keep = np.abs(np.diag(r)) > 1e-10
    return q[:, keep].T


def run(model, x0, mixer, weights=None, history="rotate", conv_thr=1e-14,
        torque_thr=1e-9, maxiter=4000, mask_below=0.1, stepper_kw=None,
        residual_form=True, sign=+1.0, global_modes=True, log=None, use_mask=True,
        noise=0.0, seed=0):
    """One SCF. ``weights is None`` is the plain run. Returns a dict."""
    x = np.array(x0, float)
    stepper = None
    nat = 0 if weights is None else len(weights)
    if weights is not None:
        stepper = SiteStepper(nat, **(stepper_kw or {}))
    trace = []
    rng = np.random.default_rng(seed)
    for iteration in range(1, maxiter + 1):
        x_out, energy = model.solve(x)
        if noise:
            # a stand-in for the eigensolver's noise in the output density
            x_out = x_out + noise * rng.normal(size=x_out.shape)
        accuracy = float(np.sum((x_out - x) ** 2))
        t = None
        gnorm = np.nan
        if weights is not None:
            t = torque(model, weights, x, x_out, residual_form)
            moments = site_moments(weights, x)
            mask = np.linalg.norm(moments, axis=1) > mask_below if use_mask else np.ones(nat, bool)
            frozen = frozen_rows(moments, mask, global_modes) if mask.any() else np.eye(3 * nat)
            acting = (np.eye(3 * nat) - frozen.T @ frozen) @ (-t).ravel()
            gnorm = float(np.linalg.norm(acting))
        trace.append((iteration, accuracy, energy, gnorm))
        if log is not None:
            log(iteration, accuracy, energy, gnorm, x)
        if accuracy < conv_thr and (stepper is None or gnorm < torque_thr):
            return dict(converged=True, iterations=iteration, x=x_out, energy=energy,
                        trace=trace, steps=0 if stepper is None else stepper.steps)
        if history == "joint":
            # The angles are part of the mixed vector: each stored input keeps its
            # rotation vector relative to the current frame, in units of the
            # density change a turn makes (|M_a| per radian), and its "output" is
            # the stepper's proposal. The fit then sees the angular error, not
            # the angular residual.
            scale = np.repeat(np.maximum(np.linalg.norm(moments, axis=1), mask_below), 3)
            proposal = np.zeros(3 * nat)
            if gnorm > torque_thr:
                p = stepper.propose(-sign * t, accuracy, frozen, floor=torque_thr)
                if p is not None:
                    proposal = p.ravel()
            v_in = np.concatenate([x.ravel(), np.zeros(3 * nat)])
            v_out = np.concatenate([x_out.ravel(), scale * proposal / mixer.beta])
            v = mixer.mix(v_in, v_out)
            theta = (np.eye(3 * nat) - frozen.T @ frozen) @ (v[x.size:] / scale)
            largest = np.linalg.norm(theta.reshape(-1, 3), axis=1).max()
            if largest > stepper.trust:
                theta *= stepper.trust / largest
            step = theta.reshape(-1, 3)
            x = turn(v[:x.size].reshape(x.shape), weights, step)
            if stepper.previous_step is not None and stepper.since == 0:
                stepper.previous_step = theta.copy()
            for stored in mixer._densities:
                stored[:x.size] = turn(stored[:x.size].reshape(x.shape), weights, step).ravel()
                stored[x.size:] -= scale * theta
            for stored in mixer._residuals:
                stored[:x.size] = turn(stored[:x.size].reshape(x.shape), weights, step).ravel()
            mixer._drop_gram()
            continue
        x_next = mixer.mix(x.ravel(), x_out.ravel()).reshape(x.shape)
        if stepper is not None and gnorm > torque_thr:
            step = stepper.propose(-sign * t, accuracy, frozen, floor=torque_thr)
            if step is not None:
                x_next = turn(x_next, weights, step)
                if history == "drop":
                    mixer.reset()
                elif history == "rotate":
                    def tr(v, step=step):
                        return turn(np.asarray(v).reshape(x.shape), weights, step).ravel()
                    mixer.rotate_history(tr, tr)
                    if hasattr(mixer, "_drop_gram"):
                        mixer._drop_gram()
                elif history == "rotate-adaptive":
                    if getattr(mixer, "_previous", None) is not None:
                        mixer._previous = turn(mixer._previous.reshape(x.shape), weights, step).ravel()
                elif history != "keep":
                    raise ValueError(history)
        x = x_next
    return dict(converged=False, iterations=maxiter, x=x_out, energy=energy, trace=trace,
                steps=0 if stepper is None else stepper.steps)


def angles(x, sites):
    m = x[1:4, sites].T
    m = m / np.linalg.norm(m, axis=1)[:, None]
    return np.degrees(np.arccos(np.clip(m @ m.T, -1, 1)))


def pair_model(u_ligand=0.5, **kw):
    """A - L - B - L': two magnetic sites and two ligands with a small U."""
    hops = [(0, 1, -1.0, 0), (1, 2, -1.0, 0), (2, 3, -1.0, 0), (3, 0, -1.0, 1)]
    return Chain(eps=[0.0, -3.0, 0.0, -3.0], u=[6.0, u_ligand, 6.0, u_ligand],
                 hops=hops, nelec=6.0, **kw)


def triangle_model(**kw):
    """Three unequal magnetic sites in a ring along the chain: a frustrated cell."""
    hops = [(0, 1, -1.0, 0), (1, 2, -0.8, 0), (2, 0, -0.6, 1)]
    return Chain(eps=[0.0, 0.1, -0.1], u=[6.0, 6.5, 5.5], hops=hops, nelec=3.0, **kw)


def canted_start(model, directions, moment=0.8, charge=None):
    x = np.zeros((4, model.ns))
    x[0] = model.nelec / model.ns if charge is None else charge
    for site, d in directions.items():
        d = np.asarray(d, float)
        x[1:4, site] = moment * d / np.linalg.norm(d)
    return x
