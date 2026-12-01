"""Relaxing the angle between two magnetic sublattices with the constraining torque.

A free SCF turns the relative angle of two sublattices very slowly, because the
exchange torque between them is a soft mode the density mixing does not see
(a spiral project measured 59 degrees after 300 iterations, at 46 s
each). Here the angle is a coordinate instead. The directions are held by
``constrained_magnetization = 'atomic fsm direction'`` at each angle, and the
derivative of the energy with respect to the angle is read off the constraining
fields of the converged state,

    dE/dphi = sum_{i turned} n . (m_i x B_i),

with ``n`` the rotation axis, ``m_i`` the moment of atom ``i`` and ``B_i`` the
field that holds it (``SCFResult.magnetic_field.atomic``). This is the
Hellmann-Feynman theorem of constrained DFT: the reported energy leaves the
Zeeman term of the constraining field out, so its derivative along the
constrained family is the field's torque. Checked on the canted iron pair
(``fe2-canted-nosoc.in``, Elk's mixer): at 90 and 92 degrees the torque on the
turned atom is 0.06319 and 0.06237 Ry, and the finite difference of the two
energies is 0.06304 Ry per radian.

A secant search on that derivative then finds the angle where it is zero, each
step one constrained SCF started from the previous state. It is the analogue of
:func:`~defuqumat.workflows.spiral.relax_spiral_q` for the phase between two
sublattices, which ``q`` does not move. A zero ``STARTING_MOMENTS`` row leaves its
atom free (a ligand), and it stays zero under the rotation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["SublatticeRelaxation", "relax_sublattice_angle", "secant_angle_search"]


@dataclass(frozen=True)
class SublatticeRelaxation:
    """The outcome of :func:`relax_sublattice_angle`.

    ``angle`` is the relaxed turn of the chosen atoms, in radians, measured from
    their ``STARTING_MOMENTS`` rows about ``axis``; ``energy`` (Ry) and
    ``torque`` (``dE/dphi``, Ry per radian) are those of the last state, and
    ``history`` holds ``(angle, energy, torque)`` for every constrained SCF.
    ``result`` is the last constrained state.
    """

    angle: float
    energy: float
    torque: float
    converged: bool
    history: tuple
    result: object = None


def secant_angle_search(evaluate, angle=0.0, step=np.radians(10.0),
                        torque_tol=1.0e-4, max_steps=12):
    """Find a zero of ``dE/dphi`` by a secant with a downhill fallback.

    ``evaluate(phi)`` returns ``(energy, torque, payload)``. The first step goes
    ``step`` downhill; then the secant on the torque is taken where the measured
    curvature is positive, and limited to twice ``step``; where it is not, one
    more ``step`` downhill. Returns ``(angle, energy, torque, converged, history,
    payload)``.
    """
    history = []
    phi = float(angle)
    energy, torque, payload = evaluate(phi)
    history.append((phi, energy, torque))
    if abs(torque) < torque_tol:
        return phi, energy, torque, True, tuple(history), payload
    previous_phi, previous_torque = phi, torque
    phi = phi - np.sign(torque) * step
    for _ in range(max_steps - 1):
        energy, torque, payload = evaluate(phi)
        history.append((phi, energy, torque))
        if abs(torque) < torque_tol:
            return phi, energy, torque, True, tuple(history), payload
        curvature = (torque - previous_torque) / (phi - previous_phi)
        if curvature > 0.0:
            move = -torque / curvature
            move = float(np.clip(move, -2.0 * step, 2.0 * step))
        else:
            move = -np.sign(torque) * step
        previous_phi, previous_torque = phi, torque
        phi = phi + move
    return history[-1][0], energy, torque, False, tuple(history), payload


def _rotation(axis, angle):
    """The rotation by ``angle`` about the unit ``axis`` (Rodrigues)."""
    n = np.asarray(axis, dtype=float)
    n = n / np.linalg.norm(n)
    k = np.array([[0.0, -n[2], n[1]], [n[2], 0.0, -n[0]], [-n[1], n[0], 0.0]])
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * (k @ k)


def relax_sublattice_angle(system, pseudos, rotated, *, axis=(0.0, 0.0, 1.0),
                           angle=0.0, step=np.radians(10.0), torque_tol=1.0e-4,
                           max_steps=12, conv_thr=1.0e-9, mixing_mode="adaptive",
                           mixing_beta=0.05, max_iterations=200,
                           startingwfc="atomic+random",
                           **scf_options) -> SublatticeRelaxation:
    """Turn the atoms ``rotated`` about ``axis`` until the energy is stationary.

    ``system`` carries ``constrained_magnetization = 'atomic fsm direction'``
    and a ``STARTING_MOMENTS`` card; the rows of ``rotated`` (atom indices from
    0) are turned by ``angle`` about ``axis`` from where the card puts them,
    every other row stays, and a zero row stays a free atom. ``torque_tol`` is in
    Ry per radian. ``conv_thr``, the mixer, ``max_iterations`` and
    ``startingwfc`` go to every ``run_scf`` with the rest of ``scf_options``
    (``startingwfc`` is named so that a calculator's default reaches them, and
    acts on the first SCF only, the others starting from the previous state);
    the defaults are Elk's mixer,
    ``mixing_mode = 'adaptive'`` with ``mixing_beta = 0.05``, which the per-atom
    field needs (with Anderson it runs away, and ``run_scf`` warns).

    **The lengths are free**, as the scheme leaves them, so a path of warm
    starts can drift into another self-consistent solution: on the canted iron
    pair the search ends at -89.99 degrees, the ferromagnet, in six SCFs, but
    with moments of 2.58 and 1.34 mu_B and 7.5 mRy above the free ferromagnet
    (1.868 each). Read ``result.site_moments`` along with the angle. Each SCF starts from the previous state, and
    a step whose SCF does not converge stops the search, since its torque is
    not a derivative of anything.

    **With a Hubbard U the gain decides whether the held SCFs converge**
    (``OPEN.md`` Part XXXVIII item 1, measured at one wavevector). On the
    two-oxygen PAW chain with ``U O-2p 4.0`` at q = b3/4, Elk's mixer at 0.05:
    ``lambda = 0.02`` (the iron pair's value) and 0.005 do not converge, 0.08
    holds the angles to 0.005 degrees with ``dr2`` flat near 1e-6, and 0.2 holds
    them to 1e-4 degrees, five of six constrained SCFs converging in 468 to 1060
    iterations with the torque meeting the energy to 0.4 per cent. So with a U
    set ``lambda = 0.2`` in ``&system`` and ``max_iterations`` near 1200; the
    default 200 stops at the first angle. Not yet checked: the other two
    wavevectors of that record at 0.2, and that the iron pair keeps its 51 to
    128 iterations at 0.2.
    """
    from defuqumat.scf.driver import run_scf
    from defuqumat.system.symmetry import require_no_spin_flip

    require_no_spin_flip(system, "relax_sublattice_angle")
    if getattr(system, "constrained_magnetization", None) != "atomic fsm direction":
        raise ValueError(
            "relax_sublattice_angle holds the directions with "
            "constrained_magnetization = 'atomic fsm direction', whose fields give "
            "the torque; this system has "
            f"{getattr(system, 'constrained_magnetization', None)!r}")
    if not system.starting_moments:
        raise ValueError("relax_sublattice_angle needs a STARTING_MOMENTS card: its "
                         "rows are the directions the angle is measured from")
    rows = np.asarray(system.starting_moments, dtype=float)
    rotated = [int(i) for i in rotated]
    if not rotated or any(i < 0 or i >= len(rows) for i in rotated):
        raise ValueError(f"rotated must name atoms between 0 and {len(rows) - 1}")
    if any(np.linalg.norm(rows[i]) == 0.0 for i in rotated):
        raise ValueError("a turned atom has a zero STARTING_MOMENTS row, which "
                         "leaves it free: there is no field to read a torque from")
    n = np.asarray(axis, dtype=float)
    n = n / np.linalg.norm(n)
    state = {"previous": scf_options.pop("starting_from", None)}

    def evaluate(phi):
        turned = rows.copy()
        turned[rotated] = turned[rotated] @ _rotation(n, phi).T
        result = run_scf(system.with_moments(turned), pseudos,
                         starting_from=state["previous"], conv_thr=conv_thr,
                         mixing_mode=mixing_mode, mixing_beta=mixing_beta,
                         max_iterations=max_iterations,
                         **{"startingwfc": startingwfc, **scf_options,
                            # No automatic checkpoint folder inside one
                            # workflow call (memory plan, step 3b).
                            "auto_checkpoint": False})
        if not result.converged:
            advice = ("raise max_iterations, or use mixing_mode = 'adaptive' "
                      "with mixing_beta = 0.05")
            if system.hubbard is not None and system.constraint_lambda < 0.2:
                advice = (
                    f"with a Hubbard U the gain decides it: this run has lambda = "
                    f"{system.constraint_lambda:g}, and on a PAW chain with a U "
                    "lambda = 0.2 converged five of six held SCFs in 468 to 1060 "
                    "iterations where 0.02 converged none (OPEN.md Part XXXVIII "
                    "item 1, one wavevector). Set lambda = 0.2 in &system and "
                    "max_iterations near 1200, with mixing_mode = 'adaptive' and "
                    "mixing_beta = 0.05")
            raise RuntimeError(
                f"relax_sublattice_angle: the constrained SCF at phi = "
                f"{np.degrees(phi):.4f} degrees did not converge, so its torque is "
                f"not a derivative of the energy; {advice}")
        state["previous"] = result
        moments = np.asarray(result.site_moments, dtype=float)
        fields = np.asarray(result.magnetic_field.atomic, dtype=float)
        torque = float(sum(n @ np.cross(moments[i], fields[i]) for i in rotated))
        return float(result.total_energy), torque, result

    phi, energy, torque, converged, history, result = secant_angle_search(
        evaluate, angle, step, torque_tol, max_steps)
    return SublatticeRelaxation(angle=phi, energy=energy, torque=torque,
                                converged=converged, history=history, result=result)
