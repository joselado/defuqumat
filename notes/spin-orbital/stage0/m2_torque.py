"""Measurement 2: relax_sublattice_angle on the PAW + U spiral, its torque against
a centred finite difference of the energy.

The spiral is at q = b3/4. Atom A (index 0) is held along x of the turning frame,
atom B (index 1) is turned about z by phi from x. The lower DFT+U branch is
reached first (``chain.lower_branch`` at phi = 90). Then:

1. the workflow at its own defaults (conv_thr 1e-9, 200 iterations, Elk's mixer
   at 0.05, step 10 degrees), three steps from that state: do its SCFs converge;
2. the torque at 90 and 0 degrees, each one constrained SCF through
   ``relax_sublattice_angle(max_steps = 1)`` under ``chain.HELD``, and the
   centred finite difference at phi0 +- 2 and +- 4 degrees around the larger;
3. the full relaxation from phi0 under ``chain.HELD``.
"""

import json
import warnings

import numpy as np

import chain
from defuqumat.scf import run_scf
from defuqumat.workflows.sublattice import relax_sublattice_angle

warnings.simplefilter("ignore")
out = {}

branch, m0, _, pseudos = chain.lower_branch(0.25, 90.0, run_scf)
held, pseudos = chain.spiral(0.25, rows=[chain.in_plane(m0, 0.0), chain.in_plane(m0, 0.0)])
out["branch"] = dict(converged=bool(branch.converged), iterations=int(branch.iterations),
                     energy=float(branch.total_energy), occupations=chain.occupations(branch))
if not branch.converged:
    raise SystemExit("the branch run did not converge; nothing below is a state")

# 1. the defaults
with chain.Clock() as c:
    try:
        r = relax_sublattice_angle(held, pseudos, [1], axis=(0, 0, 1), angle=np.radians(90.0),
                                   max_steps=3, starting_from=branch)
        out["defaults"] = dict(raised=None, history=[(float(np.degrees(p)), E, g) for p, E, g in r.history],
                               iterations=int(r.result.iterations))
    except RuntimeError as error:
        out["defaults"] = dict(raised=str(error))
print(f"defaults: {out['defaults']} {c.seconds:.0f}s", flush=True)
json.dump(out, open(chain.HERE / "m2_torque.json", "w"), indent=1, default=str)


def one(phi_deg, previous):
    with chain.Clock() as c:
        r = relax_sublattice_angle(held, pseudos, [1], axis=(0, 0, 1),
                                   angle=np.radians(phi_deg), max_steps=1, torque_tol=0.0,
                                   starting_from=previous, **chain.HELD)
    res = r.result
    ang, lengths, _ = chain.angles(res)
    line = chain.summary(f"held phi={phi_deg}", res, c.seconds, held)
    rec = dict(target=phi_deg, energy=r.energy, torque=r.torque,
               measured=float(ang[1] - ang[0]), angles=ang.tolist(),
               lengths=lengths.tolist(), iterations=res.iterations,
               converged=bool(res.converged), seconds=c.seconds,
               occupations=chain.occupations(res), line=line)
    print(f"   torque {r.torque:+.8e} Ry/rad, measured B-A {rec['measured']:.6f} deg", flush=True)
    return rec, res


# 2. torque against the finite difference
rec90, res90 = one(90.0, branch)
rec0, res0 = one(0.0, res90)
out["phi90"], out["phi0"] = rec90, rec0
star = np.degrees(np.arctan2(-rec0["torque"], rec90["torque"]))
print(f"cosine estimate of the stationary angle: {star:.3f} deg", flush=True)
out["star_estimate"] = float(star)
centre, centre_res = (rec90, res90) if abs(rec90["torque"]) >= abs(rec0["torque"]) else (rec0, res0)
phi0 = centre["target"]
del res0
fd = []
for delta in (2.0, 4.0):
    plus, _ = one(phi0 + delta, centre_res)
    minus, _ = one(phi0 - delta, centre_res)
    target = (plus["energy"] - minus["energy"]) / np.radians(2 * delta)
    measured = (plus["energy"] - minus["energy"]) / np.radians(plus["measured"] - minus["measured"])
    row = dict(delta=delta, plus=plus, minus=minus, fd_target=target, fd_measured=measured,
               torque=centre["torque"], ratio=centre["torque"] / measured)
    print(f"delta {delta}: FD (targets) {target:+.8e}, FD (measured angles) {measured:+.8e}, "
          f"torque {centre['torque']:+.8e}, torque/FD {row['ratio']:.6f}", flush=True)
    fd.append(row)
out["centre"], out["fd"] = centre, fd
json.dump(out, open(chain.HERE / "m2_torque.json", "w"), indent=1, default=str)

# 3. the full relaxation
with chain.Clock() as c:
    r = relax_sublattice_angle(held, pseudos, [1], axis=(0, 0, 1), angle=np.radians(phi0),
                               step=np.radians(20.0), torque_tol=1e-4, max_steps=10,
                               starting_from=centre_res, **chain.HELD)
print(f"relaxation: converged={r.converged} angle={np.degrees(r.angle):.4f} deg "
      f"torque={r.torque:.2e} E={r.energy:.10f} SCFs={len(r.history)} {c.seconds:.0f}s", flush=True)
for phi, E, g in r.history:
    print(f"  phi={np.degrees(phi):9.4f}  E={E:.10f}  dE/dphi={g:+.8f}", flush=True)
chain.summary("relaxed", r.result, c.seconds, held)
out["relaxation"] = dict(converged=r.converged, angle=float(np.degrees(r.angle)), torque=r.torque,
                         energy=r.energy, history=[(float(np.degrees(p)), E, g) for p, E, g in r.history],
                         occupations=chain.occupations(r.result), seconds=c.seconds)
json.dump(out, open(chain.HERE / "m2_torque.json", "w"), indent=1, default=str)
