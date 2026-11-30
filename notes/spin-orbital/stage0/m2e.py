"""Measurement 2, the warm chain at lambda = 0.2: 90, then 88 and 92 from the 90 state.

    python3 m2e.py

The cold runs of m2d.py each started on the symmetric state and changed branch
inside the held SCF. Here one process holds 90 degrees first (from the free
Anderson spiral, as in m2d), then 88 and 92 degrees each start from the converged
90 state, which is what the workflow does between angles. Every run is a plain
``run_scf`` with the torque read by the workflow's formula, (m_B x B_B)_z, so a
failure still prints its history. The check: the warm 88 must reproduce the cold
88 (-82.4525737835 Ry, -0.0058296 Ry/rad); if it does not, the cold points are two
solutions. One JSON line per angle to ``m2e.jsonl``.
"""

import json
import warnings

import numpy as np

import chain
from defuqumat.scf import run_scf

warnings.simplefilter("ignore")
OPTIONS = dict(chain.HELD, max_iterations=1500)


def held(phi, start, m0):
    system, pseudos = chain.spiral(0.25, rows=[chain.in_plane(m0, 0.0), chain.in_plane(m0, phi)],
                                   penalty=0.2)
    with chain.Clock() as c:
        result = run_scf(system, pseudos, starting_from=start, **OPTIONS)
    chain.summary(f"held phi={phi} lambda=0.2 warm", result, c.seconds, system)
    for h in result.history[::50] + result.history[-1:]:
        sm = np.asarray(h["site_moments"], dtype=float)
        a = np.degrees(np.arctan2(sm[:, 1], sm[:, 0]))
        print(f"   it {h['iteration']:4d} dr2 {h['accuracy']:.2e} E {h['total_energy']:.10f} "
              f"B-A {a[1] - a[0]:9.4f} |m| {np.round(np.linalg.norm(sm, axis=1), 5).tolist()}", flush=True)
    ang, lengths, m = chain.angles(result)
    fields = np.asarray(result.magnetic_field.atomic, dtype=float)
    row = dict(phi=phi, energy=float(result.total_energy), torque=float(np.cross(m[1], fields[1])[2]),
               measured=float(ang[1] - ang[0]), lengths=lengths.tolist(), converged=bool(result.converged),
               iterations=int(result.iterations), dr2=result.history[-1]["accuracy"],
               occupations=chain.occupations(result), seconds=c.seconds)
    print("result", json.dumps(row), flush=True)
    with open(chain.HERE / "m2e.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    return result, row


system, pseudos = chain.spiral(0.25)
free = run_scf(system, pseudos, conv_thr=1e-10, max_iterations=200)
m0 = float(np.mean(chain.angles(free)[1]))
centre, row90 = held(90.0, free, m0)
del free
if row90["converged"]:
    plus = held(92.0, centre, m0)[1]
    minus = held(88.0, centre, m0)[1]
    if plus["converged"] and minus["converged"]:
        fd = (plus["energy"] - minus["energy"]) / np.radians(plus["measured"] - minus["measured"])
        print(f"centred FD at 90 over +-2: {fd:+.8e} Ry/rad, torque at 90 {row90['torque']:+.8e}, "
              f"torque/FD {row90['torque'] / fd:.6f}", flush=True)
