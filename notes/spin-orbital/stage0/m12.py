"""Measurements 1 and 2 from the free ordered spiral at q = b3/4.

    python3 m12.py free-row             # measurement 1
    python3 m12.py held <lambda> <beta> # one held run off the stationary angle

The start is the free spiral at q = b3/4 under Elk's mixer at 0.2 with no
constraint, from the Anderson state: at q = 1/2 that run converges onto the
ordered branch and relaxes the relative angle by itself (diag_q05_freeelk.log).
Its relative angle B - A is the stationary angle phi* of this q.

``free-row``: A held at its own angle plus 30 degrees, B with a zero row (free),
Elk's mixer at 0.05, up to 800 iterations. The check: B follows, so B - A ends
at phi*; the alternative reads B - A = phi* - 30 (B stays where it was).

``held``: A held at its angle, B held at phi* + 20 degrees, with the given
``lambda`` and Elk's mixer at ``beta``, up to 800 iterations. The question is
whether a held run off the stationary angle converges at all on this cell.
"""

import json
import sys
import warnings

import numpy as np

import chain
from defuqumat.scf import run_scf

warnings.simplefilter("ignore")
mode = sys.argv[1]


def history(result, every=25):
    for h in result.history[::every] + result.history[-1:]:
        sm = np.asarray(h["site_moments"], dtype=float)
        a = np.degrees(np.arctan2(sm[:, 1], sm[:, 0]))
        print(f"   it {h['iteration']:4d} dr2 {h['accuracy']:.2e} becsum {h.get('becsum_accuracy') or 0:.2e} "
              f"A {a[0]:9.4f} B-A {a[1] - a[0]:9.4f} |m| {np.round(np.linalg.norm(sm, axis=1), 5).tolist()}",
              flush=True)


system, pseudos = chain.spiral(0.25)
with chain.Clock() as c:
    anderson = run_scf(system, pseudos, conv_thr=1e-10, max_iterations=200)
chain.summary("free q=0.25 anderson", anderson, c.seconds, system)
with chain.Clock() as c:
    free = run_scf(system, pseudos, conv_thr=1e-10, max_iterations=800, mixing_mode="adaptive",
                   mixing_beta=0.2, starting_from=anderson)
chain.summary("free q=0.25 elk 0.2", free, c.seconds, system)
del anderson
ang, length, _ = chain.angles(free)
star = float(ang[1] - ang[0])
m0 = float(np.mean(length))
print(f"stationary angle phi* = {star:.4f} deg (free, converged={free.converged})", flush=True)
out = dict(mode=mode, free_energy=float(free.total_energy), free_converged=bool(free.converged),
           free_iterations=int(free.iterations), star=star, free_angles=ang.tolist(),
           free_occupations=chain.occupations(free))
if not free.converged:
    print("the free start did not converge; stopping", flush=True)
else:
    if mode == "free-row":
        rows = [chain.in_plane(m0, ang[0] + 30.0), np.zeros(3)]
        system, pseudos = chain.spiral(0.25, rows=rows)
        options = dict(chain.HELD)
    else:
        penalty, beta = float(sys.argv[2]), float(sys.argv[3])
        rows = [chain.in_plane(m0, ang[0]), chain.in_plane(m0, ang[0] + star + 20.0)]
        system, pseudos = chain.spiral(0.25, rows=rows, penalty=penalty)
        options = dict(chain.HELD, mixing_beta=beta)
        out.update(penalty=penalty, beta=beta)
    with chain.Clock() as c:
        result = run_scf(system, pseudos, starting_from=free, **options)
    chain.summary(f"{mode} {sys.argv[2:]}", result, c.seconds, system)
    history(result)
    a, lengths, m = chain.angles(result)
    fields = np.asarray(result.magnetic_field.atomic, dtype=float)
    out.update(converged=bool(result.converged), iterations=int(result.iterations),
               energy=float(result.total_energy), angles=a.tolist(), relative=float(a[1] - a[0]),
               lengths=lengths.tolist(), fields=fields.tolist(),
               torque_A=float(np.cross(m[0], fields[0])[2]), torque_B=float(np.cross(m[1], fields[1])[2]),
               occupations=chain.occupations(result), charge=chain.charge(result, system),
               seconds=c.seconds)
    print(f"result: {json.dumps({k: out[k] for k in ('converged', 'iterations', 'relative', 'torque_A', 'torque_B')})}",
          flush=True)
with open(chain.HERE / "m12.jsonl", "a") as f:
    f.write(json.dumps(out) + "\n")
