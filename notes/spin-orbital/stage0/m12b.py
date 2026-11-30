"""Measurements 1 and 2 at q = b3/4, from the converged free Anderson spiral.

    python3 m12b.py free-row
    python3 m12b.py defaults
    python3 m12b.py gain <lambda>

The free spiral under Elk's mixer does not converge in 800 iterations at q = b3/4
(its relative angle was still moving, m1_freerow.log), so the start here is the
free Anderson state, converged at 1e-10 on the symmetric branch (B - A = 3.76
degrees).

``free-row``: A held at its own angle plus 30 degrees, B with a zero row (free),
Elk's mixer at 0.05, up to 800 iterations. Does it stop, in how many iterations,
and where does B end. If B follows, B - A ends near 3.76 - 30 + 30 = 3.76 (or at
whatever the branch it falls into prefers); if B stays, near -26.

``defaults``: ``relax_sublattice_angle`` exactly at its defaults (conv_thr 1e-9,
200 iterations, Elk's mixer at 0.05, lambda 0.02), one step at phi = 90; then one
held run at phi = 90 with lambda = 0.005 and 800 iterations, the gain arm.

``gain <lambda>``: the held run at phi = 90 alone, with that lambda.
"""

import json
import sys
import warnings

import numpy as np

import chain
from defuqumat.scf import run_scf
from defuqumat.workflows.sublattice import relax_sublattice_angle

warnings.simplefilter("ignore")
mode = sys.argv[1]


def history(result, every=25):
    for h in result.history[::every] + result.history[-1:]:
        sm = np.asarray(h["site_moments"], dtype=float)
        a = np.degrees(np.arctan2(sm[:, 1], sm[:, 0]))
        print(f"   it {h['iteration']:4d} dr2 {h['accuracy']:.2e} E {h['total_energy']:.8f} "
              f"A {a[0]:9.4f} B-A {a[1] - a[0]:9.4f} |m| {np.round(np.linalg.norm(sm, axis=1), 5).tolist()}",
              flush=True)


def report(tag, result, seconds, system, out):
    chain.summary(tag, result, seconds, system)
    history(result)
    a, lengths, m = chain.angles(result)
    fields = np.asarray(result.magnetic_field.atomic, dtype=float)
    row = dict(tag=tag, converged=bool(result.converged), iterations=int(result.iterations),
               energy=float(result.total_energy), angles=a.tolist(), relative=float(a[1] - a[0]),
               lengths=lengths.tolist(), fields=fields.tolist(),
               torque_A=float(np.cross(m[0], fields[0])[2]), torque_B=float(np.cross(m[1], fields[1])[2]),
               occupations=chain.occupations(result), seconds=seconds)
    print("result", json.dumps({k: row[k] for k in ("tag", "converged", "iterations", "relative",
                                                     "torque_A", "torque_B")}), flush=True)
    out.append(row)


system, pseudos = chain.spiral(0.25)
with chain.Clock() as c:
    free = run_scf(system, pseudos, conv_thr=1e-10, max_iterations=200)
chain.summary("free q=0.25 anderson", free, c.seconds, system)
ang, length, _ = chain.angles(free)
m0 = float(np.mean(length))
out = []
if mode == "free-row":
    system, pseudos = chain.spiral(0.25, rows=[chain.in_plane(m0, ang[0] + 30.0), np.zeros(3)])
    with chain.Clock() as c:
        result = run_scf(system, pseudos, starting_from=free, **chain.HELD)
    report("free row, A turned 30", result, c.seconds, system, out)
elif mode == "gain":
    penalty = float(sys.argv[2])
    system, pseudos = chain.spiral(0.25, rows=[chain.in_plane(m0, 0.0), chain.in_plane(m0, 90.0)],
                                   penalty=penalty)
    with chain.Clock() as c:
        result = run_scf(system, pseudos, starting_from=free, **chain.HELD)
    report(f"held phi=90 lambda={penalty}", result, c.seconds, system, out)
else:
    held, pseudos = chain.spiral(0.25, rows=[chain.in_plane(m0, 0.0), chain.in_plane(m0, 0.0)])
    with chain.Clock() as c:
        try:
            r = relax_sublattice_angle(held, pseudos, [1], axis=(0, 0, 1), angle=np.radians(90.0),
                                       max_steps=1, starting_from=free)
            out.append(dict(tag="defaults", raised=None, history=[(float(np.degrees(p)), E, g)
                                                                  for p, E, g in r.history]))
        except RuntimeError as error:
            out.append(dict(tag="defaults", raised=str(error)))
    print(f"defaults ({c.seconds:.0f}s): {out[-1]}", flush=True)
    system, pseudos = chain.spiral(0.25, rows=[chain.in_plane(m0, 0.0), chain.in_plane(m0, 90.0)],
                                   penalty=0.005)
    with chain.Clock() as c:
        result = run_scf(system, pseudos, starting_from=free, **chain.HELD)
    report("held phi=90 lambda=0.005", result, c.seconds, system, out)
with open(chain.HERE / "m12b.jsonl", "a") as f:
    for row in out:
        f.write(json.dumps(dict(row, mode=mode)) + "\n")
