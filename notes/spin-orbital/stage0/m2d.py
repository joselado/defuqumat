"""Measurement 2 with the stiffer feedback gain: one held angle per process.

    python3 m2d.py <phi_deg>

At q = b3/4, from the converged free Anderson spiral, the workflow itself
(``relax_sublattice_angle``, ``max_steps = 1``) holds A along x and B at ``phi``
with ``lambda = 0.2`` (P187's 0.02 does not converge on this cell, 0.2 does:
m2c_gain02.log), Elk's mixer at 0.05, ``conv_thr = 1e-10``, up to 1500
iterations. Three processes at 88, 90 and 92 degrees give the torque at 90 and
its centred finite difference over +-2 degrees. One JSON line to ``m2d.jsonl``.
"""

import json
import sys
import warnings

import numpy as np

import chain
from defuqumat.scf import run_scf
from defuqumat.workflows.sublattice import relax_sublattice_angle

warnings.simplefilter("ignore")
phi = float(sys.argv[1])

system, pseudos = chain.spiral(0.25)
with chain.Clock() as c:
    free = run_scf(system, pseudos, conv_thr=1e-10, max_iterations=200)
chain.summary("free q=0.25 anderson", free, c.seconds, system)
m0 = float(np.mean(chain.angles(free)[1]))
held, pseudos = chain.spiral(0.25, rows=[chain.in_plane(m0, 0.0), chain.in_plane(m0, 0.0)], penalty=0.2)
with chain.Clock() as c:
    try:
        r = relax_sublattice_angle(held, pseudos, [1], axis=(0, 0, 1), angle=np.radians(phi),
                                   max_steps=1, torque_tol=0.0, starting_from=free,
                                   conv_thr=1e-10, max_iterations=1500)
    except RuntimeError as error:
        print("raised:", error, flush=True)
        raise SystemExit(1)
res = r.result
chain.summary(f"held phi={phi} lambda=0.2", res, c.seconds, held)
ang, lengths, _ = chain.angles(res)
row = dict(phi=phi, energy=r.energy, torque=r.torque, measured=float(ang[1] - ang[0]),
           angles=ang.tolist(), lengths=lengths.tolist(), iterations=int(res.iterations),
           converged=bool(res.converged), dr2=res.history[-1]["accuracy"],
           occupations=chain.occupations(res), charge=chain.charge(res, held), seconds=c.seconds)
print("result", json.dumps(row), flush=True)
with open(chain.HERE / "m2d.jsonl", "a") as f:
    f.write(json.dumps(row) + "\n")
