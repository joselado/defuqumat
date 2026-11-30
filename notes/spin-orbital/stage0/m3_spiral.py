"""Measurement 3, the spiral side: E(q, phi) of the PAW + U chain, both atoms held.

    python3 m3_spiral.py <q3> <phi_turning_deg> [<phi> ...]

The first phase changes branch (``chain.lower_branch``: the free spiral, then B
held at that phase for up to 800 iterations); every later phase starts from the
one before, under ``chain.HELD``. A chain stops at its first unconverged point,
since a continuation from one is not a state of anything. The reported energy
leaves the constraining field's Zeeman term out. One JSON line per point is
appended to ``m3_points.jsonl``, with the occupation eigenvalues that label the
DFT+U solution.
"""

import json
import sys
import warnings

import numpy as np

import chain
from defuqumat.scf import run_scf

warnings.simplefilter("ignore")
q3 = float(sys.argv[1])
phases = [float(x) for x in sys.argv[2:]]


def record(phi, result, seconds, system):
    ang, lengths, _ = chain.angles(result)
    terms = result.energy_terms or {}
    m = np.asarray(result.site_moments)
    B = np.asarray(result.magnetic_field.atomic)
    last = result.history[-1]
    row = dict(q3=q3, phi=phi, measured=float(ang[1] - ang[0]),
               energy=float(result.total_energy), ewald=float(terms.get("ewald", np.nan)),
               lengths=lengths.tolist(), converged=bool(result.converged),
               iterations=int(result.iterations), seconds=seconds,
               dr2=last.get("accuracy"), becsum=last.get("becsum_accuracy"),
               charge=chain.charge(result, system),
               occupations=chain.occupations(result),
               torque_B=float(np.cross(m[1], B[1])[2]),
               torque_A=float(np.cross(m[0], B[0])[2]))
    with open(chain.HERE / "m3_points.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


previous, m0, system, _ = chain.lower_branch(q3, phases[0], run_scf)
record(phases[0], previous, float("nan"), system)
for phi in phases[1:]:
    if not previous.converged:
        print(f"chain stopped: the point before {phi} did not converge", flush=True)
        break
    system, pseudos = chain.spiral(q3, rows=[chain.in_plane(m0, 0.0), chain.in_plane(m0, phi)])
    with chain.Clock() as c:
        result = run_scf(system, pseudos, starting_from=previous, **chain.HELD)
    chain.summary(f"q={q3} phi={phi}", result, c.seconds, system)
    record(phi, result, c.seconds, system)
    previous = result
