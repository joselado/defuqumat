"""Measurement 3 with what converged: sublattice_exchange on the four collinear
cells of the ordered branch, and the free q = 1/2 spiral as the one point outside.

    python3 m3_fit_collinear.py

The held spirals at phases that are not collinear did not converge (RECORD.md), so
the fit cannot be trained on them. The four collinear cells give four energies for
four unknowns (E0, J1, J2, J3), so the solve is exact and its residual says
nothing; it gives the couplings of the four-state mapping, passed through the
workflow in the turning frame (phi_turning = phi_cell + 2 pi q (tau_B - tau_A)).
The free q = 1/2 spiral (diag_q05_freeelk.log, B - A = 75.875 degrees in the
turning frame) is then predicted; it sits 0.28 degrees from a fit point, so this
is a check of the frame and the sense of the angle at q = 1/2 more than of the
model: with the wrong sense the turning angle maps to 152 degrees per cell.
"""

import json

import numpy as np

import chain
from defuqumat.workflows.spiral import sublattice_exchange

RY_MEV = 13605.693
rows = {json.loads(line)["tag"]: json.loads(line) for line in open(chain.HERE / "m3_collinear_lower.jsonl")}
shift = 360.0 * 0.5 * chain.DTAU            # 2 pi q (tau_B - tau_A) at q = 1/2, in degrees
points = [("prim ++", 0.0, 0.0), ("prim +-", 0.0, 180.0),
          ("double ++--", 0.5, 0.0 + shift), ("double +--+", 0.5, 180.0 + shift)]
q = np.array([[0.0, 0.0, qz] for _, qz, _ in points])
phi = np.radians([p for _, _, p in points])
energy = np.array([rows[t]["energy"] for t, _, _ in points])
for t, qz, p in points:
    print(f"  {t:12s} q={qz} phi_turning={p:9.4f} E/cell={rows[t]['energy']:.10f} "
          f"conv={rows[t]['converged']} it={rows[t]['iterations']} moments={np.round(rows[t]['moments'], 4).tolist()}")

system, _ = chain.spiral(0.0)
SHELLS = [(0, 1, (0, 0, 0)), (0, 1, (0, 0, -1)), (0, 0, (0, 0, 1))]
fit = sublattice_exchange(q, phi, energy, system.cell, system.structure, SHELLS, [0, 1], frame="turning")
print(f"bonds per shell {[len(s) for s in fit.bonds]}")
print(f"E0 = {fit.offset:.10f} Ry; J1 (A-B, 3.85 bohr) = {fit.couplings[0] * RY_MEV:.4f} meV, "
      f"J2 (A-B, 4.36 bohr) = {fit.couplings[1] * RY_MEV:.4f} meV, "
      f"J3 (A-A and B-B, 5.2 bohr) = {fit.couplings[2] * RY_MEV:.4f} meV; residual {fit.residual:.2e} Ry")

positions = np.asarray(system.structure.positions_crystal(system.cell), dtype=float)


def predict(qz, angle_deg, sense=1.0):
    total = fit.offset
    for J, star in zip(fit.couplings, fit.bonds):
        for a, b, lattice in star:
            sep = np.asarray(lattice, float) + positions[b] - positions[a]
            total -= J * np.cos(np.radians(angle_deg) * (b - a) - sense * 2 * np.pi * qz * sep[2])
    return total


free = -82.4497535494      # diag_q05_freeelk.log, converged to dr2 3.7e-12
angle = 75.875             # its B - A in the turning frame (49.6669 - (-26.2082))
for sense in (1.0, -1.0):
    p = predict(0.5, angle, sense)
    print(f"free q=1/2 spiral at {angle} deg, sense {sense:+.0f}: predicted {p:.10f}, "
          f"computed {free:.10f}, difference {(p - free) * RY_MEV:+.4f} meV")
