"""Measurement 3, the fit: sublattice_exchange on the held spirals, against the
collinear cells at the commensurate points.

    python3 m3_fit.py

Reads ``m3_points.jsonl`` (held spirals) and ``m3_collinear_lower.jsonl``. The fit
takes q = 0 and q = 1/2 at the phases that are not collinear (the q = 1/4 points
sit on another k-set, 6 mRy away for one state, so they stay out). The collinear
phases are held out: q = 0 at 0 and 180, q = 1/2 at 76.1538 and 256.1538 in the
turning frame (per-cell 0 and 180). For each held-out point three numbers: the
fit's prediction, the held spiral there, and the collinear cell.

Shells, one representative bond (i, j, R) each, frame 'turning':
  s1 (0, 1, (0, 0, 0))   A-B in one cell, 3.85 bohr
  s2 (0, 1, (0, 0, -1))  A-B across a cell boundary, 4.36 bohr
  s3 (0, 0, (0, 0, 1))   A-A (and B-B by inversion) along the chain, 5.2 bohr
With q along the chain only, every A-B bond with the same R_z gives the same
column, so each J is the sum over the transverse images of its R_z.
"""

import json

import numpy as np

import chain
from defuqumat.workflows.spiral import sublattice_exchange

RY_MEV = 13605.693
points = [json.loads(line) for line in open(chain.HERE / "m3_points.jsonl")]
collinear = {}
try:
    for line in open(chain.HERE / "m3_collinear_lower.jsonl"):
        row = json.loads(line)
        collinear[row["tag"]] = row
except FileNotFoundError:
    pass

system, _ = chain.spiral(0.0)
cell, structure = system.cell, system.structure
SHELLS = [(0, 1, (0, 0, 0)), (0, 1, (0, 0, -1)), (0, 0, (0, 0, 1))]
HELD_OUT = {(0.0, 0.0), (0.0, 180.0), (0.5, 76.1538), (0.5, 256.1538)}

print("points (q, target phi, measured B-A, E, converged, it, lengths, 3rd spinor eigenvalue A/B, charge):")
for p in points:
    occ = p.get("occupations") or {}
    third = [sorted(v)[2] for v in occ.values()] if isinstance(occ, dict) else occ
    print(f"  q={p['q3']:<5} phi={p['phi']:9.4f} meas={p['measured']:9.4f} E={p['energy']:.10f} "
          f"conv={p['converged']} it={p['iterations']} |m|={np.round(p['lengths'], 4).tolist()} "
          f"occ3={np.round(third, 3).tolist()} charge={p.get('charge')}")

good = [p for p in points if p["converged"] and p["q3"] in (0.0, 0.5)]
fit = [p for p in good if (p["q3"], round(p["phi"], 4)) not in HELD_OUT]
held = [p for p in good if (p["q3"], round(p["phi"], 4)) in HELD_OUT]
q = np.array([[0.0, 0.0, p["q3"]] for p in fit])
phi = np.radians([p["measured"] for p in fit])
energy = np.array([p["energy"] for p in fit])
result = sublattice_exchange(q, phi, energy, cell, structure, SHELLS, [0, 1], frame="turning")

positions = np.asarray(structure.positions_crystal(cell), dtype=float)
labels = np.array([0, 1])


def design(qz, angle):
    columns = [np.ones(len(qz))]
    for star in result.bonds:
        column = np.zeros(len(qz))
        for a, b, lattice in star:
            separation = np.asarray(lattice, dtype=float) + positions[b] - positions[a]
            column -= np.cos(angle * (labels[b] - labels[a]) - 2 * np.pi * qz * separation[2])
        columns.append(column)
    return np.column_stack(columns)


matrix = design(q[:, 2], phi)
singular = np.linalg.svd(matrix, compute_uv=False)
print(f"\nfit on {len(fit)} points; singular values of the design {np.round(singular, 5).tolist()}")
print(f"bonds per shell {[len(s) for s in result.bonds]}: {result.bonds}")
print(f"E0 = {result.offset:.10f} Ry, J = {np.round(result.couplings * RY_MEV, 4).tolist()} meV, "
      f"residual {result.residual * RY_MEV:.4f} meV")
print("identifiable sums: J1+J2 (q = 0) = %.4f meV, J1-J2 (q = 1/2) = %.4f meV" % (
    (result.couplings[0] + result.couplings[1]) * RY_MEV,
    (result.couplings[0] - result.couplings[1]) * RY_MEV))

reference = {(0.0, 0.0): "prim ++", (0.0, 180.0): "prim +-",
             (0.5, 76.1538): "double ++--", (0.5, 256.1538): "double +--+"}
print("\nheld-out points: prediction, held spiral, collinear cell (Ry per primitive cell), differences in meV")
for key, tag in reference.items():
    spiral = next((p for p in held if (p["q3"], round(p["phi"], 4)) == key), None)
    angle = np.radians(spiral["measured"] if spiral else key[1])
    predicted = float(design(np.array([key[0]]), np.array([angle])) @ np.r_[result.offset, result.couplings])
    cell_row = collinear.get(tag)
    line = f"  q={key[0]} phi={key[1]:9.4f} predicted {predicted:.8f}"
    if spiral:
        line += f" | spiral {spiral['energy']:.8f} (pred-spiral {(predicted - spiral['energy']) * RY_MEV:+.4f} meV)"
    if cell_row:
        line += (f" | {tag} {cell_row['energy']:.8f} conv={cell_row['converged']} "
                 f"(pred-cell {(predicted - cell_row['energy']) * RY_MEV:+.4f} meV")
        if spiral:
            line += f", spiral-cell {(spiral['energy'] - cell_row['energy']) * RY_MEV:+.6f} meV"
        line += ")"
    print(line)
