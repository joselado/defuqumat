"""The reference timing of the finite route: pw.x on the twelve displaced silicon cells.

The guide's silicon (10.20 bohr, 18 Ry, 4x4x4, nosym, noinv, conv_thr 1e-12),
each atom moved by +-0.02 bohr along x, y, z, one serial pw.x 7.5 per input
with forces, as QE's ``fd.x`` would hand them over (each from scratch). pw.x
prints the forces after ``sumfor`` only, so its matrix obeys the sum rule over
the force index and only its optical mode is compared.
Usage: pwx_timing.py <pw.x> <pseudo_dir> <workdir>
"""
import os
import re
import subprocess
import sys
import time

import numpy as np

PWX, PSEUDO, WORK = sys.argv[1:4]
H = 0.02
ALAT = 10.20
TEMPLATE = """&control
  calculation = 'scf', tprnfor = .true., pseudo_dir = '{pseudo}', outdir = '{out}'
/
&system
  ibrav = 2, celldm(1) = {alat}, nat = 2, ntyp = 1, ecutwfc = 18.0,
  nosym = .true., noinv = .true.
/
&electrons
  conv_thr = 1.0d-12, mixing_beta = 0.7
/
ATOMIC_SPECIES
 Si 28.086 Si.pz-vbc.UPF
ATOMIC_POSITIONS bohr
 Si {p0}
 Si {p1}
K_POINTS automatic
 4 4 4 0 0 0
"""
os.makedirs(WORK, exist_ok=True)
base = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) * ALAT
rows = np.zeros((2, 3, 2, 3))
total = 0.0
for atom in range(2):
    for d in range(3):
        f = {}
        for sign in (+1, -1):
            pos = base.copy()
            pos[atom, d] += sign * H
            name = f"si_{atom}{'xyz'[d]}{'p' if sign > 0 else 'm'}"
            text = TEMPLATE.format(pseudo=PSEUDO, out=f"{WORK}/tmp_{name}", alat=ALAT,
                                   p0=" ".join(f"{x:.10f}" for x in pos[0]),
                                   p1=" ".join(f"{x:.10f}" for x in pos[1]))
            open(f"{WORK}/{name}.in", "w").write(text)
            t = time.time()
            log = subprocess.run([PWX, "-in", f"{WORK}/{name}.in"], capture_output=True,
                                 text=True, env={**os.environ, "OMP_NUM_THREADS": "1"}).stdout
            wall = time.time() - t
            total += wall
            open(f"{WORK}/{name}.out", "w").write(log)
            forces = [list(map(float, m.groups())) for m in re.finditer(
                r"atom\s+\d+\s+type\s+\d+\s+force =\s+(\S+)\s+(\S+)\s+(\S+)", log)][:2]
            f[sign] = np.array(forces)
            it = re.search(r"convergence has been achieved in\s+(\d+)", log)
            print(f"{name}: {wall:.1f} s, {it.group(1) if it else '?'} iterations", flush=True)
        rows[atom, d] = -(f[+1] - f[-1]) / (2 * H)
print(f"pw.x total over 12 runs: {total:.1f} s", flush=True)
phi = 0.5 * (rows + rows.transpose(2, 3, 0, 1))
flat = phi.reshape(6, 6)
amu_ry = 911.44424310865645
w2 = np.linalg.eigvalsh(flat / (28.086 * amu_ry))
print("pw.x forces, frequencies (cm^-1):",
      np.round(np.sign(w2) * np.sqrt(np.abs(w2)) * 109737.31568160, 2).tolist(), flush=True)
np.save(f"{WORK}/pwx_phi.npy", phi)
