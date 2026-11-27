"""Our side of a spinor Wannier reference: SCF, then get_wannier, the matrices saved.

usage: ours.py <case dir> <scf input> <out.npz> <json options>
The json holds: num_wann, projections (list), num_bands, exclude_bands (list or null),
divisions, engine_options (dict), dis_win, dis_froz, and optionally "write_w90" (a prefix).
"""
import json
import sys
import time
from pathlib import Path

import defuqumat

print("defuqumat from", defuqumat.__file__, flush=True)
import numpy as np

from defuqumat import Calculator
from defuqumat.units import RY_TO_EV

case = Path(sys.argv[1])
scf_input = sys.argv[2]
out = sys.argv[3]
opts = json.loads(sys.argv[4])
pseudo = case / ".." / ".." / "pseudo"

t0 = time.time()
calc = Calculator.from_file(case / scf_input, pseudo_dir=str(pseudo.resolve()))
result = calc.get_scf()
print(f"SCF: E = {float(result.total_energy):.10f} Ry, {time.time() - t0:.1f} s", flush=True)
kw = dict(num_bands=opts.get("num_bands"), divisions=tuple(opts["divisions"]),
          symmetry=False, engine_options=opts.get("engine_options", {}))
for key in ("exclude_bands", "dis_win", "dis_froz"):
    if opts.get(key) is not None:
        kw[key] = opts[key]
t1 = time.time()
w = calc.get_wannier(opts["num_wann"], opts["projections"], **kw)
print(f"wannier: {time.time() - t1:.1f} s, converged {w.converged}, iterations {w.iterations}",
      flush=True)
terms = w.spread_terms_angstrom2()
print("terms (A^2):", {k: f"{v:.9f}" for k, v in terms.items()})
print("spreads (A^2):", np.array2string(w.spreads_angstrom2, precision=8))
np.savez(out, amn=w.amn, mmn=w.mmn, eig_ev=w.eigenvalues * RY_TO_EV, nnlist=w.nnlist,
         nncell=w.nncell, spreads=w.spreads_angstrom2, centres=w.centres_angstrom,
         omega=np.array([terms["omega_i"], terms["omega_d"], terms["omega_od"],
                         terms["omega_total"]]),
         hoppings=w.hoppings, rvectors=w.rvectors, degeneracy=w.degeneracy,
         kpoints=w.kpoints, spinors=w.spinors)
if opts.get("write_w90"):
    prefix = str(case / opts["write_w90"])
    w.write_w90(prefix, projections=opts.get("w90_projections", opts["projections"]),
                atoms=[(s, tuple(p)) for s, p in opts.get("atoms", [])],
                extra=opts.get("w90_extra", {}))
    print("wrote", prefix)
if opts.get("path"):
    path = np.array(opts["path"], dtype=float)
    np.save(out.replace(".npz", "_pathbands.npy"), w.bands_ev(path))
print(f"total {time.time() - t0:.1f} s")
