"""One SCF of an I17-mag cell, its projections under every rule, saved to npz.

usage: run_cell.py <stem> <outdir>
"""
import functools
import sys
import time
from pathlib import Path

import numpy as np

import defuqumat
from defuqumat import Calculator
import defuqumat.projwfc.projections as P

print("defuqumat from", defuqumat.__file__, flush=True)
stem, outdir = sys.argv[1], Path(sys.argv[2])
outdir.mkdir(parents=True, exist_ok=True)
repo = Path(defuqumat.__file__).resolve().parents[1]
cases = repo / "tests" / "data" / "qe"

t0 = time.time()
calc = Calculator.from_file(cases / f"{stem}.in", pseudo_dir=repo / "tests/data/pseudo")
scf = calc.get_scf()
calculation = calc.calculation
sym = calculation.symmetries
print(f"{stem}: converged={scf.converged} it={scf.iterations} E={scf.total_energy!r} "
      f"m={scf.magnetization_vector} use_symmetry={calculation.use_symmetry} "
      f"nsym={sym.nsym if sym is not None else None} "
      f"t_rev={int(np.sum(sym.t_rev_array())) if sym is not None else None} "
      f"nk={calculation.system.kpoints.nk} SCF {time.time()-t0:.1f}s", flush=True)

states = np.asarray(scf.wavefunctions)
states = states.reshape((1,) + states.shape[-3:])
channels = P.calculation_channels(calculation)

out = dict(
    energy=scf.total_energy,
    magnetization=np.asarray(scf.magnetization_vector, dtype=float),
    eigenvalues=np.asarray(scf.eigenvalues).reshape(states.shape[1], -1),
    occupations=np.asarray(scf.occupations).reshape(states.shape[1], -1),
    weights=np.asarray(calculation.system.kpoints.weights),
    kpoints=np.asarray(calculation.system.kpoints.coords),
    fermi=scf.fermi_energy,
    labels=np.array([(c.atom, c.wfc, c.l, c.j, c.mj, c.index) for c in channels]),
    nsym=sym.nsym if sym is not None else 1,
)

original = P.build_projection_symmetry
original_mapping = P.atom_mapping


def own_atom(cell, structure, symmetries):
    """The mutation: a time-reversed operation gathers from the column's own atom."""
    mapping = np.array(original_mapping(cell, structure, symmetries))
    mapping[np.asarray(symmetries.t_rev_array()) == 1] = np.arange(mapping.shape[1])
    return mapping


rules = (("flip", "unitary", "naive", "drop", "irt") if calculation.use_symmetry
         else ("flip",))
for rule in rules:
    P.build_projection_symmetry = functools.partial(
        original, _time_reversed="flip" if rule == "irt" else rule)
    if rule == "irt":
        P.atom_mapping = own_atom
    try:
        t1 = time.time()
        proj = np.asarray(P.atomic_projections(calculation, states, symmetrize=True))
        out[f"proj_{rule}"] = proj[0]  # (nk, nwfc, nbnd)
        print(f"  rule {rule}: {time.time()-t1:.1f}s", flush=True)
    finally:
        P.build_projection_symmetry = original
        P.atom_mapping = original_mapping
proj = np.asarray(P.atomic_projections(calculation, states, symmetrize=False))
out["proj_raw"] = proj[0]
np.savez(outdir / f"{stem}.npz", **out)
print(f"saved {outdir / (stem + '.npz')}  total {time.time()-t0:.1f}s", flush=True)
