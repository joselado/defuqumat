"""Verifier's harness: one SCF, the raw complex projections, and the symmetrised ones.

usage: run.py <input.in> <out.npz>

Saves the raw amplitudes ``proj0[k, c, n] = <phi_c|psi_nk>`` (ortho-atomic, NC so no S),
the public path's symmetrised projections (``atomic_projections(symmetrize=True)``),
the weights ``wg``, the energy, the moment, the group (rotations, t_rev, irt) and the
channel labels. The rules are applied afterwards in ``compare.py``, from the raw
amplitudes, so the comparison does not reuse the code's contraction for the controls.
"""
import sys
import time
from pathlib import Path

import numpy as np

import defuqumat
from defuqumat import Calculator
from defuqumat.projwfc import projections as P
from defuqumat.system.symmetry import atom_mapping

print("defuqumat from", defuqumat.__file__, flush=True)
case, out = Path(sys.argv[1]), Path(sys.argv[2])
repo = Path(defuqumat.__file__).resolve().parents[1]
t0 = time.time()
calc = Calculator.from_file(case, pseudo_dir=repo / "tests/data/pseudo")
scf = calc.get_scf()
calculation = calc.calculation
system = calculation.system
sym = calculation.symmetries
nsym = sym.nsym if (sym is not None and calculation.use_symmetry) else 1
print(f"{case.name}: converged={scf.converged} it={scf.iterations} "
      f"E={scf.total_energy!r} m={scf.magnetization_vector} nsym={nsym} "
      f"nk={system.kpoints.nk} SCF {time.time() - t0:.1f}s", flush=True)

states = np.asarray(scf.wavefunctions)
states = states.reshape((1,) + states.shape[-3:])
phi = np.asarray(P.atomic_orbitals(calculation, "ortho-atomic"))
proj0 = np.einsum("kgi,kbg->kib", np.conj(phi), states[0])
public = np.asarray(P.atomic_projections(calculation, states, symmetrize=True))[0]
channels = P.calculation_channels(calculation)
data = dict(
    energy=scf.total_energy,
    moment=np.asarray(scf.magnetization_vector, dtype=float),
    wg=np.asarray(scf.occupations).reshape(states.shape[1], -1),
    proj0=proj0,
    public=public,
    labels=np.array([(c.atom, c.wfc, c.l, c.j, c.mj, c.index, c.m)
                     for c in channels], dtype=float),
    nsym=nsym,
)
if nsym > 1:
    data["rotations"] = np.asarray(sym.rotation_array())
    data["t_rev"] = np.asarray(sym.t_rev_array())
    data["irt"] = atom_mapping(system.cell, system.structure, sym)
np.savez(out, **data)
print(f"saved {out}, total {time.time() - t0:.1f}s", flush=True)
