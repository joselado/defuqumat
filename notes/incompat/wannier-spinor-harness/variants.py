"""A of several projection sets, and of mutated code, from one SCF and one solve each.

usage: variants.py <case dir> <scf input> <base.npz> <out prefix> <json>
json: {"divisions", "num_bands", "exclude_bands", "variants": {name: {"projections": [...],
        "mutation": null | "scalar_q" | "no_down"}}}
Each variant is a run_wannier call (num_iter = 0: only the matrices matter here); its
amn is saved beside the base run's mmn, eig and tables as <out prefix>_<name>.npz.
"""
import json
import sys
from pathlib import Path

import defuqumat

print("defuqumat from", defuqumat.__file__, flush=True)
import numpy as np

import defuqumat.wannier.matrices as matrices
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV

case = Path(sys.argv[1])
base = dict(np.load(sys.argv[3]))
prefix = sys.argv[4]
opts = json.loads(sys.argv[5])
calc = Calculator.from_file(case / sys.argv[2], pseudo_dir=str((case / ".." / ".." / "pseudo").resolve()))
calc.get_scf()

original_aug = matrices._cached_augmentation
original_guiding = matrices.guiding_on_mesh


def scalar_q(calculation, qcart):
    """The control: q_ij(0) of the dataset's betas on both spin blocks, no fcoef sandwich."""
    from defuqumat.topology.augmentation import _scalar_blocks, augmentation_species_at_q

    per_species = augmentation_species_at_q(calculation, np.asarray(qcart, dtype=float))
    phases = np.ones(len(calculation.system.structure.types))
    q = np.asarray(_scalar_blocks(calculation, per_species, phases))
    out = np.zeros((2, 2) + q.shape, dtype=complex)
    out[0, 0] = out[1, 1] = q
    return out


def no_down(states, projections, volume, extra_tables=None):
    """The control: the trial orbitals of spin down set to zero (A of the up ones only)."""
    for k, g in original_guiding(states, projections, volume, extra_tables):
        g = g.copy()
        for n, p in enumerate(projections):
            if p.spin == -1:
                g[n] = 0.0
        yield k, g


for name, v in opts["variants"].items():
    matrices._cached_augmentation = scalar_q if v.get("mutation") == "scalar_q" else original_aug
    matrices.guiding_on_mesh = no_down if v.get("mutation") == "no_down" else original_guiding
    kw = dict(num_bands=opts["num_bands"], divisions=tuple(opts["divisions"]), symmetry=False,
              engine_options=dict(num_iter=0, dis_num_iter=0))
    if opts.get("exclude_bands"):
        kw["exclude_bands"] = opts["exclude_bands"]
    w = calc.get_wannier(len(base["spreads"]), v["projections"], **kw)
    out = dict(base)
    out["amn"], out["mmn"] = w.amn, w.mmn
    out["eig_ev"] = w.eigenvalues * RY_TO_EV
    print(name, "eig vs base", float(np.max(np.abs(out["eig_ev"] - base["eig_ev"]))), flush=True)
    np.savez(f"{prefix}_{name}.npz", **out)
matrices._cached_augmentation = original_aug
matrices.guiding_on_mesh = original_guiding
