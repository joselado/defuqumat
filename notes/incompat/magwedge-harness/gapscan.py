"""Where to cut the bands of the collinear iron cell: min_k gap above each count, whole 4x4x4 grid."""
from pathlib import Path

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
import jax.numpy as jnp

from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo.upf import read_upf
from defuqumat.system.builder import build_system
from defuqumat.system.kpoints import KPoints, for_spin
from defuqumat.workflows.nscf import fixed_density_states

ROOT = Path(defuqumat.__file__).resolve().parents[1]
CASES = ROOT / "tests" / "data" / "qe"
PSEUDO = ROOT / "tests" / "data" / "pseudo"
HERE = Path(__file__).resolve().parent

import sys
cell = sys.argv[1] if len(sys.argv) > 1 else "fe-col"
if cell == "fe-col":
    text = (CASES / "fe-bcc-sfac.in").read_text().replace(" 8 8 8 0 0 0", " 4 4 4 0 0 0")
    store, grid = "fe-col-file-scf.npz", (4, 4, 4)
else:
    text = (CASES / "h3-chain-lsda-fixed.in").read_text().replace(
        "nosym = .true.", "").replace("noinv = .true.", "")
    store, grid = "h3-col-8-scf.npz", (1, 1, 8)
system = build_system(parse_pw_input(text))
pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
density = jnp.asarray(np.load(HERE / store, allow_pickle=True)["density"])
axes = [np.arange(m) / m for m in grid]
points = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
whole = for_spin(KPoints.from_crystal(points, np.full(len(points), 1 / len(points)), system.cell,
                                      precision=system.kpoints.precision), system.nspin)
_, _, eig, _ = fixed_density_states(system, pseudos, density, whole, nbnd=30, conv_thr=1e-10)
eig = np.asarray(eig)
print("shape", eig.shape)
for n in range(3, 29):
    gap = np.min(eig[..., n] - eig[..., n - 1])
    print(f"nbnd {n}: min gap above {gap:.3e} Ry")
