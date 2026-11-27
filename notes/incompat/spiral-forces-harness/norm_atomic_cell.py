"""Is ``norm-atomic`` a property of the cell? A collinear chain against its doubled cell.

No spiral at all: the two-hydrogen chain of ``cells.py`` as a collinear
ferromagnet, its unit cell (1 x 1 x 4 k) against the cell doubled along the
chain (1 x 1 x 2 k), each converged, for ``atomic``, ``ortho-atomic`` and
``norm-atomic`` projectors. The first two are invariant under the choice of
cell; ``norm-atomic`` divides each Bloch-summed orbital by the diagonal of its
overlap, which takes the overlap with the orbital's own images in the unit
cell and with *other* atoms' orbitals in the doubled one.
"""
import sys
from pathlib import Path

import defuqumat

print("defuqumat from", defuqumat.__file__, flush=True)

from defuqumat.io.pwin import parse_pw_input  # noqa: E402
from defuqumat.pseudo import read_upf  # noqa: E402
from defuqumat.scf import run_scf  # noqa: E402
from defuqumat.system import build_system  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cells  # noqa: E402


def text(cells_along, kind):
    atoms = "".join(f" H {x} {y} {z + cells.C * j}\n"
                    for j in range(cells_along) for x, y, z in cells.ATOMS)
    return f""" &control
    calculation = 'scf'
 /
 &system
    ibrav = 6, celldm(1) = {cells.A}, celldm(3) = {cells_along * cells.C / cells.A:.14f},
    nat = {2 * cells_along}, ntyp = 1, ecutwfc = 25.0,
    occupations = 'smearing', smearing = 'gaussian', degauss = 0.10
    nspin = 2, starting_magnetization(1) = 0.6, nosym = .true.
 /
 &electrons
    mixing_beta = 0.3
    conv_thr = 1e-12
 /
ATOMIC_SPECIES
 H  1.008  H.pz-vbc.UPF
ATOMIC_POSITIONS bohr
{atoms}K_POINTS {{automatic}}
 1 1 {4 // cells_along} 0 0 0
HUBBARD {{{kind}}}
U H-1s 4.0
"""


for kind in ("atomic", "ortho-atomic", "norm-atomic"):
    energies = []
    for n in (1, 2):
        system = build_system(parse_pw_input(text(n, kind)))
        pseudos = tuple(read_upf(cells.PSEUDO_DIR / s.pseudo_file)
                        for s in system.structure.species)
        result = run_scf(system, pseudos, conv_thr=1e-12, mixing_beta=0.3,
                         max_iterations=200)
        energies.append((result.converged, (result.total_energy - result.energy_terms["ewald"]) / n,
                         result.energy_terms["hubbard"] / n))
    print(f"{kind}: converged {energies[0][0]} {energies[1][0]}; per cell, without Ewald, "
          f"doubled - unit = {energies[1][1] - energies[0][1]:.3e} Ry, "
          f"E_U doubled - unit = {energies[1][2] - energies[0][2]:.3e}", flush=True)
