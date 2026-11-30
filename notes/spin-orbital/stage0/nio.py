"""NiO, second cell of Stage 0: the spiral at the commensurate q against its supercell.

    python3 nio.py size            # estimate_size of both runs, no SCF
    python3 nio.py spiral          # the spiral, primitive cell, q = b2/2
    python3 nio.py supercell       # the doubled cell, moments +x and -x

No NiO cell with the nickel PAW file exists in the repository, so this one is
written here: rock salt NiO, ``a = 7.88`` bohr, in the fcc primitive cell of
``ibrav = 2`` (Ni at the origin, O at (1/2, 1/2, 1/2) crystal), with
``Ni.rel-pbe-spn-kjpaw_psl.1.0.0.UPF`` (the only nickel PAW file of the tests,
fully relativistic) at ``lspinorb = .true., soc_scale = 0`` and
``O.pbe-kjpaw.UPF``, and ``U Ni-3d 4.6`` on ``ortho-atomic`` projectors.

In this cell ``b2 = (1, 1, 1) 2 pi/a``, so ``q = b2/2`` is the L point, the
type-II order of NiO: q.a1 = q.a3 = 0 and q.a2 = pi. The supercell is
``a1, 2 a2, a3`` with the two nickels at 0 and a2, moments along +x and -x in a
noncollinear run with the same dataset at ``soc_scale = 0`` (a collinear
``nspin = 2`` run cannot take a fully relativistic dataset at the same
footing). The spiral's ``2 4 2`` grid puts ``k + q/2`` on itself and folds onto
the supercell's ``2 2 2``. The cutoff (40/320 Ry) is below the dataset's
suggestion (75/478): the comparison is between two runs of one functional at
one cutoff, which does not need the converged number.
"""

import sys
import warnings

import numpy as np

import chain
from defuqumat.scf import run_scf

warnings.simplefilter("ignore")

COMMON = """ &control
    calculation = 'scf'
 /
 &system
    ibrav = {ibrav}, celldm(1) = 7.88, nat = {nat}, ntyp = {ntyp},
    ecutwfc = 40.0, ecutrho = 320.0,
    occupations = 'smearing', smearing = 'gaussian', degauss = 0.02
    noncolin = .true., lspinorb = .true., soc_scale = 0.0
    nosym = .true.
{magnet}    nbnd = {nbnd}
 /
 &electrons
    mixing_beta = 0.3
    conv_thr = 1e-9
 /
"""

SPIRAL = COMMON.format(
    ibrav=2, nat=2, ntyp=2, nbnd=40,
    magnet=("    starting_magnetization(1) = 0.5, angle1(1) = 90.0\n"
            "    spiral_q(1) = 0.0, spiral_q(2) = 0.5, spiral_q(3) = 0.0\n")) + """ATOMIC_SPECIES
 Ni 58.69 Ni.rel-pbe-spn-kjpaw_psl.1.0.0.UPF
 O  16.00 O.pbe-kjpaw.UPF
ATOMIC_POSITIONS crystal
 Ni 0.0 0.0 0.0
 O  0.5 0.5 0.5
K_POINTS automatic
 2 4 2 0 0 0
HUBBARD {ortho-atomic}
U Ni-3d 4.6
"""

SUPERCELL = COMMON.format(
    ibrav=0, nat=4, ntyp=3, nbnd=80,
    magnet=("    starting_magnetization(1) = 0.5, angle1(1) = 90.0, angle2(1) = 0.0\n"
            "    starting_magnetization(2) = 0.5, angle1(2) = 90.0, angle2(2) = 180.0\n")) + """CELL_PARAMETERS alat
 -0.5 0.0 0.5
  0.0 1.0 1.0
 -0.5 0.5 0.0
ATOMIC_SPECIES
 Ni1 58.69 Ni.rel-pbe-spn-kjpaw_psl.1.0.0.UPF
 Ni2 58.69 Ni.rel-pbe-spn-kjpaw_psl.1.0.0.UPF
 O   16.00 O.pbe-kjpaw.UPF
ATOMIC_POSITIONS crystal
 Ni1 0.0 0.0  0.0
 Ni2 0.0 0.5  0.0
 O   0.5 0.25 0.5
 O   0.5 0.75 0.5
K_POINTS automatic
 2 2 2 0 0 0
HUBBARD {ortho-atomic}
U Ni1-3d 4.6
U Ni2-3d 4.6
"""

what = sys.argv[1]
if what == "size":
    from defuqumat.sizing import estimate_size
    for tag, text in (("spiral", SPIRAL), ("supercell", SUPERCELL)):
        system, pseudos = chain.build(text)
        print(tag, "nk", system.kpoints.nk, estimate_size(system, pseudos), flush=True)
else:
    text = SPIRAL if what == "spiral" else SUPERCELL
    cells = 1 if what == "spiral" else 2
    system, pseudos = chain.build(text)
    with chain.Clock() as c:
        result = run_scf(system, pseudos, conv_thr=1e-9, max_iterations=200)
    terms = result.energy_terms or {}
    m = np.asarray(result.site_moments, dtype=float)
    print(f"[nio {what}] converged={result.converged} it={result.iterations} "
          f"E/cell={result.total_energy / cells:.10f} "
          f"(E-Eewald)/cell={(result.total_energy - terms.get('ewald', 0.0)) / cells:.10f} "
          f"moments={np.round(m, 4).tolist()} {c.seconds:.0f}s peakRSS={chain.peak_mb():.0f}MB",
          flush=True)
