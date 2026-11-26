"""The cells of the spiral force and stress check: a two-oxygen chain and its supercell.

Two oxygen atoms per cell, both off the origin and the second off the chain
axis, so that the force on each is not a zero of symmetry, the structure factor
``e^{-i (G - q) . tau}`` of the displaced table is not 1, and the shear entries
of the stress are not zero. The spiral is the quarter turn ``q = b3/4``; the
supercell is four cells along ``c`` with the same atoms repeated.

``dataset`` is ``'us'`` (``O.pz-rrkjus.UPF``) or ``'paw'`` (``O.pz-kjpaw.UPF``).
``hubbard`` adds ``U O-2p`` on every oxygen, in ``kind`` projectors.
"""

from pathlib import Path

PSEUDO = {"us": "O.pz-rrkjus.UPF", "paw": "O.pz-kjpaw.UPF"}
ROOT = Path(__file__).resolve().parents[3]
PSEUDO_DIR = ROOT / "tests" / "data" / "pseudo"

#: Transverse box (bohr), chain period (bohr), and the two atoms (bohr).
A = 9.0
C = 5.2
ATOMS = ((0.0, 0.0, 0.7), (0.9, 0.4, 3.3))


def _hubbard(labels, kind):
    return f"HUBBARD {{{kind}}}\n" + "".join(f"U {label}-2p 4.0\n" for label in labels)


def spiral(dataset="us", q3=0.25, nbnd=20, ecutwfc=25.0, ecutrho=200.0,
           hubbard=False, kind="atomic", conv_thr=1e-10, a=A, atoms=ATOMS):
    lines = "".join(f" O {x:.10f} {y:.10f} {z:.10f}\n" for x, y, z in atoms)
    text = f""" &control
    calculation = 'scf'
 /
 &system
    ibrav = 6, celldm(1) = {a}, celldm(3) = {C / a:.14f},
    nat = {len(atoms)}, ntyp = 1,
    ecutwfc = {ecutwfc}, ecutrho = {ecutrho},
    occupations = 'smearing', smearing = 'gaussian', degauss = 0.10
    noncolin = .true.
    nosym = .true.
    starting_magnetization(1) = 0.6
    angle1(1) = 90.0
    spiral_q(1) = 0.0, spiral_q(2) = 0.0, spiral_q(3) = {q3}
    nbnd = {nbnd}
 /
 &electrons
    mixing_beta = 0.3
    conv_thr = {conv_thr}
 /
ATOMIC_SPECIES
 O  16.0  {PSEUDO[dataset]}
ATOMIC_POSITIONS bohr
{lines}K_POINTS {{automatic}}
 1 1 4 0 0 0
"""
    if hubbard:
        text += _hubbard(["O"], kind)
    return text


def supercell(dataset="us", nbnd=80, ecutwfc=25.0, ecutrho=200.0, hubbard=False,
              kind="atomic", cells=4, a=A, atoms=ATOMS):
    """``cells`` unit cells along ``c``, atoms cell-major: index ``2 j + a``."""
    lines = "".join(
        f" O {x:.10f} {y:.10f} {z + C * j:.10f}\n"
        for j in range(cells) for x, y, z in atoms)
    text = f""" &control
    calculation = 'scf'
 /
 &system
    ibrav = 6, celldm(1) = {a}, celldm(3) = {cells * C / a:.14f},
    nat = {cells * len(atoms)}, ntyp = 1,
    ecutwfc = {ecutwfc}, ecutrho = {ecutrho},
    occupations = 'smearing', smearing = 'gaussian', degauss = 0.10
    noncolin = .true.
    nosym = .true.
    starting_magnetization(1) = 0.6
    angle1(1) = 90.0
    nbnd = {nbnd}
 /
 &electrons
    mixing_beta = 0.3
    conv_thr = 1e-10
 /
ATOMIC_SPECIES
 O  16.0  {PSEUDO[dataset]}
ATOMIC_POSITIONS bohr
{lines}K_POINTS {{automatic}}
 1 1 1 0 0 1
"""
    if hubbard:
        text += _hubbard(["O"], kind)
    return text
