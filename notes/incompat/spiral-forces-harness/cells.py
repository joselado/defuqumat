"""The cells of the spiral force and stress check: a two-oxygen chain and its supercell.

Two oxygen atoms per cell, both off the origin and the second off the chain
axis, so that the force on each is not a zero of symmetry, the structure factor
``e^{-i (G - q) . tau}`` of the displaced table is not 1, and the shear entries
of the stress are not zero. The spiral is the quarter turn ``q = b3/4``; the
supercell is four cells along ``c`` with the same atoms repeated.

``dataset`` is ``'us'`` (``O.pz-rrkjus.UPF``) or ``'paw'`` (``O.pz-kjpaw.UPF``),
or ``'nc'``, the same geometry with hydrogen (``H.pz-vbc.UPF``, norm-conserving
and with no projectors, at dual 4), which is the cheap cell for the Hubbard
term alone. ``'us-pbe'`` and ``'paw-pbe'`` are the PBE datasets (``O.pbe-rrkjus.UPF``,
``O.pbe-kjpaw.UPF``), under the default ``noncollinear_gga = 'grad_m'``.
``hubbard`` adds ``U O-2p`` (``U H-1s``) on every atom, in ``kind``
projectors.
"""

from pathlib import Path

PSEUDO = {"us": "O.pz-rrkjus.UPF", "paw": "O.pz-kjpaw.UPF", "nc": "H.pz-vbc.UPF",
          "us-pbe": "O.pbe-rrkjus.UPF", "paw-pbe": "O.pbe-kjpaw.UPF",
          "us-rel": "O.rel-pbe-n-rrkjus_psl.1.0.0.UPF"}
ELEMENT = {"us": ("O", 16.0, "2p", 200.0, 20), "paw": ("O", 16.0, "2p", 200.0, 20),
           "us-pbe": ("O", 16.0, "2p", 200.0, 20), "paw-pbe": ("O", 16.0, "2p", 200.0, 20),
           "us-rel": ("O", 16.0, "2p", 200.0, 20),
           "nc": ("H", 1.008, "1s", 100.0, 8)}


def _relativistic(dataset):
    """``'us-rel'``: the fully-relativistic dataset at ``soc_scale = 0``, as a spiral takes it."""
    return "    lspinorb = .true., soc_scale = 0.0\n" if dataset.endswith("-rel") else ""
ROOT = Path(__file__).resolve().parents[3]
PSEUDO_DIR = ROOT / "tests" / "data" / "pseudo"

#: Transverse box (bohr), chain period (bohr), and the two atoms (bohr).
A = 9.0
C = 5.2
ATOMS = ((0.0, 0.0, 0.7), (3.0, 1.0, 2.9))


def _hubbard(dataset, kind):
    """``kind`` is the projector set, ``+J`` adds ``J = 1 eV`` (``lda_plus_u_kind = 1``)."""
    label, _, manifold, _, _ = ELEMENT[dataset]
    projectors, _, extra = kind.partition("+")
    text = f"HUBBARD {{{projectors}}}\nU {label}-{manifold} 4.0\n"
    if extra == "J":
        text += f"J {label}-{manifold} 1.0\n"
    return text


def spiral(dataset="us", q3=0.25, nbnd=None, ecutwfc=25.0, ecutrho=None,
           hubbard=False, kind="atomic", conv_thr=1e-10, a=A, atoms=ATOMS):
    label, mass, _, rho_cut, bands = ELEMENT[dataset]
    nbnd = bands if nbnd is None else nbnd
    ecutrho = rho_cut if ecutrho is None else ecutrho
    lines = "".join(f" {label} {x:.10f} {y:.10f} {z:.10f}\n" for x, y, z in atoms)
    text = f""" &control
    calculation = 'scf'
 /
 &system
    ibrav = 6, celldm(1) = {a}, celldm(3) = {C / a:.14f},
    nat = {len(atoms)}, ntyp = 1,
    ecutwfc = {ecutwfc}, ecutrho = {ecutrho},
    occupations = 'smearing', smearing = 'gaussian', degauss = 0.10
    noncolin = .true.
{_relativistic(dataset)}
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
 {label}  {mass}  {PSEUDO[dataset]}
ATOMIC_POSITIONS bohr
{lines}K_POINTS {{automatic}}
 1 1 4 0 0 0
"""
    if hubbard:
        text += _hubbard(dataset, kind)
    return text


def supercell(dataset="us", nbnd=None, ecutwfc=25.0, ecutrho=None, hubbard=False,
              kind="atomic", cells=4, a=A, atoms=ATOMS):
    """``cells`` unit cells along ``c``, atoms cell-major: index ``2 j + a``."""
    label, mass, _, rho_cut, bands = ELEMENT[dataset]
    nbnd = cells * bands if nbnd is None else nbnd
    ecutrho = rho_cut if ecutrho is None else ecutrho
    lines = "".join(
        f" {label} {x:.10f} {y:.10f} {z + C * j:.10f}\n"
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
{_relativistic(dataset)}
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
 {label}  {mass}  {PSEUDO[dataset]}
ATOMIC_POSITIONS bohr
{lines}K_POINTS {{automatic}}
 1 1 1 0 0 1
"""
    if hubbard:
        text += _hubbard(dataset, kind)
    return text
