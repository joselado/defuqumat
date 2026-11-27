"""The verifier's own cells for the spiral force and stress (2026-11-26).

Written apart from ``spiral-forces-harness/cells.py`` so that nothing about
the geometry is shared with the implementer's check:

* ``tri``: three oxygen atoms per period in a **triclinic** box (``ibrav = 0``),
  ``a1`` tilted out of the plane perpendicular to the chain, so ``b3`` is not
  parallel to ``a3`` and ``q = b3/3`` has a transverse cartesian component.
  The supercell is three cells along ``a3``.
* ``si``: two silicon atoms per period in another triclinic box at
  ``q = b3/3``, for the datasets the implementer did not use
  (``Si.pz-n-rrkjus_psl.0.1.UPF``, ``Si.pz-n-kjpaw_psl.0.1.UPF``).

Each spiral cell takes a 1 x 1 x M mesh unshifted, whose ``k +- q/2`` fold
onto the supercell's ``k3 = 1/2`` (``M (j/M +- 1/(2M)) = j +- 1/2``).
"""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PSEUDO_DIR = ROOT / "tests" / "data" / "pseudo"

PSEUDO = {
    "us": "O.pz-rrkjus.UPF",
    "paw": "O.pz-kjpaw.UPF",
    "si-us": "Si.pz-n-rrkjus_psl.0.1.UPF",
    "si-paw": "Si.pz-n-kjpaw_psl.0.1.UPF",
    "h": "H.pz-vbc.UPF",
    "fe-us": "Fe.pz-nd-rrkjus.UPF",
    "as-paw": "As.pbe-n-kjpaw_psl.1.0.0.UPF",
    # The fix round's two (2026-11-27): the fully-relativistic ultrasoft
    # dataset at ``soc_scale = 0``, and PBE ultrasoft under an explicit
    # ``noncollinear_gga = 'kubler'``; their &system lines are in ``EXTRA``.
    "us-rel": "O.rel-pbe-n-rrkjus_psl.1.0.0.UPF",
    "us-pbe-kubler": "O.pbe-rrkjus.UPF",
}
#: element, mass, Hubbard manifold, ecutwfc, ecutrho, bands per atom
ELEMENT = {
    "us": ("O", 16.0, "2p", 25.0, 200.0, 10),
    "paw": ("O", 16.0, "2p", 25.0, 200.0, 10),
    "si-us": ("Si", 28.0855, "3p", 20.0, 120.0, 8),
    "si-paw": ("Si", 28.0855, "3p", 20.0, 120.0, 8),
    "h": ("H", 1.008, "1s", 25.0, 100.0, 4),
    "fe-us": ("Fe", 55.845, "3d", 25.0, 200.0, 18),
    "as-paw": ("As", 74.9216, "4p", 20.0, 100.0, 8),
    "us-rel": ("O", 16.0, "2p", 25.0, 200.0, 10),
    "us-pbe-kubler": ("O", 16.0, "2p", 25.0, 200.0, 10),
}
#: Lines added to &system after ``noncolin``, on the spiral and its supercell alike.
EXTRA = {
    "us-rel": "    lspinorb = .true., soc_scale = 0.0\n",
    "us-pbe-kubler": "    noncollinear_gga = 'kubler'\n",
}


def geometry(name, c=None):
    """``(cell (3, 3) bohr rows, atoms (n, 3) bohr, M)``."""
    if name == "tri":
        c = 7.6 if c is None else c
        cell = np.array([[9.0, 0.0, 1.0],
                         [1.2, 8.8, -0.7],
                         [0.6, 0.3, c]])
        atoms = np.array([[0.0, 0.0, 0.4],
                          [3.1, 0.9, 2.9],
                          [0.4, 3.3, 5.2]])
        return cell, atoms, 3
    if name == "si":
        c = 8.4 if c is None else c
        cell = np.array([[10.0, 0.0, 1.2],
                         [-0.9, 9.5, 0.7],
                         [0.5, -0.4, c]])
        atoms = np.array([[0.0, 0.0, 0.5],
                          [3.4, 1.3, 4.6]])
        return cell, atoms, 3
    if name == "fe":
        # A zigzag iron chain, two atoms per period, 3.7 and 4.2 bohr apart
        # (c = 5.5: the grids triple exactly, ``gridscan-fe.log``).
        c = 5.5 if c is None else c
        cell = np.array([[9.0, 0.0, 0.9],
                         [-0.8, 8.6, 0.6],
                         [0.5, -0.3, c]])
        atoms = np.array([[0.0, 0.0, 0.4],
                          [2.8, 0.9, 2.6]])
        return cell, atoms, 3
    if name == "as":
        # Two arsenic atoms per period, 5.9 and 6.0 bohr apart, so each keeps
        # most of its atomic moment.
        c = 10.0 if c is None else c
        cell = np.array([[10.0, 0.0, 1.0],
                         [-0.8, 9.6, 0.6],
                         [0.5, -0.3, c]])
        atoms = np.array([[0.0, 0.0, 0.4],
                          [3.4, 1.2, 5.1]])
        return cell, atoms, 3
    if name == "htri":
        # The hydrogen twin of ``tri`` for the norm-conserving finite
        # differences: three atoms, a smaller triclinic box so the orbitals'
        # transverse images overlap.
        c = 6.0 if c is None else c
        cell = np.array([[6.5, 0.0, 0.8],
                         [0.9, 6.2, -0.5],
                         [0.4, 0.2, c]])
        atoms = np.array([[0.0, 0.0, 0.3],
                          [2.3, 0.6, 2.2],
                          [0.3, 2.4, 4.1]])
        return cell, atoms, 3
    if name == "htri2":
        # ``htri`` with the atoms 3.8 to 3.9 bohr apart, where they keep a
        # moment (at 3.0 to 3.3 bohr the spiral SCF lands on m = 2e-7).
        c = 7.8 if c is None else c
        cell = np.array([[6.5, 0.0, 0.8],
                         [0.9, 6.2, -0.5],
                         [0.4, 0.2, c]])
        atoms = np.array([[0.0, 0.0, 0.3],
                          [2.6, 0.8, 2.9],
                          [0.4, 2.9, 5.4]])
        return cell, atoms, 3
    if name == "htri3":
        # Three hydrogen atoms 5.1 to 5.4 bohr apart in a 9 bohr triclinic box,
        # for the finite differences alone (no supercell, so no grid rule):
        # ``htri2`` at 3.8 bohr still lands on m = 3e-7.
        c = 12.6 if c is None else c
        cell = np.array([[9.0, 0.0, 0.8],
                         [1.0, 8.6, -0.5],
                         [0.4, 0.2, c]])
        atoms = np.array([[0.0, 0.0, 0.3],
                          [3.0, 1.0, 4.3],
                          [0.5, 3.2, 8.5]])
        return cell, atoms, 3
    raise ValueError(name)


def _hubbard(dataset, kind):
    label, _, manifold, *_ = ELEMENT[dataset]
    projectors, _, extra = kind.partition("+")
    text = f"HUBBARD {{{projectors}}}\nU {label}-{manifold} 4.0\n"
    if extra == "J":
        text += f"J {label}-{manifold} 1.0\n"
    return text


def _text(dataset, cell, atoms, spiral_q, kmesh, nbnd, hubbard, kind, conv_thr,
          beta, degauss, ecutwfc, ecutrho, starting=0.6):
    label, mass, _, wfc, rho, _ = ELEMENT[dataset]
    ecutwfc = wfc if ecutwfc is None else ecutwfc
    ecutrho = rho if ecutrho is None else ecutrho
    spiral = "" if spiral_q is None else (
        f"    spiral_q(1) = {spiral_q[0]!r}, spiral_q(2) = {spiral_q[1]!r}, "
        f"spiral_q(3) = {spiral_q[2]!r}\n")
    vectors = "".join(f" {x:.10f} {y:.10f} {z:.10f}\n" for x, y, z in cell)
    lines = "".join(f" {label} {x:.10f} {y:.10f} {z:.10f}\n" for x, y, z in atoms)
    text = f""" &control
    calculation = 'scf'
 /
 &system
    ibrav = 0,
    nat = {len(atoms)}, ntyp = 1,
    ecutwfc = {ecutwfc}, ecutrho = {ecutrho},
    occupations = 'smearing', smearing = 'gaussian', degauss = {degauss}
    noncolin = .true.
{EXTRA.get(dataset, "")}    nosym = .true.
    starting_magnetization(1) = {starting}
    angle1(1) = 90.0
{spiral}    nbnd = {nbnd}
 /
 &electrons
    mixing_beta = {beta}
    conv_thr = {conv_thr}
 /
ATOMIC_SPECIES
 {label}  {mass}  {PSEUDO[dataset]}
CELL_PARAMETERS bohr
{vectors}ATOMIC_POSITIONS bohr
{lines}K_POINTS {{automatic}}
 {kmesh}
"""
    if hubbard:
        text += _hubbard(dataset, kind)
    return text


def spiral(dataset, name, hubbard=False, kind="atomic", conv_thr=1e-10, beta=0.3,
           degauss=0.1, nbnd=None, ecutwfc=None, ecutrho=None, atoms=None, c=None):
    cell, base, cells = geometry(name, c)
    atoms = base if atoms is None else np.asarray(atoms)
    nbnd = ELEMENT[dataset][5] * len(atoms) if nbnd is None else nbnd
    return _text(dataset, cell, atoms, (0.0, 0.0, 1.0 / cells), f"1 1 {cells} 0 0 0",
                 nbnd, hubbard, kind, conv_thr, beta, degauss, ecutwfc, ecutrho)


def supercell(dataset, name, hubbard=False, kind="atomic", degauss=0.1, nbnd=None,
              ecutwfc=None, ecutrho=None, c=None, texture=False):
    """``M`` cells along ``a3``, atoms cell-major: index ``n j + a``.

    ``texture`` (fix round, 2026-11-27) adds a ``STARTING_MOMENTS`` card with
    the moments of cell ``j`` turned by ``-2 pi j / M`` in the xy plane. A
    fixed-density solve reads no starting moment except for one decision:
    whether they are all parallel, in which case a gradient-corrected run
    takes the sign of ``m`` along that axis (``compute_ux``, ``pw.x``'s
    ``lsign``) where the spiral itself always takes ``|m|``. Under
    ``noncollinear_gga = 'kubler'`` the two are different functionals of the
    same density.
    """
    cell, atoms, cells = geometry(name, c)
    big = cell.copy()
    big[2] = cells * cell[2]
    every = np.concatenate([atoms + j * cell[2] for j in range(cells)])
    nbnd = cells * ELEMENT[dataset][5] * len(atoms) if nbnd is None else nbnd
    text = _text(dataset, big, every, None, "1 1 1 0 0 1", nbnd, hubbard, kind,
                 1e-10, 0.3, degauss, ecutwfc, ecutrho)
    if texture:
        rows = []
        for j in range(cells):
            angle = -2.0 * np.pi * j / cells
            rows += [f"  {0.6 * np.cos(angle):.10f} {0.6 * np.sin(angle):.10f} 0.0\n"] * len(atoms)
        text += "STARTING_MOMENTS\n" + "".join(rows)
    return text
