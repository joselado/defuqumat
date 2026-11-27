"""Sketch: the sp3 trial orbitals on the two atoms of silicon, and the turned axes.

A schematic, with no data.npz. The cell is the fcc cell of pw.x,
a1 = (-1, 0, 1) a/2, a2 = (0, 1, 1) a/2, a3 = (-1, 1, 0) a/2, with the atoms at
the crystal coordinates (0, 0, 0) and (1/4, 1/4, 1/4), as in the snippets of
the page. The lobes of sp3 are those of Wannier90: along (1, 1, 1),
(1, -1, -1), (-1, 1, -1) and (-1, -1, 1) of the local axes. The script finds
the four bonds of each atom from the lattice and asserts what the page says:
with "Si:sp3" the lobes of the second atom are along its bonds and those of
the first atom are opposite to its bonds, and with the axes of the second
atom turned (z=0,0,1:x=0,1,0) both sets are opposite to the bonds.
"""
import itertools

import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch
import style

LATTICE = 0.5 * np.array([[-1, 0, 1], [0, 1, 1], [-1, 1, 0]], dtype=float)   # units of a
ATOMS = np.array([[0, 0, 0], [0.25, 0.25, 0.25]]) @ LATTICE
LOBES = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)
TURNED = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], dtype=float)   # rows: the local x, y, z
TILT = np.deg2rad(25.0)                    # the view is turned about the bond by this angle


def bonds(atom):
    """The unit vectors from an atom to its four neighbours, of the other sublattice."""
    other = ATOMS[1 - atom]
    found = []
    for n in itertools.product(range(-2, 3), repeat=3):
        d = other + np.array(n) @ LATTICE - ATOMS[atom]
        if abs(np.linalg.norm(d) - np.sqrt(3) / 4) < 1e-9:
            found.append(d / np.linalg.norm(d))
    assert len(found) == 4
    return np.array(found)


def same_set(a, b):
    return all(np.abs(b - row).sum(axis=1).min() < 1e-9 for row in a)


BONDS = [bonds(0), bonds(1)]
PLAIN = [LOBES, LOBES]
TURN = [LOBES, LOBES @ TURNED]
assert same_set(PLAIN[1], BONDS[1]) and same_set(PLAIN[0], -BONDS[0])
assert same_set(TURN[1], -BONDS[1]) and same_set(TURN[0], -BONDS[0])


def frame():
    """The screen axes: the bond from atom 1 to atom 2 points to the right."""
    right = (ATOMS[1] - ATOMS[0]) / np.linalg.norm(ATOMS[1] - ATOMS[0])
    e1 = np.array([1.0, 1.0, 0.0]) / np.sqrt(2)         # normal to the bond
    e2 = np.cross(right, e1)
    view = np.cos(TILT) * e1 + np.sin(TILT) * e2        # from the origin to the reader
    return right, np.cross(view, right), view


def screen(v):
    """Orthographic view: the screen x and y of a point, and its depth toward the reader."""
    right, up, view = frame()
    return np.array([v @ right, v @ up]), v @ view


def panel(ax, lobes, title):
    scale = 4.0                               # lengths in units of a/4
    for atom in range(2):
        centre, _ = screen(scale * ATOMS[atom])
        for bond in BONDS[atom]:
            end, _ = screen(scale * ATOMS[atom] + np.sqrt(3) * bond)
            ax.plot([centre[0], end[0]], [centre[1], end[1]], color=style.ink2(), lw=1.2,
                    zorder=1)
            if np.abs(end - screen(scale * ATOMS[1 - atom])[0]).max() > 1e-9:
                ax.add_patch(Circle(end, 0.09, color=style.ink2(), zorder=2))
        for lobe in sorted(lobes[atom], key=lambda v: screen(v)[1]):
            tip, depth = screen(scale * ATOMS[atom] + 0.95 * lobe)
            ax.add_patch(FancyArrowPatch(centre, tip, color=style.color(atom),
                                         arrowstyle="-|>", mutation_scale=11,
                                         lw=2.6 if depth > screen(scale * ATOMS[atom])[1] else 1.6,
                                         shrinkA=0, shrinkB=0, zorder=4))
        ax.add_patch(Circle(centre, 0.16, color=style.ink(), zorder=5))
    first, second = screen(scale * ATOMS[0])[0], screen(scale * ATOMS[1])[0]
    ax.text(first[0], first[1] - 1.9, "atom 1\n(0, 0, 0)", ha="center", va="top", fontsize=9,
            color=style.color(0))
    ax.text(second[0], second[1] - 1.9, "atom 2\n(1/4, 1/4, 1/4)", ha="center", va="top",
            fontsize=9, color=style.color(1))
    ax.set_title(title, fontsize=10)
    ax.set_xlim(-1.9, 3.6)
    ax.set_ylim(-2.9, 2.1)
    ax.set_aspect("equal")
    ax.axis("off")


def triad(ax):
    origin = np.array([-1.3, -2.3])
    for vector, name in zip(np.eye(3), ("x", "y", "z")):
        tip = origin + 0.6 * screen(vector)[0]
        ax.add_patch(FancyArrowPatch(origin, tip, color=style.ink2(), arrowstyle="-|>",
                                     mutation_scale=7, lw=0.9, shrinkA=0, shrinkB=0))
        ax.text(*(origin + 0.82 * screen(vector)[0]), "$%s$" % name, ha="center", va="center",
                fontsize=9, color=style.ink2())


def draw():
    fig, (a, b) = style.figure(2)
    panel(a, PLAIN, '"Si:sp3": the lobes of atom 2 are along its bonds,\n'
                    "those of atom 1 are opposite to its bonds")
    panel(b, TURN, "axes of atom 2 turned by 90 degrees about $z$:\n"
                   "both sets are opposite to the bonds")
    triad(a)
    fig.tight_layout()
    return fig


style.main(draw)
