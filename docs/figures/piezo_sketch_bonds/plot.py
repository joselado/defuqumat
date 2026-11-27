"""Sketch: why a strain makes a dipole only without an inversion centre.

A schematic, with no data.npz. One atom with its neighbours, in the plane.
The strain is a stretch along x by STRAIN, the same for every position, so
the atom at the origin stays at the origin and its neighbours move. In the
left panel the atom has four neighbours and an inversion centre. In the
middle and right panels it has three neighbours and no inversion centre. In
the right panel the atom is free to move, with one spring of rest length 1
along each bond, and its place is the minimum of the energy of the three
springs (a few Newton steps). The numbers on the bonds are their lengths.
"""
import numpy as np
from matplotlib.patches import FancyArrowPatch
import style

STRAIN = 0.25
SQUARE = np.array([(1, 0), (0, 1), (-1, 0), (0, -1)], dtype=float)
TRIANGLE = np.array([(np.cos(a), np.sin(a)) for a in np.deg2rad([0, 120, 240])])


def strained(points):
    return points * np.array([1 + STRAIN, 1.0])


def relaxed(neighbours):
    """The position that minimises sum (|r - R_i| - 1)^2 / 2."""
    r = np.zeros(2)
    for _ in range(50):
        d = r - neighbours
        length = np.linalg.norm(d, axis=1)
        gradient = ((length - 1) / length) @ d
        hessian = sum((1 - 1 / l) * np.eye(2) + np.outer(v, v) / l ** 3
                      for v, l in zip(d, length))
        r = r - np.linalg.solve(hessian, gradient)
    return r


def motif(ax, before, after, centre, title, note):
    for p in before:
        ax.plot([0, p[0]], [0, p[1]], color=style.ink2(), lw=0.8, ls=":", zorder=1)
        ax.plot(*p, "o", color=style.ink2(), ms=9, mfc="none", zorder=2)
    for p in after:
        ax.plot([centre[0], p[0]], [centre[1], p[1]], color=style.ink(), lw=1.6, zorder=2)
        ax.plot(*p, "o", color=style.color(0), ms=11, zorder=3)
        mid = 0.5 * (p + centre)
        normal = np.array([-(p - centre)[1], (p - centre)[0]])
        normal = 0.2 * normal / np.linalg.norm(normal)
        ax.text(*(mid + normal), "%.2f" % np.linalg.norm(p - centre), ha="center",
                va="center", fontsize=8)
    ax.plot(0, 0, "o", color=style.ink2(), ms=7, mfc="none", zorder=3)
    ax.plot(*centre, "o", color=style.color(1), ms=9, zorder=4)
    ax.set_title(title, fontsize=9)
    ax.text(0.0, -1.55, note, ha="center", va="top", fontsize=8)
    ax.set_xlim(-1.75, 1.75)
    ax.set_ylim(-2.25, 1.35)
    ax.set_aspect("equal")
    ax.axis("off")


def draw():
    fig, (a, b, c) = style.figure(3)
    motif(a, SQUARE, strained(SQUARE), np.zeros(2), "with an inversion centre",
          "each bond has a partner that\nchanges in the same way:\nno dipole")
    motif(b, TRIANGLE, strained(TRIANGLE), np.zeros(2),
          "no inversion centre, the atom held",
          "the three bonds are not equal\nany more, so the electrons move:\n"
          "the clamped-ion term")
    centre = relaxed(strained(TRIANGLE))
    motif(c, TRIANGLE, strained(TRIANGLE), centre, "the atom free to move",
          "the atom moves by $u$ to make the\nbonds more equal: the\ninternal-strain term, $Z^* u$")
    c.add_patch(FancyArrowPatch((0.0, -0.22), (centre[0], -0.22), color=style.color(1),
                                arrowstyle="-|>", mutation_scale=8, lw=1.2,
                                shrinkA=0, shrinkB=0, zorder=5))
    c.text(0.5 * centre[0], -0.30, r"$u$", ha="center", va="top", fontsize=10,
           color=style.color(1))
    fig.tight_layout()
    return fig


style.main(draw)
