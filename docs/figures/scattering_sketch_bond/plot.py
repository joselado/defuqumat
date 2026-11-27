"""Sketch: the bond charges of diamond, and why they give the (222) reflection.

A schematic, with no data.npz. One atom at the origin, its four neighbours at
(1,1,1)a/4, (1,-1,-1)a/4, (-1,1,-1)a/4 and (-1,-1,1)a/4, and a point charge b
in the middle of each bond. The arrows are exp(+i H.r) of the four charges, the
convention of the page, for the indices (2,-2,-2) and (0,0,-2) of the table.
"""
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch
import style

NEIGHBOURS = np.array([(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]) / 4.0
BONDS = 0.5 * NEIGHBOURS                       # the middle of each bond, in units of a
NAMES = [r"$(1,1,1)$", r"$(1,\bar1,\bar1)$", r"$(\bar1,1,\bar1)$", r"$(\bar1,\bar1,1)$"]


def project(r):
    """An oblique view of a point (x, y, z)."""
    x, y, z = r
    return np.array([0.95 * x + 0.45 * y, z + 0.28 * y - 0.10 * x])


def arrow(ax, start, end, color, lw=1.6, scale=10):
    ax.add_patch(FancyArrowPatch(start, end, color=color, arrowstyle="-|>",
                                 mutation_scale=scale, lw=lw, shrinkA=0, shrinkB=0,
                                 zorder=4))


def tetrahedron(ax):
    size = 6.0                                  # the drawing unit per lattice constant
    centre = np.zeros(2)
    ax.add_patch(Circle(centre, 0.20, color=style.color(0), zorder=3))
    offsets = [(0.30, 0.10), (0.32, -0.05), (-0.34, 0.14), (-0.32, 0.12)]
    aligns = ["left", "left", "right", "right"]
    for neighbour, bond, name, offset, align in zip(NEIGHBOURS, BONDS, NAMES, offsets, aligns):
        end, middle = size * project(neighbour), size * project(bond)
        ax.plot([0, end[0]], [0, end[1]], color=style.ink2(), lw=1.4, zorder=1)
        ax.add_patch(Circle(end, 0.20, color=style.color(0), zorder=3))
        ax.add_patch(Circle(middle, 0.13, color=style.color(1), zorder=4))
        ax.text(middle[0] + offset[0], middle[1] + offset[1], name + r"$\,a/8$",
                color=style.color(1), ha=align, va="center", fontsize=9)
    ax.text(0.32, 0.0, "atom at 0", color=style.color(0), ha="left", va="center", fontsize=8)
    ax.text(-2.9, 2.55, "silicon atoms, and a charge $b$\nin the middle of each bond",
            ha="left", va="bottom", fontsize=9)
    ax.set_xlim(-3.0, 3.0)
    ax.set_ylim(-2.7, 3.3)
    ax.set_aspect("equal")
    ax.axis("off")


def chain_of_arrows(ax, x0, hkl, name, comment, spread):
    """The four arrows exp(i H.r), head to tail, starting at (x0, 0)."""
    ax.plot([x0 - 1.1, x0 + 1.6], [0, 0], color=style.ink2(), lw=0.6, zorder=1)
    ax.plot([x0, x0], [-4.5, 1.6], color=style.ink2(), lw=0.6, zorder=1)
    ax.text(x0 + 1.65, 0.0, "Re", color=style.ink2(), ha="left", va="center", fontsize=8)
    ax.text(x0, 1.65, "Im", color=style.ink2(), ha="center", va="bottom", fontsize=8)
    point = np.zeros(2)
    for j, bond in enumerate(BONDS):
        phase = 2 * np.pi * np.dot(hkl, bond)
        step = np.array([np.cos(phase), np.sin(phase)])
        shift = np.array([x0 + spread * (j + 1), 0.0])
        arrow(ax, point + shift, point + step + shift, style.color(1))
        point = point + step
    total = point
    if np.linalg.norm(total) > 1e-9:
        label = r"$F = %+.0f\,i\,b$" % total[1]
    else:
        ax.add_patch(Circle((x0, 0.0), 0.08, color=style.ink(), zorder=6))
        label = r"$F = 0$"
    ax.text(x0 + 0.3, 3.1, name, ha="center", va="bottom", fontsize=10)
    ax.text(x0 + 0.3, 2.45, comment, ha="center", va="bottom", fontsize=9)
    ax.text(x0 + 0.3, -4.75, label, ha="center", va="top", fontsize=10)


def phasors(ax):
    chain_of_arrows(ax, 0.0, (2, -2, -2), r"$(2,\bar2,\bar2)$", "the four add", 0.0)
    chain_of_arrows(ax, 5.2, (0, 0, -2), r"$(0,0,\bar2)$", "two up, two down", 0.28)
    ax.text(-1.2, 4.3, r"$F(\mathbf{H}) = b\,\sum_{\rm bonds} e^{i\mathbf{H}\cdot\mathbf{r}}$",
            ha="left", va="bottom", fontsize=10)
    ax.set_xlim(-1.6, 7.6)
    ax.set_ylim(-5.6, 5.6)
    ax.set_aspect("equal")
    ax.axis("off")


def draw():
    fig, (a, b) = style.figure(2, gridspec_kw={"width_ratios": [1.0, 1.1]})
    tetrahedron(a)
    phasors(b)
    fig.tight_layout()
    return fig


style.main(draw)
