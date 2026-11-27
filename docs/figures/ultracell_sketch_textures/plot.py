"""Sketch: the three magnetic states of the hydrogen lattice that the page compares.

A schematic, with no data.npz. The moments and the energies are the printed
output of the page: the tiled ferromagnet, the antiferromagnet of the
two-cell run, and the helix of the four-cell run. In the helix the moments are
(0, 1, 0), (0, 0, 1), (0, -1, 0), (0, 0, -1) from cell to cell along x, so
they turn from y to z. The view has x to the right, y up and z toward the
reader, drawn down and to the left. A collinear run has no axis, so the
ferromagnet and the antiferromagnet are drawn along y by choice. The reference of
the helix, the noncollinear unit cell, has its moment along x.
"""
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
import style

Z_ON_PAGE = np.array([-0.62, -0.42])       # how the z axis (toward the reader) is drawn
LENGTH = 1.3                               # the arrow of a moment of 1 mu_B


def arrow(ax, start, end, color, lw=1.8, scale=11):
    ax.add_patch(FancyArrowPatch(start, end, color=color, arrowstyle="-|>",
                                 mutation_scale=scale, lw=lw, shrinkA=0, shrinkB=0,
                                 zorder=4))


def cells(ax, moments, title, lines):
    """moments: one (m_y, m_z) per cell, in mu_B."""
    n = len(moments)
    for i, (my, mz) in enumerate(moments):
        ax.add_patch(Rectangle((i, -0.5), 1.0, 1.0, fill=False, ec=style.ink2(), lw=0.8,
                               ls=":"))
        centre = np.array([i + 0.5, 0.0])
        tip = centre + LENGTH * (my * np.array([0.0, 1.0]) + mz * Z_ON_PAGE)
        tail = centre - LENGTH * (my * np.array([0.0, 1.0]) + mz * Z_ON_PAGE)
        ax.add_patch(Circle(centre, 0.07, color=style.ink2(), zorder=3))
        arrow(ax, tail, tip, style.color(0))
    ax.text(0.5 * n, 1.75, title, ha="center", va="bottom", fontsize=10)
    ax.text(0.5 * n, -1.05, lines, ha="center", va="top", fontsize=9)
    ax.set_xlim(0.5 * n - 3.2, 0.5 * n + 3.2)
    ax.set_ylim(-2.1, 2.3)
    ax.set_aspect("equal")
    ax.axis("off")


def axes(ax, origin):
    origin = np.array(origin)
    for direction, name, ha, va in (((0.55, 0.0), r"$x$", "left", "center"),
                                    ((0.0, 0.55), r"$y$", "center", "bottom"),
                                    (tuple(0.75 * Z_ON_PAGE), r"$z$", "right", "top")):
        end = origin + np.array(direction)
        arrow(ax, origin, end, style.ink(), lw=1.0, scale=7)
        ax.text(*(end + 0.08 * np.sign(direction)), name, ha=ha, va=va, fontsize=9)


def draw():
    fig, (a, b, c) = style.figure(3)
    cells(a, [(0.6234, 0.0), (0.6234, 0.0)], "tiled ferromagnet",
          r"$0.623\,\mu_B$ per cell" "\nthe reference")
    cells(b, [(0.4148, 0.0), (-0.4147, 0.0)], "antiferromagnet",
          r"$\pm0.415\,\mu_B$ per cell" "\n3.017 mRy per cell lower")
    cells(c, [(0.4608, -0.0023), (0.0023, 0.4608), (-0.4608, 0.0023), (-0.0023, -0.4608)],
          "helix, 90 degrees per cell",
          r"$0.461\,\mu_B$ per cell" "\n0.738 mRy per cell lower")
    axes(c, (-0.6, -0.2))
    fig.tight_layout()
    return fig


style.main(draw)
