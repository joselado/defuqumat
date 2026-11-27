"""Sketch: two strains of a cell, and the sign of the stress.

A schematic, with no data.npz. A strain maps every point r to (1 + eps) r,
with eps a symmetric matrix. Left: eps_xx = 0.25 changes a length. Middle:
eps_xy = eps_yx = 0.18 changes an angle. Right: the sign of the stress,
sigma = -(1/Omega) dE/d(eps), which is the sign of pw.x. A crystal that is
smaller than its equilibrium lowers its energy when it expands, so its stress
and its pressure P = tr(sigma)/3 are positive, and it pushes outward.
"""
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon
import style

SQUARE = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
SITES = np.array([[x, y] for x in (-0.5, 0.0, 0.5) for y in (-0.5, 0.0, 0.5)])


def arrow(ax, start, end, color, lw=1.6):
    ax.add_patch(FancyArrowPatch(start, end, color=color, arrowstyle="-|>",
                                 mutation_scale=11, lw=lw, shrinkA=0, shrinkB=0,
                                 zorder=4))


def cell(ax, strain, color):
    """The unstrained cell, dashed, and the strained one with its atoms."""
    deform = np.eye(2) + np.asarray(strain)
    ax.add_patch(Polygon(SQUARE, closed=True, fill=False, ls="--", lw=0.9,
                         ec=style.ink2()))
    ax.add_patch(Polygon(SQUARE @ deform.T, closed=True, fill=False, lw=1.5, ec=color))
    ax.plot(*(SITES @ deform.T).T, "o", color=color, ms=5, zorder=3)
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.3, 1.05)
    ax.set_aspect("equal")
    ax.axis("off")


def draw():
    fig, (a, b, c) = style.figure(3)

    cell(a, [[0.25, 0.0], [0.0, 0.0]], style.color(0))
    a.text(0.0, 0.95, r"$\epsilon_{xx} > 0$", ha="center", va="top", fontsize=11)
    a.text(0.0, -0.78, "a length changes", ha="center", va="top", fontsize=9)

    cell(b, [[0.0, 0.18], [0.18, 0.0]], style.color(0))
    b.text(0.0, 0.95, r"$\epsilon_{xy} = \epsilon_{yx} > 0$", ha="center", va="top",
           fontsize=11)
    b.text(0.0, -0.78, "an angle changes", ha="center", va="top", fontsize=9)

    cell(c, [[-0.2, 0.0], [0.0, -0.2]], style.color(1))
    for direction in ([1, 0], [-1, 0], [0, 1], [0, -1]):
        d = np.array(direction, dtype=float)
        arrow(c, 0.42 * d, 0.78 * d, style.color(1))
    c.text(0.0, 0.95, r"smaller than equilibrium: $\sigma > 0$", ha="center", va="top",
           fontsize=11)
    c.text(0.0, -0.78, "the crystal pushes outward,\n"
           r"$P = \frac{1}{3}\mathrm{tr}\,\sigma > 0$", ha="center", va="top", fontsize=9)
    fig.tight_layout()
    return fig


style.main(draw)
