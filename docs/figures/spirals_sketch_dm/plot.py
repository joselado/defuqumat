"""Sketch: the Dzyaloshinskii-Moriya vector of a bond, and the two cycloids.

A schematic, with no data.npz. The axes are those of the nickel chain of the
page: the bond along z, the heavy atom on the +x side, y toward the reader.
In this drawing S_i x S_j of two moments in the plane is along +y (toward the
reader) when the moment turns counter-clockwise from i to j.
"""
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch
import style

STEP = np.deg2rad(50.0)          # the angle between neighbours in the cycloids


def arrow(ax, start, end, color, lw=1.6, scale=10):
    ax.add_patch(FancyArrowPatch(start, end, color=color, arrowstyle="-|>",
                                 mutation_scale=scale, lw=lw, shrinkA=0, shrinkB=0,
                                 zorder=4))


def moment(ax, x, y, angle, color, length=0.9):
    d = 0.5 * length * np.array([np.cos(angle), np.sin(angle)])
    arrow(ax, (x - d[0], y - d[1]), (x + d[0], y + d[1]), color)


def toward_reader(ax, x, y, r, color):
    """A vector that points out of the page: a circle with a dot."""
    ax.add_patch(Circle((x, y), r, fill=False, ec=color, lw=1.4, zorder=4))
    ax.add_patch(Circle((x, y), 0.28 * r, color=color, lw=0, zorder=4))


def into_page(ax, x, y, r, color):
    """A vector that points into the page: a circle with a cross."""
    ax.add_patch(Circle((x, y), r, fill=False, ec=color, lw=1.4, zorder=4))
    s = 0.7 * r
    ax.plot([x - s, x + s], [y - s, y + s], color=color, lw=1.2, zorder=4)
    ax.plot([x - s, x + s], [y + s, y - s], color=color, lw=1.2, zorder=4)


def triangle(ax):
    left, right, heavy = np.array([-1.3, 0.0]), np.array([1.3, 0.0]), np.array([0.0, 1.5])
    ax.plot(*zip(left, right), color=style.ink2(), lw=1.2, zorder=1)
    ax.plot(*zip(left, heavy, right), color=style.ink2(), lw=1.0, ls=":", zorder=1)
    for site in (left, right):
        ax.add_patch(Circle(site, 0.13, color=style.ink2(), zorder=2))
    ax.add_patch(Circle(heavy, 0.26, color=style.color(1), zorder=2))
    ax.text(heavy[0] + 0.38, heavy[1], "heavy atom", ha="left", va="center", fontsize=9)
    moment(ax, *left, np.deg2rad(115.0), style.color(0))
    moment(ax, *right, np.deg2rad(65.0), style.color(0))
    ax.text(left[0] - 0.42, 0.42, r"$\mathbf{S}_i$", ha="right", fontsize=11)
    ax.text(right[0] + 0.42, 0.42, r"$\mathbf{S}_j$", ha="left", fontsize=11)
    toward_reader(ax, 0.0, 0.52, 0.15, style.color(2))
    ax.text(0.0, 0.26, r"$\mathbf{D}_{ij}$", ha="center", va="top", fontsize=11,
            color=style.color(2))
    ax.text(0.0, -0.75, r"$E = \mathbf{D}_{ij}\cdot(\mathbf{S}_i\times\mathbf{S}_j)$",
            ha="center", va="top", fontsize=11)
    ax.text(0.0, -1.25, r"$\mathbf{D}_{ij}$ is normal to the triangle",
            ha="center", va="top", fontsize=9)
    # the axes of the page's nickel chain
    origin = np.array([-2.35, 1.05])
    arrow(ax, origin, origin + [0.6, 0.0], style.ink(), lw=1.0, scale=7)
    arrow(ax, origin, origin + [0.0, 0.6], style.ink(), lw=1.0, scale=7)
    toward_reader(ax, *origin, 0.07, style.ink())
    ax.text(origin[0] + 0.68, origin[1], r"$z$", ha="left", va="center", fontsize=9)
    ax.text(origin[0], origin[1] + 0.66, r"$x$", ha="center", va="bottom", fontsize=9)
    ax.text(origin[0] - 0.14, origin[1] - 0.12, r"$y$", ha="right", va="top", fontsize=9)
    ax.set_xlim(-2.8, 2.8)
    ax.set_ylim(-1.7, 2.1)
    ax.set_aspect("equal")
    ax.axis("off")


def cycloid(ax, y, sense, symbol, text):
    n = np.arange(7)
    for k in n:
        ax.add_patch(Circle((k, y), 0.09, color=style.ink2(), zorder=2))
        moment(ax, k, y, 0.5 * np.pi + sense * STEP * k, style.color(0), length=0.72)
    symbol(ax, 6.85, y, 0.14, style.ink())
    ax.text(3.0, y - 0.62, text, ha="center", va="top", fontsize=9)


def cycloids(ax):
    cycloid(ax, 1.55, -1.0, into_page,
            r"$\mathbf{S}_i\times\mathbf{S}_j$ into the page:  $E = -D\,\sin\theta$ per bond, the lower one")
    cycloid(ax, -0.65, +1.0, toward_reader,
            r"$\mathbf{S}_i\times\mathbf{S}_j$ toward the reader:  $E = +D\,\sin\theta$ per bond, the higher one")
    ax.text(-0.35, 2.3, r"the two cycloids, for $\mathbf{D}$ toward the reader",
            ha="left", va="bottom", fontsize=9)
    ax.set_xlim(-0.6, 7.3)
    ax.set_ylim(-1.75, 2.75)
    ax.set_aspect("equal")
    ax.axis("off")


def draw():
    fig, (a, b) = style.figure(2, gridspec_kw={"width_ratios": [1.0, 1.25]})
    triangle(a)
    cycloids(b)
    fig.tight_layout()
    return fig


style.main(draw)
