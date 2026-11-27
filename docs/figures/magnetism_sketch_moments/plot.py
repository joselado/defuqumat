"""Sketch: a collinear and a noncollinear magnetization.

A schematic, with no data.npz. Two atoms, each with a Gaussian cloud of spin
density. In the collinear panels the magnetization has one axis, so it is a
number at each point, n_up - n_down. In the noncollinear panel each cloud has
its own direction, and the magnetization is the vector
m(r) = g(r - R_1) e_1 + g(r - R_2) e_2 at each point.
"""
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch
import style

ATOMS = np.array([[-1.1, 0.0], [1.1, 0.0]])
WIDTH = 0.62                     # the width of each cloud


def cloud(x, y, centre):
    return np.exp(-((x - centre[0])**2 + (y - centre[1])**2) / (2 * WIDTH**2))


def moment(ax, centre, direction, color):
    d = 0.55 * np.asarray(direction, dtype=float)
    ax.add_patch(FancyArrowPatch(centre - d, centre + d, color=color, arrowstyle="-|>",
                                 mutation_scale=13, lw=2.2, shrinkA=0, shrinkB=0,
                                 zorder=5))


def frame(ax, title, note):
    for centre in ATOMS:
        ax.add_patch(Circle(centre, 0.07, color=style.ink2(), zorder=4))
    ax.set_title(title, fontsize=10)
    ax.text(0.0, -1.75, note, ha="center", va="top", fontsize=9)
    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-2.3, 1.6)
    ax.set_aspect("equal")
    ax.axis("off")


def collinear(ax, signs, title, note):
    x, y = np.meshgrid(np.linspace(-2.5, 2.5, 201), np.linspace(-1.6, 1.6, 129))
    m = sum(s * cloud(x, y, centre) for s, centre in zip(signs, ATOMS))
    for sign, color in ((+1, style.color(0)), (-1, style.color(1))):
        part = np.clip(sign * m, 0.0, None)
        ax.contourf(x, y, part, levels=[0.15, 0.4, 0.7, 1.1], colors=[color],
                    alpha=0.28)
    for s, centre in zip(signs, ATOMS):
        moment(ax, centre, (0.0, s), style.color(0) if s > 0 else style.color(1))
    frame(ax, title, note)


def noncollinear(ax):
    x, y = np.meshgrid(np.linspace(-2.3, 2.3, 17), np.linspace(-1.35, 1.35, 11))
    directions = np.array([[0.0, 1.0], [1.0, 0.0]])        # 90 degrees apart
    mx = sum(cloud(x, y, c) * d[0] for c, d in zip(ATOMS, directions))
    my = sum(cloud(x, y, c) * d[1] for c, d in zip(ATOMS, directions))
    keep = np.hypot(mx, my) > 0.06
    ax.quiver(x[keep], y[keep], mx[keep], my[keep], color=style.color(2), pivot="mid",
              scale=9.0, width=0.007, zorder=3)
    for centre, d in zip(ATOMS, directions):
        moment(ax, centre, d, style.ink())
    frame(ax, "noncollinear", r"$\mathbf{m}(\mathbf{r})$ is a vector at each point")


def draw():
    fig, (a, b, c) = style.figure(3)
    collinear(a, (+1, +1), "collinear, a ferromagnet",
              r"$m(\mathbf{r}) = n_\uparrow - n_\downarrow$ is a number, here positive")
    collinear(b, (+1, -1), "collinear, an antiferromagnet",
              "the same axis, the sign changes between the atoms")
    noncollinear(c)
    fig.tight_layout()
    return fig


style.main(draw)
