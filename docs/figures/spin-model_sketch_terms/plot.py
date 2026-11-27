"""Sketch: the three terms of the spin model, each as a picture of moments.

A schematic, with no data.npz. In the right panel the moments are in the
plane of the drawing, so e_i x e_j is normal to it. It points toward the
reader when the moment turns counter-clockwise from i to j.
"""
import numpy as np
from matplotlib.patches import Arc, Circle, FancyArrowPatch
import style


def arrow(ax, start, end, color, lw=1.8, scale=12, rad=0.0):
    ax.add_patch(FancyArrowPatch(start, end, color=color, arrowstyle="-|>",
                                 mutation_scale=scale, lw=lw, shrinkA=0, shrinkB=0,
                                 connectionstyle=f"arc3,rad={rad}", zorder=4))


def moment(ax, x, y, degrees, length=1.0):
    """A moment centred on an atom, at an angle from the vertical, clockwise."""
    a = np.radians(degrees)
    d = 0.5 * length * np.array([np.sin(a), np.cos(a)])
    ax.add_patch(Circle((x, y), 0.09, color=style.ink2(), zorder=3))
    arrow(ax, (x - d[0], y - d[1]), (x + d[0], y + d[1]), style.color(0))


def frame(ax, title, formula, reads):
    ax.set_title(title, fontsize=10)
    ax.text(0.0, -1.0, formula, ha="center", va="top", fontsize=11)
    ax.text(0.0, -1.42, reads, ha="center", va="top", fontsize=9, color=style.ink2())
    ax.set_xlim(-1.9, 1.9)
    ax.set_ylim(-1.8, 1.25)
    ax.set_aspect("equal")
    ax.axis("off")


def exchange(ax):
    ax.plot([-0.75, 0.75], [0, 0], color=style.ink2(), lw=1.0, zorder=1)
    moment(ax, -0.75, 0.0, -20.0)
    moment(ax, 0.75, 0.0, 30.0)
    # the angle between the two, drawn on the right atom
    ax.plot([0.75, 0.75 - 0.75 * np.sin(np.radians(20))],
            [0.0, 0.75 * np.cos(np.radians(20))], color=style.ink2(), lw=0.8, ls=":")
    ax.add_patch(Arc((0.75, 0.0), 1.2, 1.2, theta1=60.0, theta2=110.0, color=style.ink2(),
                     lw=0.9))
    ax.text(0.83, 0.78, r"$\theta$", ha="center", fontsize=10)
    ax.text(-1.05, 0.55, r"$\mathbf{e}_i$", ha="right", fontsize=11)
    ax.text(1.2, 0.5, r"$\mathbf{e}_j$", ha="left", fontsize=11)
    frame(ax, "exchange: the angle between two moments",
          r"$E = -J_{ij}\,\mathbf{e}_i\cdot\mathbf{e}_j = -J_{ij}\cos\theta$",
          r"from the even part of $E(\mathbf{q})$")


def anisotropy(ax):
    ax.plot([0, 0], [-0.75, 1.0], color=style.ink2(), lw=1.0, ls="--", zorder=1)
    ax.text(0.06, 1.0, r"$\hat{\mathbf{n}}$, an axis of the crystal", ha="left", va="center",
            fontsize=9)
    moment(ax, 0.0, 0.0, 40.0, length=1.2)
    ax.add_patch(Arc((0, 0), 0.8, 0.8, theta1=50.0, theta2=90.0, color=style.ink2(), lw=0.9))
    ax.text(0.17, 0.55, r"$\theta$", ha="center", fontsize=10)
    ax.text(0.55, 0.42, r"$\mathbf{e}_i$", ha="left", fontsize=11)
    frame(ax, "anisotropy: the angle to the lattice",
          r"$E = -K(\mathbf{e}_i\cdot\hat{\mathbf{n}})^2 = K\sin^2\theta + \mathrm{const}$",
          r"from $E(\theta)$ or from the torque")


def chirality(ax):
    ax.plot([-0.75, 0.75], [0, 0], color=style.ink2(), lw=1.0, zorder=1)
    moment(ax, -0.75, 0.0, -25.0)
    moment(ax, 0.75, 0.0, 25.0)
    ax.text(-1.1, 0.5, r"$\mathbf{e}_i$", ha="right", fontsize=11)
    ax.text(1.1, 0.5, r"$\mathbf{e}_j$", ha="left", fontsize=11)
    # the moment turns clockwise from i to j, so e_i x e_j points into the page
    arrow(ax, (-0.35, 0.85), (0.35, 0.85), style.ink2(), lw=1.0, scale=8, rad=-0.35)
    ax.text(0.0, 1.05, "clockwise from $i$ to $j$", ha="center", va="bottom", fontsize=8,
            color=style.ink2())
    ax.add_patch(Circle((-0.12, 0.42), 0.13, fill=False, ec=style.color(2), lw=1.4, zorder=4))
    ax.add_patch(Circle((-0.12, 0.42), 0.04, color=style.color(2), lw=0, zorder=4))
    ax.text(0.08, 0.42, r"$\mathbf{D}_{ij}$", ha="left", va="center", fontsize=11,
            color=style.color(2))
    frame(ax, "Dzyaloshinskii-Moriya: the sense of the turn",
          r"$E = \mathbf{D}_{ij}\cdot(\mathbf{e}_i\times\mathbf{e}_j)$",
          r"from the odd part of $E(\mathbf{q})$, with spin-orbit coupling")


def draw():
    fig, (a, b, c) = style.figure(3)
    exchange(a)
    anisotropy(b)
    chirality(c)
    fig.tight_layout()
    return fig


style.main(draw)
