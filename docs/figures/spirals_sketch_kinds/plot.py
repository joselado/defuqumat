"""Sketch: a helix, a cycloid and a conical spiral, with the axis n and q drawn.

A schematic, with no data.npz. The chain is along z, drawn to the right, x is
up and y points toward the reader, drawn down and to the left, as in the
sketch of the Dzyaloshinskii-Moriya vector. The moment of atom j is turned by
-q j about the axis n from its direction on atom 0, the sense of the code.
Helix: n along q, the moment turns in the plane across the chain. Cycloid: n
along y, across q, the moment turns in the xz plane, which contains the chain.
Conical spiral: a helix plus a constant part along n.
"""
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch
import style

STEP = np.deg2rad(50.0)          # the angle between neighbours
NATOMS = 6
LENGTH = 0.46                    # the length of a moment, the spacing is 1
CONE = np.deg2rad(50.0)          # the half angle of the cone
DEPTH = 0.55 * np.array([-np.cos(np.deg2rad(40.0)), -np.sin(np.deg2rad(40.0))])


def screen(v):
    """A vector (x, y, z) on the page: z to the right, x up, y toward the reader."""
    v = np.asarray(v, dtype=float)
    return np.array([v[..., 2] + DEPTH[0] * v[..., 1], v[..., 0] + DEPTH[1] * v[..., 1]]).T


def arrow(ax, start, end, color, lw=1.6, scale=9):
    ax.add_patch(FancyArrowPatch(start, end, color=color, arrowstyle="-|>",
                                 mutation_scale=scale, lw=lw, shrinkA=0, shrinkB=0,
                                 zorder=4))


def moment(kind, j):
    """The unit moment of atom j as (x, y, z)."""
    t = -STEP * j
    if kind == "helix":                       # about z, from x
        return np.array([np.cos(t), np.sin(t), 0.0])
    if kind == "cycloid":                     # about y, from x: y cross x = -z
        return np.array([np.cos(t), 0.0, -np.sin(t)])
    return np.array([np.sin(CONE) * np.cos(t), np.sin(CONE) * np.sin(t), np.cos(CONE)])


def path(kind):
    """The curve that the tip of the moment follows, as (x, y, z)."""
    t = np.linspace(0.0, 2 * np.pi, 80)
    zero = np.zeros_like(t)
    if kind == "helix":
        return np.stack([np.cos(t), np.sin(t), zero], axis=1)
    if kind == "cycloid":
        return np.stack([np.cos(t), zero, np.sin(t)], axis=1)
    return np.stack([np.sin(CONE) * np.cos(t), np.sin(CONE) * np.sin(t),
                     np.cos(CONE) + zero], axis=1)


def panel(ax, kind, title, note, axis):
    ax.plot([-0.5, NATOMS - 0.5], [0, 0], color=style.ink2(), lw=0.8, zorder=1)
    for j in range(NATOMS):
        site = np.array([j, 0.0])
        ring = site + LENGTH * screen(path(kind))
        ax.plot(ring[:, 0], ring[:, 1], color=style.ink2(), lw=0.7, ls=":", zorder=2)
        ax.add_patch(Circle(site, 0.07, color=style.ink2(), zorder=3))
        arrow(ax, site, site + LENGTH * screen(moment(kind, j)), style.color(0))
    # q along the chain, and the axis n
    arrow(ax, (1.2, -0.95), (2.6, -0.95), style.ink(), lw=1.2)
    ax.text(2.7, -0.95, r"$\mathbf{q}$", ha="left", va="center", fontsize=11)
    start = np.array([3.6, -0.95])
    if axis == "z":
        arrow(ax, start, start + [0.9, 0.0], style.color(1), lw=1.4)
        ax.text(start[0] + 1.0, -0.95, r"$\hat{\mathbf{n}}$", ha="left", va="center",
                fontsize=11, color=style.color(1))
    else:
        start = start + [0.6, 0.25]
        arrow(ax, start, start + 1.1 * DEPTH, style.color(1), lw=1.4)
        ax.text(start[0] + 0.12, start[1] - 0.25, r"$\hat{\mathbf{n}}$", ha="left",
                va="center", fontsize=11, color=style.color(1))
    ax.set_title(title, fontsize=10)
    ax.text(0.5 * (NATOMS - 1), -1.55, note, ha="center", va="top", fontsize=9)
    ax.set_xlim(-0.8, NATOMS - 0.2)
    ax.set_ylim(-2.15, 0.85)
    ax.set_aspect("equal")
    ax.axis("off")


def triad(ax):
    origin = np.array([-0.35, -0.80])
    for vector, name, shift in (((0.42, 0, 0), "$x$", (0.0, 0.08)),
                                ((0, 0.7, 0), "$y$", (-0.10, -0.04)),
                                ((0, 0, 0.42), "$z$", (0.09, 0.0))):
        tip = origin + screen(vector)
        arrow(ax, origin, tip, style.ink(), lw=0.9, scale=6)
        ax.text(tip[0] + shift[0], tip[1] + shift[1], name, ha="center", va="center",
                fontsize=8)


def draw():
    fig, (a, b, c) = style.figure(3)
    panel(a, "helix", r"helix: $\hat{\mathbf{n}}$ along $\mathbf{q}$",
          "the moments turn in the plane across the chain", "z")
    panel(b, "cycloid", r"cycloid: $\hat{\mathbf{n}}$ across $\mathbf{q}$",
          "the moments turn in a plane that contains the chain", "y")
    panel(c, "cone", r"conical spiral: $\hat{\mathbf{n}}$ along $\mathbf{q}$",
          r"a helix and a constant moment along $\hat{\mathbf{n}}$", "z")
    triad(a)
    fig.tight_layout()
    return fig


style.main(draw)
