"""Sketch: the anisotropy energy on the sphere of directions of the moment.

A schematic, with no data.npz. Each sphere is the set of directions of the
moment, and its color is the energy of that direction. The first two are the
uniaxial form E = K sin^2(theta), with theta the angle from the z axis. The
third is the lowest cubic form, E = K1 (a1^2 a2^2 + a2^2 a3^2 + a3^2 a1^2),
with a_i the direction cosines.
"""
import numpy as np
import matplotlib
from matplotlib.patches import Circle, FancyArrowPatch
import style

AZIMUTH, ELEVATION = np.radians(35.0), np.radians(22.0)     # where the reader stands
VIEW = np.array([np.cos(ELEVATION) * np.cos(AZIMUTH),
                 np.cos(ELEVATION) * np.sin(AZIMUTH), np.sin(ELEVATION)])
UP = np.array([0.0, 0.0, 1.0]) - VIEW[2] * VIEW
UP /= np.linalg.norm(UP)
RIGHT = np.cross(UP, VIEW)


def uniaxial(n, sign):
    """K sin^2(theta) with K = sign, from 0 to 1 after the shift."""
    e = sign * (1.0 - n[..., 2] ** 2)
    return e - e.min()


def cubic(n):
    a2 = n ** 2
    return 3.0 * (a2[..., 0] * a2[..., 1] + a2[..., 1] * a2[..., 2] + a2[..., 2] * a2[..., 0])


def screen(direction):
    """The place of a direction on the page, and whether it faces the reader."""
    direction = np.asarray(direction, dtype=float)
    direction = direction / np.linalg.norm(direction)
    return np.array([direction @ RIGHT, direction @ UP]), direction @ VIEW > 0


def sphere(ax, energy):
    x = np.linspace(-1.0, 1.0, 400)
    X, Y = np.meshgrid(x, x)
    inside = X ** 2 + Y ** 2 < 1.0
    Z = np.sqrt(np.where(inside, 1.0 - X ** 2 - Y ** 2, 0.0))
    n = X[..., None] * RIGHT + Y[..., None] * UP + Z[..., None] * VIEW
    e = energy(n)
    rgba = matplotlib.colormaps[style.CMAP](0.12 + 0.83 * e / e[inside].max())
    rgba[..., 3] = inside
    ax.imshow(rgba, extent=(-1, 1, -1, 1), origin="lower", zorder=1)
    ax.add_patch(Circle((0, 0), 1.0, fill=False, ec=style.ink(), lw=0.9, zorder=3))
    ax.set_xlim(-1.7, 1.7)
    ax.set_ylim(-1.2, 1.7)
    ax.set_aspect("equal")
    ax.axis("off")


def axis(ax, direction, label):
    """The part of a crystal axis that sticks out of the sphere."""
    p, _ = screen(direction)
    unit = p / np.linalg.norm(p)
    ax.add_patch(FancyArrowPatch(p, 1.32 * unit, color=style.ink(), arrowstyle="-|>",
                                 mutation_scale=8, lw=1.0, shrinkA=0, shrinkB=0, zorder=4))
    ax.text(*(1.5 * unit), label, ha="center", va="center", fontsize=10)


def dot(ax, direction, color):
    p, front = screen(direction)
    assert front, direction
    ax.plot(*p, "o", ms=4, color=color, zorder=5)
    return p


def equator(ax, color, lw):
    phi = np.linspace(0, 2 * np.pi, 361)
    ring = np.stack([np.cos(phi), np.sin(phi), 0 * phi], axis=1)
    front = ring @ VIEW > 0
    xy = np.stack([ring @ RIGHT, ring @ UP], axis=1)
    xy[~front] = np.nan
    ax.plot(xy[:, 0], xy[:, 1], color=color, lw=lw, zorder=4)


def draw():
    fig, (a, b, c) = style.figure(3)
    xyz = (((1, 0, 0), "$x$"), ((0, 1, 0), "$y$"), ((0, 0, 1), "$z$"))

    sphere(a, lambda n: uniaxial(n, +1.0))
    for d, name in xyz:
        axis(a, d, name)
    equator(a, "black", 0.8)
    p = dot(a, (0, 0, 1), "white")
    a.text(p[0], p[1] - 0.12, "easy", color="white", ha="center", va="top", fontsize=9,
           zorder=6)
    a.text(0.0, -0.18, "hard", color="black", ha="center", fontsize=9, zorder=6)
    a.set_title(r"easy axis:  $E = K\sin^2\theta$,  $K > 0$", fontsize=10)

    sphere(b, lambda n: uniaxial(n, -1.0))
    for d, name in xyz:
        axis(b, d, name)
    equator(b, "white", 0.8)
    p = dot(b, (0, 0, 1), "black")
    b.text(p[0], p[1] - 0.12, "hard", color="black", ha="center", va="top", fontsize=9,
           zorder=6)
    b.text(0.0, -0.18, "easy", color="white", ha="center", fontsize=9, zorder=6)
    b.set_title(r"easy plane:  $E = K\sin^2\theta$,  $K < 0$", fontsize=10)

    sphere(c, cubic)
    for d, name in (((1, 0, 0), "[100]"), ((0, 1, 0), "[010]"), ((0, 0, 1), "[001]")):
        axis(c, d, name)
        dot(c, d, "white")
    p = dot(c, (0, 0, 1), "white")
    c.text(p[0], p[1] - 0.12, "easy", color="white", ha="center", va="top", fontsize=9,
           zorder=6)
    p = dot(c, (1, 1, 1), "black")
    c.text(p[0], p[1] - 0.1, "hard\n[111]", color="black", ha="center", va="top",
           fontsize=8, zorder=6)
    c.set_title(r"cubic:  $E = K_1(\alpha_1^2\alpha_2^2 + \alpha_2^2\alpha_3^2 + \alpha_3^2\alpha_1^2)$,"
                r"  $K_1 > 0$", fontsize=10)
    fig.tight_layout()
    return fig


style.main(draw)
