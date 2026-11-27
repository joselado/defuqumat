"""Sketch: the three elastic constants of a cubic crystal, and the internal relaxation.

A schematic, with no data.npz. Left: a pull along x with the other lengths
held. The crystal pulls back along x with a stress -C11 eps and across with
-C12 eps. Middle: a shear eps_xy = eps_yx is a stretch along one diagonal and a
compression along the other, and the crystal answers with -2 C44 eps_xy.
The sign is the page's and the code's, sigma = -(1/Omega) dE/d eps
(stress.md, the stress equation), so a positive sigma is a pressure and a
negative one a tension: the arrows point back against the strain, and the
labels carry the minus sign of a stress that pulls back.
Right: a planar model with two atoms per cell, an atom B with three bonds of
length d to atoms A, one of them along the pull. The bonds are three equal
springs. With clamped ions B follows the strain, and the bond along the pull
is stretched by eps d and the other two by eps d / 4. Relaxed, B moves by
u = eps d / 2 along the pull (to first order in eps), and the three bonds are
stretched by eps d / 2 each.
"""
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon
import style

SQUARE = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
EPS = 0.3                                # the strain of the planar model
NEIGHBOURS = np.array([[0.0, 1.0], [-np.sqrt(0.75), -0.5], [np.sqrt(0.75), -0.5]])


def arrow(ax, start, end, color, lw=1.6, scale=11):
    ax.add_patch(FancyArrowPatch(start, end, color=color, arrowstyle="-|>",
                                 mutation_scale=scale, lw=lw, shrinkA=0, shrinkB=0,
                                 zorder=4))


def cell(ax, strain):
    deform = np.eye(2) + np.asarray(strain)
    ax.add_patch(Polygon(SQUARE, closed=True, fill=False, ls="--", lw=0.9,
                         ec=style.ink2()))
    ax.add_patch(Polygon(SQUARE @ deform.T, closed=True, fill=False, lw=1.5,
                         ec=style.color(0)))
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.45, 1.2)
    ax.set_aspect("equal")
    ax.axis("off")


def pull(ax):
    cell(ax, [[0.3, 0.0], [0.0, 0.0]])
    for sign in (-1.0, 1.0):
        arrow(ax, (sign * 1.2, 0.0), (sign * 0.72, 0.0), style.color(1))
        arrow(ax, (0.0, sign * 0.9), (0.0, sign * 0.6), style.color(2))
    ax.text(1.22, 0.1, r"$-C_{11}\epsilon$", ha="right", va="bottom", fontsize=11,
            color=style.color(1))
    ax.text(0.07, 0.72, r"$-C_{12}\epsilon$", ha="left", va="center", fontsize=11,
            color=style.color(2))
    ax.text(0.0, 1.18, r"a pull $\epsilon_{xx} = \epsilon$", ha="center", va="top",
            fontsize=10)
    ax.text(0.0, -1.0, "the crystal pulls back along $x$,\nand also across",
            ha="center", va="top", fontsize=9)


def shear(ax):
    g = 0.2
    cell(ax, [[0.0, g], [g, 0.0]])
    diagonal = np.array([1.0, 1.0]) / np.sqrt(2.0)
    across = np.array([1.0, -1.0]) / np.sqrt(2.0)
    long_corner, short_corner = 0.5 * np.sqrt(2.0) * (1 + g), 0.5 * np.sqrt(2.0) * (1 - g)
    for sign in (-1.0, 1.0):
        arrow(ax, sign * (long_corner + 0.5) * diagonal,
              sign * (long_corner + 0.06) * diagonal, style.color(1))
        arrow(ax, sign * (short_corner + 0.06) * across,
              sign * (short_corner + 0.5) * across, style.color(1))
    ax.text(0.0, 1.18, r"a shear $\epsilon_{xy} = \epsilon_{yx}$", ha="center", va="top",
            fontsize=10)
    ax.text(0.0, -1.0, "the crystal answers\n" r"with $-2C_{44}\,\epsilon_{xy}$",
            ha="center", va="top", fontsize=9)


def bonds(ax, origin, shift, title, note):
    """Atom B and its three neighbours under a pull along y, B moved by shift."""
    origin = np.asarray(origin)
    strained = NEIGHBOURS * np.array([1.0, 1.0 + EPS])
    b = np.array([0.0, shift])
    for k, site in enumerate(strained):
        ax.plot(*zip(origin + NEIGHBOURS[k], origin), color=style.ink2(), lw=0.8, ls=":")
        ax.plot(*zip(origin + site, origin + b),
                color=style.color(1) if (k == 0 and shift == 0.0) else style.ink(),
                lw=2.4 if (k == 0 and shift == 0.0) else 1.6, zorder=2)
        ax.plot(*(origin + site), "o", color=style.color(0), ms=9, zorder=3)
    ax.plot(*origin, "o", mfc="none", mec=style.ink2(), ms=9, zorder=3)
    ax.plot(*(origin + b), "o", color=style.color(2), ms=9, zorder=4)
    if shift:
        arrow(ax, origin + [0.28, 0.0], origin + [0.28, shift], style.color(2), lw=1.3,
              scale=8)
        ax.text(origin[0] + 0.36, origin[1] + 0.5 * shift, "$u$", ha="left", va="center",
                fontsize=11, color=style.color(2))
    ax.text(origin[0], 1.75, title, ha="center", va="bottom", fontsize=10)
    ax.text(origin[0], -1.0, note, ha="center", va="top", fontsize=9)


def relaxation(ax):
    bonds(ax, (-1.35, 0.0), 0.0, "clamped ions",
          "the bond along the pull\ntakes most of the strain")
    bonds(ax, (1.35, 0.0), 0.5 * EPS, "relaxed",
          "the atom moves, and the\nthree bonds share the strain")
    for sign in (-1.0, 1.0):
        arrow(ax, (0.0, sign * 0.25), (0.0, sign * 0.95), style.ink2(), lw=1.2, scale=9)
    ax.text(0.0, 0.0, "pull", ha="center", va="center", fontsize=9, color=style.ink2())
    ax.set_xlim(-2.6, 2.6)
    ax.set_ylim(-1.75, 2.15)
    ax.set_aspect("equal")
    ax.axis("off")


def draw():
    fig, (a, b, c) = style.figure(3, gridspec_kw={"width_ratios": [1.0, 1.0, 1.55]})
    pull(a)
    shear(b)
    relaxation(c)
    fig.tight_layout()
    return fig


style.main(draw)
