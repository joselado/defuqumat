"""Sketch: the second-order shift of two d levels, for two directions of the moment.

A schematic, with no data.npz. The model is two orbitals of the same spin,
an occupied d_xy and an empty d_(x2-y2), a gap Delta apart. The coupling
xi L.S joins them through L_z only. With L_z = -i d/dphi on the real
functions sin(2 phi) (xy) and cos(2 phi) (x2-y2), L_z |xy> = -2i |x2-y2>, so
<x2-y2| L_z |xy> = -2i and <xy| L_z |x2-y2> = +2i. The spin along the moment
gives a factor 1/2. So the 2x2 Hamiltonian in the basis (xy, x2-y2) is
[[0, i xi cos(theta)], [-i xi cos(theta), Delta]], with theta the angle of
the moment from z. The right panel is its lowest eigenvalue, which does not
depend on the sign of the matrix element.
"""
import numpy as np
from matplotlib.patches import FancyArrowPatch
import style

XI = 0.30            # the coupling, in units of the gap Delta (large, to be visible)


def lowest(theta):
    """The lowest eigenvalue of the two-level model, in units of Delta."""
    return 0.5 - np.sqrt(0.25 + (XI * np.cos(theta)) ** 2)


def levels(ax, theta, title, note):
    shift = -lowest(theta)                       # positive, how far the levels move
    for x0, x1, down, up, ls in ((0.0, 1.0, 0.0, 1.0, "-"), (1.9, 2.9, -shift, 1.0 + shift, "-")):
        ax.plot([x0, x1], [down, down], color=style.color(0), lw=2.2, ls=ls)
        ax.plot([x0, x1], [up, up], color=style.color(1), lw=2.2, ls=ls)
    if shift > 1e-6:
        for y in (0.0, 1.0):
            ax.plot([1.9, 2.9], [y, y], color=style.ink2(), lw=0.8, ls=":")
    for y0, y1 in ((0.0, -shift), (1.0, 1.0 + shift)):
        ax.plot([1.0, 1.9], [y0, y1], color=style.ink2(), lw=0.8, ls="--")
    ax.plot([0.5], [0.0], "o", color=style.color(0), ms=7, mec=style.ink(), mew=0.6)
    ax.plot([2.4], [-shift], "o", color=style.color(0), ms=7, mec=style.ink(), mew=0.6)
    ax.text(-0.08, 0.0, r"$d_{xy}$", ha="right", va="center", fontsize=10)
    ax.text(-0.08, 1.0, r"$d_{x^2-y^2}$", ha="right", va="center", fontsize=10)
    ax.text(0.5, 1.12, "empty", ha="center", va="bottom", fontsize=8, color=style.ink2())
    ax.text(0.5, -0.12, "occupied", ha="center", va="top", fontsize=8, color=style.ink2())
    ax.annotate("", xy=(0.5, 0.96), xytext=(0.5, 0.06),
                arrowprops=dict(arrowstyle="<->", color=style.ink2(), lw=0.8))
    ax.text(0.58, 0.5, r"$\Delta$", ha="left", va="center", fontsize=10)
    ax.text(0.5, -0.47, "no coupling", ha="center", va="top", fontsize=8)
    ax.text(2.4, -0.47, "with spin-orbit\ncoupling", ha="center", va="top", fontsize=8)
    if shift > 1e-6:
        ax.add_patch(FancyArrowPatch((3.05, 0.0), (3.05, -shift), color=style.ink(),
                                     arrowstyle="-|>", mutation_scale=7, lw=1.0,
                                     shrinkA=0, shrinkB=0))
        ax.text(3.13, -0.5 * shift, r"$\approx -\xi^2/\Delta$", ha="left", va="center", fontsize=10)
    ax.text(1.45, 1.52, note, ha="center", va="bottom", fontsize=9)
    ax.set_title(title, fontsize=10)
    ax.set_xlim(-1.0, 4.1)
    ax.set_ylim(-0.95, 1.85)
    ax.axis("off")


def angle(ax):
    theta = np.linspace(0.0, 0.5 * np.pi, 200)
    degrees = np.degrees(theta)
    ax.plot(degrees, lowest(theta) - lowest(0.0), color=style.color(0),
            label="the two-level model")
    ax.plot(degrees, XI ** 2 * np.sin(theta) ** 2, **style.reference(),
            label=r"$K\sin^2\theta$ with $K = \xi^2/\Delta$")
    ax.set_xticks([0, 30, 60, 90])
    ax.set_xlim(0, 90)
    ax.set_xlabel(r"angle $\theta$ of the moment from $z$ (degrees)")
    ax.set_ylabel(r"$E(\theta) - E(0)$, in units of $\Delta$")
    ax.legend(loc="upper left")


def draw():
    fig, (a, b, c) = style.figure(3, gridspec_kw={"width_ratios": [1.0, 1.0, 0.95]})
    levels(a, 0.0, r"moment along $z$",
           r"$\langle d_{x^2-y^2}|\,L_z\,|d_{xy}\rangle = -2i$: the levels repel")
    levels(b, 0.5 * np.pi, r"moment along $x$",
           r"$\langle d_{x^2-y^2}|\,L_x\,|d_{xy}\rangle = 0$: no shift")
    angle(c)
    fig.tight_layout()
    return fig


style.main(draw)
