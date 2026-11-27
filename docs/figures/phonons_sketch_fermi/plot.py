"""Sketch: the pairs of states on the Fermi surface that a phonon joins.

A schematic, with no data.npz, for free electrons. Left: a cut through the
Fermi sphere. A phonon of wavevector q takes an electron from k to k + q, and
both states must be at the Fermi level. So k is on the Fermi sphere and also
on the same sphere moved by -q. In the cut these are two points, and in three
dimensions they are a ring. Right: the number of such pairs,

    sum_k delta(e_k - E_F) delta(e_{k+q} - E_F)  =  m^2 / (4 pi^2 hbar^4 q)   for q < 2 k_F,

and zero for q > 2 k_F, where the two spheres do not touch any more. The
curve is in units of its value at q = k_F.
"""
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch
import style

Q = 1.1                                  # the phonon wavevector, in units of k_F


def arrow(ax, start, end, color, lw=1.6):
    ax.add_patch(FancyArrowPatch(start, end, color=color, arrowstyle="-|>",
                                 mutation_scale=11, lw=lw, shrinkA=0, shrinkB=0,
                                 zorder=4))


def spheres(ax):
    ax.add_patch(Circle((0.0, 0.0), 1.0, color=style.color(0), alpha=0.15, lw=0))
    ax.add_patch(Circle((0.0, 0.0), 1.0, fill=False, ec=style.color(0), lw=1.5))
    ax.add_patch(Circle((-Q, 0.0), 1.0, fill=False, ec=style.ink2(), lw=1.0, ls="--"))
    height = np.sqrt(1.0 - 0.25 * Q ** 2)
    for sign in (-1.0, 1.0):
        k = np.array([-0.5 * Q, sign * height])
        arrow(ax, k, k + [Q, 0.0], style.color(1))
        ax.plot(*k, "o", color=style.ink(), ms=5, zorder=5)
        ax.plot(*(k + [Q, 0.0]), "o", mfc="none", mec=style.ink(), ms=6, zorder=5)
    ax.text(0.0, height - 0.08, r"$\mathbf{q}$", ha="center", va="top", fontsize=12,
            color=style.color(1))
    ax.text(-0.5 * Q - 0.08, height + 0.08, r"$\mathbf{k}$", ha="right", va="bottom",
            fontsize=11)
    ax.text(0.5 * Q + 0.08, height + 0.08, r"$\mathbf{k}+\mathbf{q}$", ha="left",
            va="bottom", fontsize=11)
    ax.text(0.2, -0.05, "occupied", ha="center", va="center", fontsize=9,
            color=style.color(0))
    ax.text(1.03, -0.75, "Fermi surface", ha="left", va="center", fontsize=9,
            color=style.color(0))
    ax.text(-Q - 0.2, -1.12, r"the same, moved by $-\mathbf{q}$", ha="center", va="top",
            fontsize=9, color=style.ink2())
    ax.set_xlim(-2.3, 2.0)
    ax.set_ylim(-1.45, 1.35)
    ax.set_aspect("equal")
    ax.axis("off")


def pairs(ax):
    q = np.linspace(0.12, 2.0, 300)
    ax.plot(q, 1.0 / q, color=style.color(1))
    ax.plot([2.0, 2.0], [0.5, 0.0], color=style.color(1), ls=":")
    ax.plot([2.0, 3.0], [0.0, 0.0], color=style.color(1))
    ax.plot([Q], [1.0 / Q], "o", color=style.ink(), zorder=4)
    ax.annotate("the left panel", (Q, 1.0 / Q), (1.25, 2.0), fontsize=9, ha="left",
                arrowprops=dict(arrowstyle="-", color=style.ink(), lw=0.6))
    ax.text(2.06, 0.6, "$q = 2k_F$:\nno pairs beyond", ha="left", va="bottom", fontsize=9)
    ax.set_xlim(0.0, 3.0)
    ax.set_ylim(-0.15, 5.0)
    ax.set_xlabel(r"phonon wavevector $q/k_F$")
    ax.set_ylabel(r"number of pairs, in units of its value at $k_F$")


def draw():
    fig, (a, b) = style.figure(2, gridspec_kw={"width_ratios": [1.25, 1.0]})
    spheres(a)
    pairs(b)
    fig.tight_layout()
    return fig


style.main(draw)
