"""Sketch: a spin wave on a chain, and its dispersion in a Heisenberg model.

A schematic, with no data.npz. Left: every moment is tipped by the same small
angle from the magnetization, and its tip is on a circle. The place on the
circle is shifted by q a from one atom to the next, here 45 degrees, so the
wave repeats after eight atoms. Right: the chain H = -J sum_n e_n . e_(n+1)
with unit vectors e_n and a moment M per atom (in Bohr magnetons) has spin
waves of energy (4 J / M) (1 - cos q a).
"""
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch
import style

NATOMS = 9
QA = 2 * np.pi / 8           # the phase step between neighbours
R, H, FLAT = 0.33, 1.15, 0.36    # cone radius, cone height, how flat the circle looks


def arrow(ax, start, end, color, lw=1.5, scale=9):
    ax.add_patch(FancyArrowPatch(start, end, color=color, arrowstyle="-|>",
                                 mutation_scale=scale, lw=lw, shrinkA=0, shrinkB=0,
                                 zorder=4))


def chain(ax):
    n = np.arange(NATOMS)
    phase = QA * n
    # from the side: the circle of each tip is seen as an ellipse
    for x, phi in zip(n, phase):
        ax.add_patch(Circle((x, 0.0), 0.07, color=style.ink2(), zorder=3))
        ax.plot([x, x], [0.0, H + 0.35], color=style.ink2(), lw=0.7, ls=":", zorder=1)
        ax.add_patch(Ellipse((x, H), 2 * R, 2 * R * FLAT, fill=False, ec=style.ink2(),
                             lw=0.9, zorder=2))
        arrow(ax, (x, 0.0), (x + R * np.cos(phi), H + FLAT * R * np.sin(phi)),
              style.color(0))
    s = np.linspace(0, NATOMS - 1, 400)
    ax.plot(s + R * np.cos(QA * s), H + FLAT * R * np.sin(QA * s), color=style.color(1),
            lw=1.0, ls="--", zorder=3)
    ax.text(-0.45, H + 0.62, "from the side: each moment is tipped away from the magnetization",
            ha="left", va="bottom", fontsize=9)
    # from above: the transverse part of each moment
    y0 = -1.15
    for x, phi in zip(n, phase):
        ax.add_patch(Circle((x, y0), R, fill=False, ec=style.ink2(), lw=0.9, zorder=2))
        arrow(ax, (x, y0), (x + R * np.cos(phi), y0 + R * np.sin(phi)), style.color(0),
              lw=1.3, scale=7)
    ax.text(-0.45, y0 + 0.5, "from above: the transverse part turns by $qa$ from atom to atom",
            ha="left", va="bottom", fontsize=9)
    ax.annotate("", xy=(0.0, y0 - 0.58), xytext=(8.0, y0 - 0.58),
                arrowprops=dict(arrowstyle="|-|", color=style.ink(), lw=0.9,
                                mutation_scale=3, shrinkA=0, shrinkB=0))
    ax.text(4.0, y0 - 0.68, r"one wavelength, $2\pi/q$", ha="center", va="top", fontsize=9)
    ax.set_xlim(-0.6, NATOMS - 0.4)
    ax.set_ylim(-2.35, 2.2)
    ax.set_aspect("equal")
    ax.axis("off")


def dispersion(ax):
    q = np.linspace(0.0, np.pi, 300)
    ax.plot(q, 1 - np.cos(q), color=style.color(0), label=r"$1 - \cos qa$")
    small = q[q < 1.9]
    ax.plot(small, 0.5 * small ** 2, **style.reference(), label=r"$(qa)^2/2$, the stiffness")
    ax.set_xticks([0, np.pi / 2, np.pi], ["0", r"$\pi/2$", r"$\pi$"])
    ax.set_xlim(0, np.pi)
    ax.set_ylim(0, 2.1)
    ax.set_xlabel(r"$qa$ (phase step between neighbours)")
    ax.set_ylabel(r"$\hbar\omega(q)$, in units of $4J/M$")
    ax.legend(loc="upper left")


def draw():
    fig, (a, b) = style.figure(2, gridspec_kw={"width_ratios": [1.7, 1.0]})
    chain(a)
    dispersion(b)
    fig.tight_layout()
    return fig


style.main(draw)
