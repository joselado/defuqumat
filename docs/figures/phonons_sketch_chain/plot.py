"""Sketch: the two branches of a chain with two atoms per cell.

A schematic, with no data.npz. The chain has masses M1 and M2 in turn, joined
by equal springs K, with the period a. Its frequencies are

    omega^2 = K (1/M1 + 1/M2) -/+ K sqrt((1/M1 + 1/M2)^2 - 4 sin^2(q a / 2) / (M1 M2)).

The solid lines are M2 = 2.78 M1, the ratio of the masses of As and Al. The
dashed lines are two equal masses with the same reduced mass. Right: the two
modes at q -> 0. In the acoustic one the atoms move together. In the optical
one they move against each other, with M1 u1 + M2 u2 = 0.
"""
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch
import style

RATIO = 74.92 / 26.98                    # M2 / M1


def branches(q, m1, m2):
    """The acoustic and the optical frequency, with K = 1."""
    s = 1.0 / m1 + 1.0 / m2
    root = np.sqrt(s ** 2 - 4.0 * np.sin(0.5 * q) ** 2 / (m1 * m2))
    return np.sqrt(s - root), np.sqrt(s + root)


def dispersion(ax):
    q = np.linspace(0.0, np.pi, 300)
    m1, m2 = 1.0, RATIO
    top = np.sqrt(2.0 * (1.0 / m1 + 1.0 / m2))          # the optical mode at q = 0
    acoustic, optical = branches(q, m1, m2)
    ax.plot(q / np.pi, acoustic / top, color=style.color(0), label="acoustic")
    ax.plot(q / np.pi, optical / top, color=style.color(1), label="optical")
    reduced = 2.0 * m1 * m2 / (m1 + m2)                 # two equal masses, same top
    for branch in branches(q, reduced, reduced):
        ax.plot(q / np.pi, branch / top, **style.reference())
    ax.plot([], [], **style.reference(), label="two equal masses")
    ax.text(0.47, 0.2, "slope: the speed of sound", ha="left", va="top",
            fontsize=9, color=style.color(0))
    ax.annotate("", xy=(1.03, acoustic[-1] / top), xytext=(1.03, optical[-1] / top),
                annotation_clip=False,
                arrowprops=dict(arrowstyle="<->", color=style.ink(), lw=0.9,
                                shrinkA=0, shrinkB=0))
    ax.text(1.05, 0.5 * (acoustic[-1] + optical[-1]) / top, "gap", ha="left", va="center",
            fontsize=9)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.12)
    ax.set_xlabel(r"wavevector $q$, in $\pi/a$")
    ax.set_ylabel(r"$\omega(q)\,/\,\omega_{\rm optical}(0)$")
    ax.legend(loc=(0.03, 0.5))


def arrow(ax, start, end, color):
    ax.add_patch(FancyArrowPatch(start, end, color=color, arrowstyle="-|>",
                                 mutation_scale=10, lw=1.6, shrinkA=0, shrinkB=0,
                                 zorder=4))


def mode(ax, y, u_light, u_heavy, color, title, note):
    for k in range(6):
        light = k % 2 == 0
        ax.add_patch(Circle((k, y), 0.14 if light else 0.23, color=style.ink2(), zorder=2))
        u = u_light if light else u_heavy
        arrow(ax, (k - 0.5 * u, y + 0.42), (k + 0.5 * u, y + 0.42), color)
    ax.plot([0, 5], [y, y], color=style.ink2(), lw=0.8, zorder=1)
    ax.text(-0.3, y + 0.75, title, ha="left", va="bottom", fontsize=10, color=color)
    ax.text(2.5, y - 0.42, note, ha="center", va="top", fontsize=9)


def modes(ax):
    mode(ax, 2.0, 0.55, 0.55, style.color(0), r"acoustic, $q \to 0$",
         r"all atoms together: $\omega \to 0$")
    heavy = 0.26
    mode(ax, -0.6, RATIO * heavy, -heavy, style.color(1), r"optical, $q \to 0$",
         r"against each other: $M_1u_1 + M_2u_2 = 0$")
    ax.set_xlim(-0.7, 5.7)
    ax.set_ylim(-1.7, 3.4)
    ax.set_aspect("equal")
    ax.axis("off")


def draw():
    fig, (a, b) = style.figure(2)
    dispersion(a)
    modes(b)
    fig.tight_layout()
    return fig


style.main(draw)
