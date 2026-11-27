"""Sketch: holding two moments at an angle, with a penalty or with a field.

A schematic, with no data.npz. The left panel has the directions of the iron
pair of the page at 90 degrees, in spin space with the rotation axis z toward
the reader: the moments are along +x and +y, and the fields that hold them are
along -y and -x (0.0296 Ry each in that run). The energy of a field is
-m.B, so each field pulls its moment away from the other one. The middle
panel is a model of two unit moments with the exchange energy -J cos(theta),
held at 90 degrees by the penalty lambda |m_2 - m_fix|^2 on the second moment,
with the first moment fixed: the minimum is at
tan(theta) = 2 lambda / J. The right panel uses the six lines that the snippet
of the page prints, the energy and the slope dE/dphi of each step.
"""
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch
import style

# the output of get_relaxed_sublattice_angle on the page: phi (degrees), E (Ry), dE/dphi
STEPS = np.array([[0.000, -111.14449269, 0.063191],
                  [-20.000, -111.16566032, 0.058696],
                  [-60.000, -111.18319732, 0.020593],
                  [-81.618, -111.18425210, 0.005330],
                  [-89.168, -111.18431784, 0.000523],
                  [-89.988, -111.18431844, 0.000009]])


def arrow(ax, start, end, color, lw=2.0, scale=12, **kwargs):
    ax.add_patch(FancyArrowPatch(start, end, color=color, arrowstyle="-|>",
                                 mutation_scale=scale, lw=lw, shrinkA=0, shrinkB=0,
                                 zorder=4, **kwargs))


def pair(ax):
    moment, field = style.color(0), style.color(1)
    one, two = np.array([-1.0, 0.0]), np.array([1.3, 0.0])
    for site in (one, two):
        ax.add_patch(Circle(site, 0.08, color=style.ink2(), zorder=5))
    arrow(ax, one, one + [1.0, 0.0], moment)                # m_1 along +x
    arrow(ax, two, two + [0.0, 1.0], moment)                # m_2 along +y
    arrow(ax, one, one + [0.0, -0.7], field, lw=1.5)        # B_1 along -y
    arrow(ax, two, two + [-0.7, 0.0], field, lw=1.5)        # B_2 along -x
    ax.text(one[0] + 0.5, 0.12, r"$\mathbf{m}_1$", ha="center", va="bottom",
            fontsize=11, color=moment)
    ax.text(two[0] + 0.12, 0.6, r"$\mathbf{m}_2$", ha="left", va="center", fontsize=11,
            color=moment)
    ax.text(one[0] + 0.12, -0.45, r"$\mathbf{B}_1$", ha="left", va="center",
            fontsize=11, color=field)
    ax.text(two[0] - 0.4, -0.10, r"$\mathbf{B}_2$", ha="center", va="top", fontsize=11,
            color=field)
    # the exchange would turn m_2 onto m_1: clockwise, phi < 0
    arrow(ax, two + [0.25, 1.0], two + [0.95, 0.42], style.ink(), lw=1.0, scale=8,
          connectionstyle="arc3,rad=-0.3", ls="--")
    ax.text(two[0] + 1.0, 0.95, "exchange", ha="center", va="bottom", fontsize=9)
    origin = np.array([-1.9, 1.05])
    arrow(ax, origin, origin + [0.5, 0.0], style.ink(), lw=0.9, scale=6)
    arrow(ax, origin, origin + [0.0, 0.5], style.ink(), lw=0.9, scale=6)
    ax.add_patch(Circle(origin, 0.06, fc="none", ec=style.ink(), lw=1.0, zorder=4))
    ax.add_patch(Circle(origin, 0.02, color=style.ink(), zorder=4))
    ax.text(origin[0] + 0.56, origin[1], "$x$", ha="left", va="center", fontsize=9)
    ax.text(origin[0], origin[1] + 0.56, "$y$", ha="center", va="bottom", fontsize=9)
    ax.text(origin[0] - 0.12, origin[1] - 0.10, "$z$", ha="right", va="top", fontsize=9)
    ax.text(0.25, -1.25, r"$dE/d\phi = \hat{\mathbf{n}}\cdot(\mathbf{m}_2\times"
            r"\mathbf{B}_2)$", ha="center", va="top", fontsize=11)
    ax.set_title("the fields that hold 90 degrees", fontsize=10)
    ax.set_xlim(-2.3, 2.9)
    ax.set_ylim(-1.8, 1.9)
    ax.set_aspect("equal")
    ax.axis("off")


def penalty(ax):
    gain = np.logspace(-0.5, 1.5, 200)                      # lambda / J
    ax.plot(gain, 90.0 - np.degrees(np.arctan(2.0 * gain)), color=style.color(2),
            label="a penalty")
    ax.plot(gain, 0.0 * gain, color=style.color(1), label="a field, adjusted")
    ax.set_xscale("log")
    ax.set_xlim(gain[0], gain[-1])
    ax.set_ylim(-3.0, 60.0)
    ax.set_xlabel(r"weight of the penalty, $\lambda / J$")
    ax.set_ylabel("angle missed (degrees)")
    ax.set_title("how far from the target", fontsize=10)
    ax.legend(loc="upper right")


def steps(ax):
    phi, energy, slope = STEPS[:, 0], 1e3 * (STEPS[:, 1] - STEPS[0, 1]), STEPS[:, 2]
    for p, e, s in zip(phi, energy, slope):
        half = 7.0                                          # degrees
        rise = 1e3 * s * np.radians(half)                   # mRy over that half width
        ax.plot([p - half, p + half], [e - rise, e + rise], color=style.color(1), lw=1.4)
    ax.plot(phi, energy, "o", color=style.color(0), ms=6, mec=style.ink(), mew=0.8,
            zorder=4)
    ax.set_xlim(-100.0, 10.0)
    ax.set_xticks([-90, -60, -30, 0])
    ax.set_xlabel(r"turn $\phi$ of atom 2 (degrees)")
    ax.set_ylabel(r"$E(\phi) - E(0)$ (mRy)")
    ax.set_title("the six steps, each with its slope", fontsize=10)


def draw():
    fig, (a, b, c) = style.figure(3, gridspec_kw={"width_ratios": [1.05, 0.9, 1.0]})
    pair(a)
    penalty(b)
    steps(c)
    fig.tight_layout()
    return fig


style.main(draw)
