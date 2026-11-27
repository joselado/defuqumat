"""Sketch: the velocity and the mass as the slope and the curvature of a band, and the valleys of silicon.

A schematic, with no data.npz. The left and the middle panel are the band of a
chain with first-neighbour hopping, E(k) = -2 t cos(k a), in units with
hbar = 1. The right panel is the plane k_z = 0 of the fcc Brillouin zone with
the conduction valleys of silicon, drawn with the two masses of the page:
a surface of constant energy has half axes in the ratio sqrt(m_l / m_t).
"""
import numpy as np
from matplotlib.patches import Ellipse, Polygon
import style

M_L, M_T = 0.952, 0.190          # the masses of the page, in m_e
K0 = 0.843                       # the minimum, in units of 2 pi / a
LONG = 0.14                      # half axis along Gamma-X, in units of 2 pi / a


def band(ax):
    k = np.linspace(-1.0, 1.0, 401)                    # in units of pi / a
    ax.plot(k, -2.0 * np.cos(np.pi * k), color=style.color(0), label=r"$-2t\cos ka$")
    near = np.linspace(-0.42, 0.42, 50)
    ax.plot(near, -2.0 + (np.pi * near) ** 2, **style.reference(),
            label="parabolas of the two edges")
    for centre in (-1.0, 1.0):
        ax.plot(centre + near, 2.0 - (np.pi * near) ** 2, **style.reference())
    ax.text(0.0, -1.45, "bottom:\n$m^* > 0$", ha="center", va="bottom", fontsize=8)
    ax.text(0.97, 2.35, "top:\n$m^* < 0$", ha="right", va="bottom", fontsize=8)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-2.3, 3.4)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1], [r"$-\pi/a$", "", "0", "", r"$\pi/a$"])
    ax.set_xlabel(r"$k$")
    ax.set_ylabel(r"$E(k)/t$")
    ax.legend(loc="upper center", fontsize=8)


def derivatives(ax):
    k = np.linspace(-1.0, 1.0, 401)
    ax.plot(k, np.sin(np.pi * k), color=style.color(1),
            label=r"velocity $v/(2ta)$, the slope")
    ax.plot(k, np.cos(np.pi * k), color=style.color(2),
            label=r"$1/m^*$ in units of $2ta^2$, the curvature")
    style.zero_line(ax)
    for edge in (-0.5, 0.5):
        ax.axvline(edge, color=style.ink2(), lw=0.8, ls=":")
    ax.text(0.5, 1.18, r"$1/m^* = 0$", ha="center", va="center", fontsize=8)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1.15, 2.1)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1], [r"$-\pi/a$", "", "0", "", r"$\pi/a$"])
    ax.set_xlabel(r"$k$")
    ax.legend(loc="upper center", fontsize=8)


def valleys(ax):
    octagon = [(1, 0.5), (0.5, 1), (-0.5, 1), (-1, 0.5), (-1, -0.5), (-0.5, -1), (0.5, -1),
               (1, -0.5)]
    ax.add_patch(Polygon(octagon, closed=True, fill=False, ec=style.ink(), lw=1.2))
    short = LONG * np.sqrt(M_T / M_L)
    for centre, width, height in (((K0, 0), 2 * LONG, 2 * short), ((-K0, 0), 2 * LONG, 2 * short),
                                  ((0, K0), 2 * short, 2 * LONG), ((0, -K0), 2 * short, 2 * LONG)):
        ax.add_patch(Ellipse(centre, width, height, fc=style.color(1), ec=style.ink(), lw=0.6))
    ax.add_patch(Ellipse((0, 0), 2 * short, 2 * short, fc="none", ec=style.color(1), lw=1.4,
                         ls="--"))
    ax.plot([0, 1], [0, 0], color=style.ink2(), lw=0.8, ls=":")
    ax.plot(0, 0, "o", color=style.ink(), ms=3)
    ax.plot(1, 0, "o", color=style.ink(), ms=3)
    ax.text(-0.07, 0.07, r"$\Gamma$", ha="right", va="bottom", fontsize=10)
    ax.text(1.05, 0.0, "X", ha="left", va="center", fontsize=10)
    ax.annotate(r"$m_l$ along $\Gamma$-X", (K0, short), (0.42, 0.42), fontsize=8, ha="center",
                arrowprops=dict(arrowstyle="-", color=style.ink2(), lw=0.8))
    ax.annotate("two more valleys on\n$k_z$, seen from the end", (0.02, -0.07), (-0.30, -0.36),
                fontsize=8, ha="center", va="top",
                arrowprops=dict(arrowstyle="-", color=style.ink2(), lw=0.8))
    ax.text(0.0, 1.12, r"plane $k_z = 0$, in units of $2\pi/a$", ha="center", va="bottom",
            fontsize=9)
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.25, 1.35)
    ax.set_aspect("equal")
    ax.axis("off")


def draw():
    fig, (a, b, c) = style.figure(3, gridspec_kw={"width_ratios": [1.0, 1.0, 0.95]})
    band(a)
    derivatives(b)
    valleys(c)
    fig.tight_layout()
    return fig


style.main(draw)
