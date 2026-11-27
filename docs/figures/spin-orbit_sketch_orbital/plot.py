"""Sketch: the orbital moment of an atom, quenched and not, and of a crystal.

A schematic, with no data.npz. The first two panels show |psi|^2 in the xy
plane for two p states, psi = x f(r) and psi = (x + i y) f(r) with f a
Gaussian. The first is a standing wave and carries no current, so <L_z> = 0.
The second has <L_z> = +1, and its probability current turns counter-clockwise.
The electron has a negative charge, so its magnetic moment is -mu_B L_z, along
-z. The third panel shows a crystal as cells with a circulating current each,
and the current that is left along the edge.
"""
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
import style

X, Y = np.meshgrid(np.linspace(-2.6, 2.6, 201), np.linspace(-2.6, 2.6, 201))
RADIAL = np.exp(-(X**2 + Y**2))            # f(r)^2
LEVELS = [0.12, 0.3, 0.5, 0.75]              # of the largest value 1/e


def turning(ax, centre, radius, start, end, color, lw=1.4, scale=10):
    """An arc from the angle start to the angle end (degrees), with a head at the end."""
    t = np.deg2rad(np.linspace(start, end, 60))
    ax.plot(centre[0] + radius * np.cos(t), centre[1] + radius * np.sin(t), color=color,
            lw=lw, zorder=4)
    tip = centre + radius * np.array([np.cos(t[-1]), np.sin(t[-1])])
    back = centre + radius * np.array([np.cos(t[-4]), np.sin(t[-4])])
    ax.add_patch(FancyArrowPatch(back, tip, color=color, arrowstyle="-|>",
                                 mutation_scale=scale, lw=lw, shrinkA=0, shrinkB=0,
                                 zorder=5))


def cloud(ax, density, title, lines):
    ax.contourf(X, Y, density * np.e, levels=LEVELS + [1.01], colors=[style.color(0)],
                alpha=0.25)
    ax.add_patch(Circle((0, 0), 0.07, color=style.ink2(), zorder=4))
    ax.set_title(title, fontsize=10)
    for n, line in enumerate(lines):
        ax.text(0.0, -2.95 - 0.5 * n, line, ha="center", va="top", fontsize=9)
    ax.set_xlim(-3.0, 3.0)
    ax.set_ylim(-4.6, 2.9)
    ax.set_aspect("equal")
    ax.axis("off")


def quenched(ax):
    cloud(ax, X**2 * RADIAL, r"a real orbital, $p_x$",
          ["a standing wave, no current", r"$\langle L_z\rangle = 0$: quenched"])


def circulating(ax):
    cloud(ax, 0.5 * (X**2 + Y**2) * RADIAL, r"$p_x + i\,p_y$",
          [r"the electron turns: $\langle L_z\rangle = +1$",
           r"its moment is $-\mu_B L_z$, along $-z$"])
    turning(ax, np.zeros(2), 1.9, 20, 160, style.ink())
    turning(ax, np.zeros(2), 1.9, 200, 340, style.ink())


def crystal(ax):
    n = 4
    for i in range(n):
        for j in range(n):
            ax.add_patch(Rectangle((i, j), 1, 1, fill=False, ec=style.ink2(), lw=0.6,
                                   ls=":"))
            turning(ax, np.array([i + 0.5, j + 0.5]), 0.30, 30, 330, style.color(0),
                    lw=1.1, scale=7)
    pad = 0.16
    corners = [(-pad, -pad), (n + pad, -pad), (n + pad, n + pad), (-pad, n + pad),
               (-pad, -pad)]
    for a, b in zip(corners[:-1], corners[1:]):
        ax.add_patch(FancyArrowPatch(a, b, color=style.color(1), arrowstyle="-|>",
                                     mutation_scale=10, lw=1.5, shrinkA=0, shrinkB=2,
                                     zorder=4))
    ax.set_title("a crystal", fontsize=10)
    ax.text(0.5 * n, -0.55, "a current inside each cell (blue)", ha="center", va="top",
            fontsize=9)
    ax.text(0.5 * n, -1.05, "and a current along the edge (orange)", ha="center",
            va="top", fontsize=9)
    ax.text(0.5 * n, -1.55, "only their sum is a property of the bulk", ha="center",
            va="top", fontsize=9)
    ax.set_xlim(-0.9, n + 0.9)
    ax.set_ylim(-2.3, n + 0.6)
    ax.set_aspect("equal")
    ax.axis("off")


def draw():
    fig, (a, b, c) = style.figure(3, gridspec_kw={"width_ratios": [0.9, 0.9, 1.2]})
    quenched(a)
    circulating(b)
    crystal(c)
    fig.tight_layout()
    return fig


style.main(draw)
