"""Sketch: a slow envelope over eight unit cells, its vectors Q, and the folded states.

A schematic, with no data.npz. The long cell is eight unit cells along a_1, as
in the first calculations of the page. Its reciprocal lattice vectors inside
the Brillouin zone of the unit cell are Q = m b_1 / 8. The right panel is a
band -2t cos(ka) of the unit cell, with the eight points k + Q that fold onto
one k-point of the long cell.
"""
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
import style

N = 8                           # unit cells in the long cell
K0 = 0.035                      # a k-point of the long cell, in units of 2 pi / a


def arrow(ax, start, end, color, lw=1.6, scale=9):
    ax.add_patch(FancyArrowPatch(start, end, color=color, arrowstyle="-|>",
                                 mutation_scale=scale, lw=lw, shrinkA=0, shrinkB=0,
                                 zorder=4))


def real_space(ax):
    x = np.linspace(0, N, 801)
    envelope = np.cos(2 * np.pi * x / N)
    centres = np.arange(N) + 0.5
    for edge in range(N + 1):
        ax.plot([edge, edge], [1.15, 3.25], color=style.ink2(), lw=0.6, ls=":")
    ax.plot(x, 2.2 + 0.85 * envelope, color=style.ink(), lw=1.0, ls="--")
    for c in centres:
        height = 0.85 * np.cos(2 * np.pi * c / N)
        ax.add_patch(Circle((c, 2.2), 0.09, color=style.ink2(), zorder=3))
        arrow(ax, (c, 2.2), (c, 2.2 + height), style.color(0))
    # the same wave as a function: a part with the period of the lattice, times the envelope
    periodic = np.exp(-0.5 * ((x[:, None] - centres[None, :]) / 0.16) ** 2).sum(axis=1)
    ax.plot(x, 0.75 * periodic * envelope - 0.45, color=style.color(0))
    ax.plot(x, 0.75 * envelope - 0.45, color=style.ink(), lw=1.0, ls="--")
    ax.plot([0, N], [-0.45, -0.45], color=style.ink2(), lw=0.6)
    ax.annotate("", xy=(0, 3.5), xytext=(N, 3.5),
                arrowprops=dict(arrowstyle="|-|", color=style.ink(), lw=0.9,
                                mutation_scale=3, shrinkA=0, shrinkB=0))
    ax.text(0.5 * N, 3.58, r"the long cell, $N = 8$ unit cells", ha="center", va="bottom",
            fontsize=9)
    ax.text(0.5, 1.12, "unit cell", ha="center", va="top", fontsize=8,
            color=style.ink2())
    ax.text(0.5 * N, -1.4, r"$m(x) = u(x)\,\cos(Qx)$:  a part with the period"
            "\nof the lattice, times a slow envelope", ha="center", va="top", fontsize=9)
    ax.set_xlim(-0.2, N + 0.2)
    ax.set_ylim(-2.3, 4.0)
    ax.axis("off")


def reciprocal(ax):
    ax.add_patch(Rectangle((-0.5, -0.5), 1.0, 1.0, fill=False, ec=style.ink2(), lw=1.0,
                           ls="--"))
    for i in range(-1, 2):
        for j in range(-1, 2):
            for m in range(N):
                ax.add_patch(Circle((i + m / N, j), 0.022, color=style.ink2(), zorder=2))
            ax.add_patch(Circle((i, j), 0.055, fill=False, ec=style.ink(), lw=1.3, zorder=3))
    for m in range(-N // 2 + 1, N // 2 + 1):
        ax.add_patch(Circle((m / N, 0.0), 0.034, color=style.color(1), zorder=4))
    arrow(ax, (0.0, 0.12), (1.0 / N, 0.12), style.color(1), lw=1.2, scale=6)
    ax.text(0.07, 0.17, r"$\mathbf{b}_1/8$", color=style.color(1), ha="center",
            va="bottom", fontsize=9)
    ax.text(0.0, -0.13, r"$\Gamma$", ha="center", va="top", fontsize=9)
    ax.text(0.0, 0.56, "Brillouin zone of the unit cell", ha="center", va="bottom",
            fontsize=8, color=style.ink2())
    ax.text(0.0, -1.32, r"the 8 vectors $\mathbf{Q} = m\,\mathbf{b}_1/8$ in the zone",
            color=style.color(1), ha="center", va="top", fontsize=9)
    arrow(ax, (-1.0, -1.0), (0.0, -1.0), style.ink(), lw=1.0, scale=7)
    ax.text(-0.5, -1.06, r"$\mathbf{b}_1$", ha="center", va="top", fontsize=9)
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.75, 1.3)
    ax.set_aspect("equal")
    ax.axis("off")


def bands(ax):
    k = np.linspace(-0.5, 0.5, 400)                    # in units of 2 pi / a
    lower = lambda q: -2.0 * np.cos(2 * np.pi * q)
    upper = lambda q: 4.2 + 0.8 * np.cos(2 * np.pi * q)
    ax.plot(k, lower(k), color=style.ink())
    ax.plot(k, upper(k), color=style.ink())
    folded = K0 + np.arange(-N // 2 + 1, N // 2 + 1) / N
    for band in (lower, upper):
        ax.plot(folded, band(folded), "o", color=style.color(1), ms=5, zorder=4)
    for left, right in zip(folded[:-1], folded[1:]):
        ax.annotate("", xy=(right, lower(right)), xytext=(left, lower(left)),
                    arrowprops=dict(arrowstyle="<->", color=style.color(0), lw=0.9,
                                    connectionstyle="arc3,rad=-0.45", shrinkA=3,
                                    shrinkB=3))
    ax.text(0.0, 1.6, "the wave of wavevector $Q$\nmixes neighbouring points",
            color=style.color(0), ha="center", va="center", fontsize=9)
    ax.text(0.0, 5.6, r"$N \times n_{\rm bnd}$ states at the points $k + Q$",
            color=style.color(1), ha="center", va="bottom", fontsize=9)
    ax.set_xticks([-0.5, 0, 0.5], [r"$-\pi/a$", "0", r"$\pi/a$"])
    ax.set_yticks([])
    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(-2.4, 6.4)
    ax.set_xlabel(r"$k$ of the unit cell")
    ax.set_ylabel("energy")


def draw():
    fig, (a, b, c) = style.figure(3, gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]})
    real_space(a)
    reciprocal(b)
    bands(c)
    fig.tight_layout()
    return fig


style.main(draw)
