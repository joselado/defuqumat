"""Sketch: the dipole of a cell depends on the cut, and the branches of P.

A schematic, with no data.npz. A chain of period a has one ion of charge +e
at x = n a and one electron, charge -e, centred at x = n a + d. The dipole of
a neutral cell that holds the ion at 0 and the electron at d is -e d. A cell
cut between the two holds the electron at d and the ion at a, and its dipole
is -e d + e a. So the dipole per cell is -e d modulo e a.
"""
import numpy as np
from matplotlib.patches import Circle, Rectangle
import style

D = 0.25            # the electron centre, in units of a
NCELL = 4


def chain(ax, y, start, color, label, dipole):
    """One row: the chain, one cell that starts at `start`, and its dipole."""
    for n in range(-1, NCELL + 1):
        ax.add_patch(Circle((n, y), 0.085, color=style.color(1), zorder=3))
        ax.text(n, y, "+", ha="center", va="center", fontsize=8, color="white", zorder=4)
        ax.add_patch(Circle((n + D, y), 0.085, color=style.color(0), zorder=3))
        ax.text(n + D, y - 0.004, "−", ha="center", va="center", fontsize=8,
                color="white", zorder=4)
    ax.add_patch(Rectangle((start, y - 0.24), 1.0, 0.48, fill=False, ec=color,
                           lw=1.6, zorder=2))
    ax.text(start + 0.5, y + 0.29, label, ha="center", va="bottom", fontsize=9, color=color)
    ax.text(NCELL + 0.55, y, dipole, ha="left", va="center", fontsize=10, color=color)


def cuts(ax):
    # the upper cell holds + at 1 and - at 1 + d: the dipole is -e d
    chain(ax, 0.95, 1.0 - 0.125, style.color(2), "cut to the left of the ion",
          r"$p = -e\,d$" "\n" r"$\;\;\;= -\frac{1}{4}\,e\,a$")
    # the lower cell holds - at 1 + d and + at 2: the dipole is -e d + e a
    chain(ax, 0.0, 1.0 + 0.125, style.color(4), "cut between the ion and the electron",
          r"$p = -e\,d + e\,a$" "\n" r"$\;\;\;= +\frac{3}{4}\,e\,a$")
    ax.annotate("", xy=(2.0, -0.42), xytext=(3.0, -0.42),
                arrowprops=dict(arrowstyle="|-|", color=style.ink(), lw=0.9,
                                mutation_scale=3, shrinkA=0, shrinkB=0))
    ax.text(2.5, -0.50, r"$a$", ha="center", va="top", fontsize=10)
    ax.annotate("", xy=(0.0, -0.42), xytext=(D, -0.42),
                arrowprops=dict(arrowstyle="|-|", color=style.ink(), lw=0.9,
                                mutation_scale=3, shrinkA=0, shrinkB=0))
    ax.text(0.5 * D, -0.50, r"$d$", ha="center", va="top", fontsize=10)
    ax.text(-1.2, 1.62, "the same chain, two choices of the cell", ha="left",
            va="bottom", fontsize=9)
    ax.set_xlim(-1.3, NCELL + 2.2)
    ax.set_ylim(-0.85, 1.95)
    ax.set_aspect("equal")
    ax.axis("off")


def branches(ax):
    d = np.linspace(0.0, 1.0, 50)
    for n in range(-1, 4):
        ax.plot(d, -d + n, color=style.ink2(), lw=1.0)
    ax.plot(d, -d + 1, color=style.color(0), lw=1.8)
    ax.plot([D], [-D], "o", color=style.color(2), ms=7, zorder=5)
    ax.plot([D], [-D + 1], "o", color=style.color(4), ms=7, zorder=5)
    ax.annotate("", xy=(D + 0.035, -D + 0.96), xytext=(D + 0.035, -D + 0.04),
                arrowprops=dict(arrowstyle="<->", color=style.ink(), lw=0.9))
    ax.text(D + 0.06, 0.28, "one quantum,\n" r"$e\,a$", ha="left", va="center", fontsize=9)
    # the two chains with an inversion centre
    ax.plot([0, 0, 1, 1], [0, 1, 0, -1], "s", color=style.ink(), ms=4, zorder=5, mfc="none")
    ax.plot([0.5, 0.5], [-0.5, 0.5], "s", color=style.ink(), ms=4, zorder=5, mfc="none")
    ax.text(0.53, -0.56, r"with inversion: $0$ or $\pm\frac{1}{2}$", ha="left", va="top",
            fontsize=8)
    ax.annotate("one branch:\n" r"$\Delta p = -e\,\Delta d$", xy=(0.74, 0.26),
                xytext=(0.62, 0.95), fontsize=9, color=style.color(0), ha="left",
                arrowprops=dict(arrowstyle="-", color=style.color(0), lw=0.8))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-1.05, 1.3)
    ax.set_xlabel(r"position of the electron, $d/a$")
    ax.set_ylabel(r"dipole per cell, $p/(e\,a)$")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])


def draw():
    fig, (a, b) = style.figure(2, gridspec_kw={"width_ratios": [1.45, 1.0]})
    cuts(a)
    branches(b)
    fig.tight_layout()
    return fig


style.main(draw)
