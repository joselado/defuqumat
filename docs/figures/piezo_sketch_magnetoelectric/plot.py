"""Sketch: how a polarization and a magnetic field change under inversion and time reversal.

A schematic, with no data.npz. A polarization is a pair of charges. A
magnetic field or a magnetic moment is a loop of current. Inversion takes
every position r to -r: it swaps the two charges, and it takes each piece of
the loop to the opposite side with its current reversed, so the loop turns in
the same sense as before. Time reversal leaves the charges where they are
and reverses every current. So P is odd under inversion and even under time
reversal, B is the opposite, and the tensor alpha = dP/dB is odd under both.
"""
import numpy as np
from matplotlib.patches import FancyArrowPatch
import style


def arrow(ax, start, end, color, lw=1.8):
    ax.add_patch(FancyArrowPatch(start, end, color=color, arrowstyle="-|>",
                                 mutation_scale=12, lw=lw, shrinkA=0, shrinkB=0, zorder=4))


def dipole(ax, x, y, sign):
    """Two charges, the plus one at y + 0.45 sign, and the arrow of P."""
    for s, text, color in ((+1, "+", style.color(1)), (-1, "−", style.color(0))):
        ax.plot(x - 0.42, y + 0.45 * s * sign, "o", color=color, ms=13, zorder=3)
        ax.text(x - 0.42, y + 0.45 * s * sign, text, ha="center", va="center", fontsize=9,
                color="white", zorder=4)
    arrow(ax, (x + 0.1, y - 0.45 * sign), (x + 0.1, y + 0.45 * sign), style.ink())
    ax.text(x + 0.25, y, r"$\mathbf{P}$", ha="left", va="center", fontsize=11)


def loop(ax, x, y, sign):
    """A current loop seen from the side, counter-clockwise from above for sign = +1."""
    t = np.linspace(0, 2 * np.pi, 100)
    ax.plot(x - 0.25 + 0.42 * np.cos(t), y + 0.13 * np.sin(t), color=style.color(2), lw=1.5,
            zorder=3)
    # the current on the near side of the loop: to the right for sign = +1
    arrow(ax, (x - 0.25 - 0.12 * sign, y - 0.13), (x - 0.25 + 0.12 * sign, y - 0.13),
          style.color(2), lw=1.5)
    arrow(ax, (x - 0.25, y - 0.42 * sign), (x - 0.25, y + 0.5 * sign), style.ink())
    ax.text(x + 0.33, y, r"$\mathbf{B}$", ha="left", va="center", fontsize=11)


def draw():
    fig, ax = style.figure(1)
    columns = ((0.0, "as it is", +1, +1), (2.6, "inversion", -1, +1),
               (5.2, "time reversal", +1, -1))
    for x, title, p_sign, b_sign in columns:
        ax.text(x, 3.35, title, ha="center", va="bottom", fontsize=10)
        dipole(ax, x, 2.3, p_sign)
        loop(ax, x, 0.6, b_sign)
    ax.text(2.6, 1.42, r"$\mathbf{P} \to -\mathbf{P}$", ha="center", va="center", fontsize=9)
    ax.text(5.2, 1.42, r"$\mathbf{P} \to \mathbf{P}$", ha="center", va="center", fontsize=9)
    ax.text(2.6, -0.30, r"$\mathbf{B} \to \mathbf{B}$", ha="center", va="center", fontsize=9)
    ax.text(5.2, -0.30, r"$\mathbf{B} \to -\mathbf{B}$", ha="center", va="center", fontsize=9)
    ax.text(2.6, -0.95, r"$\alpha_{ij} = \partial P_i/\partial B_j$ changes sign under both,"
            " so it is zero if one of them is a symmetry", ha="center", va="center", fontsize=9)
    for x in (1.3, 3.9):
        ax.plot([x, x], [-0.5, 3.6], color=style.ink2(), lw=0.6, ls=":")
    ax.set_xlim(-1.3, 6.5)
    ax.set_ylim(-1.3, 3.8)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    return fig


style.main(draw)
