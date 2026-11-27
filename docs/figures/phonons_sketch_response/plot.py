"""Sketch: what a static field does to an insulator, and the two faces of the Born charge.

A schematic, with no data.npz. Left: with the ions fixed, the electrons move
against the field, so every cell gets a dipole along the field. This is the
electronic polarization, P = (eps_inf - 1) E / (4 pi). Right, upper row: the
positive sublattice moved by u carries a dipole, P = Z* e u / Omega. Right,
lower row: a field pushes the positive ions along the field and the negative
ions against it, F = Z* e E. The two rows have the same Z*.
"""
from matplotlib.patches import Circle, FancyArrowPatch
import style


def arrow(ax, start, end, color, lw=1.6, scale=11):
    ax.add_patch(FancyArrowPatch(start, end, color=color, arrowstyle="-|>",
                                 mutation_scale=scale, lw=lw, shrinkA=0, shrinkB=0,
                                 zorder=4))


def electrons(ax):
    for k in range(4):
        x = 1.5 * k
        ax.add_patch(Circle((x - 0.2, 0.0), 0.52, color=style.color(0), alpha=0.28, lw=0))
        ax.add_patch(Circle((x - 0.2, 0.0), 0.52, fill=False, ec=style.color(0), lw=1.0))
        ax.add_patch(Circle((x, 0.0), 0.09, color=style.ink(), zorder=3))
        arrow(ax, (x - 0.32, -0.85), (x + 0.2, -0.85), style.color(1), lw=1.3, scale=8)
    arrow(ax, (0.9, 1.25), (3.6, 1.25), style.color(2))
    ax.text(2.25, 1.38, r"field $\mathcal{E}$", ha="center", va="bottom", fontsize=10,
            color=style.color(2))
    ax.text(2.25, 0.72, "the electrons move against the field", ha="center", va="bottom",
            fontsize=9, color=style.color(0))
    ax.text(2.25, -1.08, "one dipole per cell", ha="center", va="top", fontsize=9,
            color=style.color(1))
    ax.text(2.25, -1.75, r"$P = \frac{\epsilon^\infty - 1}{4\pi}\,\mathcal{E}$",
            ha="center", va="top", fontsize=12)
    ax.text(2.25, 2.05, "ions fixed", ha="center", va="bottom", fontsize=10)
    ax.set_xlim(-1.1, 5.6)
    ax.set_ylim(-2.6, 2.5)
    ax.set_aspect("equal")
    ax.axis("off")


def chain(ax, y, shift):
    """Positive and negative ions in turn, the positive ones moved by shift."""
    for k in range(6):
        x = 1.0 * k
        positive = k % 2 == 0
        if positive and shift:
            ax.add_patch(Circle((x, y), 0.2, fill=False, ec=style.ink2(), lw=0.8, ls="--"))
        ax.add_patch(Circle((x + (shift if positive else 0.0), y), 0.2 if positive else 0.27,
                            color=style.color(1) if positive else style.color(0), zorder=3))
        ax.text(x + (shift if positive else 0.0), y, "+" if positive else "$-$",
                ha="center", va="center", fontsize=9, color="white", zorder=4)


def born(ax):
    chain(ax, 1.5, 0.3)
    ax.text(2.5, 2.55, "a displacement makes a dipole", ha="center", va="bottom",
            fontsize=10)
    arrow(ax, (0.0, 2.05), (0.3, 2.05), style.ink(), lw=1.0, scale=7)
    ax.text(0.15, 2.12, "$u$", ha="center", va="bottom", fontsize=10)
    arrow(ax, (1.6, 0.85), (3.4, 0.85), style.color(1))
    ax.text(3.55, 0.85, r"$P = Z^*e\,u/\Omega$", ha="left", va="center", fontsize=11)

    chain(ax, -1.5, 0.0)
    ax.text(2.5, -0.45, "a field pushes on the ions", ha="center", va="bottom",
            fontsize=10)
    for k in range(6):
        sign = 1.0 if k % 2 == 0 else -1.0
        arrow(ax, (k - sign * 0.22, -1.98), (k + sign * 0.22, -1.98),
              style.color(1) if sign > 0 else style.color(0), lw=1.3, scale=8)
    arrow(ax, (1.6, -2.6), (3.4, -2.6), style.color(2))
    ax.text(1.45, -2.6, r"$\mathcal{E}$", ha="right", va="center", fontsize=11,
            color=style.color(2))
    ax.text(3.55, -2.6, r"$F = Z^*e\,\mathcal{E}$", ha="left", va="center", fontsize=11)
    ax.set_xlim(-0.8, 6.4)
    ax.set_ylim(-3.1, 3.0)
    ax.set_aspect("equal")
    ax.axis("off")


def draw():
    fig, (a, b) = style.figure(2)
    electrons(a)
    born(b)
    fig.tight_layout()
    return fig


style.main(draw)
