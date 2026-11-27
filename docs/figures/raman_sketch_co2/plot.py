"""Sketch: the three vibrations of CO2, and which experiment sees each one.

A schematic, with no data.npz. The molecule is O=C=O on a line, with an
inversion centre on the carbon atom. The oxygen atoms are a little negative
and the carbon atom is a little positive. The arrows are the displacements of
each mode, with the centre of mass fixed: 12 u_C + 16 (u_O1 + u_O2) = 0. A
mode that is odd under the inversion has a dipole, and a polarizability that
is even in its coordinate Q. A mode that is even has no dipole, and its
polarizability can change at first order in Q.
"""
from matplotlib.patches import Circle, FancyArrowPatch
import style

M_C, M_O = 12.0, 16.0
BOND = 1.3


def arrow(ax, start, end, color):
    ax.add_patch(FancyArrowPatch(start, end, color=color, arrowstyle="-|>",
                                 mutation_scale=10, lw=1.6, shrinkA=0, shrinkB=0,
                                 zorder=5))


def molecule(ax, y, moves):
    """The three atoms at height y. moves holds (dx, dy) of O, C and O."""
    sites = (-BOND, 0.0, BOND)
    for offset in (-0.05, 0.05):
        ax.plot([-BOND, BOND], [y + offset, y + offset], color=style.ink2(), lw=1.0,
                zorder=1)
    for x, (dx, dy), carbon in zip(sites, moves, (False, True, False)):
        ax.add_patch(Circle((x, y), 0.2 if carbon else 0.25, zorder=3,
                            color=style.ink2() if carbon else style.color(1)))
        # the carbon circle has the secondary ink, so its label takes the page color
        page = style.INK["dark" if style.THEME == "light" else "light"]
        ax.text(x, y, "C" if carbon else "O", ha="center", va="center", fontsize=8,
                color=page if carbon else "white", zorder=4)
        if dx:
            arrow(ax, (x - 0.5 * dx, y + 0.42), (x + 0.5 * dx, y + 0.42), style.color(0))
        if dy:
            side = 0.36 if x >= 0 else -0.36
            arrow(ax, (x + side, y - 0.5 * dy), (x + side, y + 0.5 * dy), style.color(0))


def row(ax, y, moves, name, dipole, alpha, seen, color):
    molecule(ax, y, moves)
    ax.text(-2.3, y, name, ha="right", va="center", fontsize=10)
    ax.text(3.3, y, dipole, ha="center", va="center", fontsize=10)
    ax.text(5.6, y, alpha, ha="center", va="center", fontsize=10)
    ax.text(8.0, y, seen, ha="center", va="center", fontsize=10, color=color)


def draw():
    fig, ax = style.figure(1)
    fig.set_size_inches(9.6, 3.9)
    for x, title in ((0.0, "displacements"), (3.3, "dipole"),
                     (5.6, r"polarizability $\alpha(Q)$"), (8.0, "seen in")):
        ax.text(x, 2.75, title, ha="center", va="bottom", fontsize=10, fontweight="bold")
    u = 0.5
    row(ax, 1.7, ((-u, 0), (0, 0), (u, 0)), "symmetric\nstretch", "zero",
        "slope at $Q = 0$", "Raman", style.color(1))
    u_o = 0.3
    u_c = -2.0 * M_O * u_o / M_C
    row(ax, 0.0, ((u_o, 0), (u_c, 0), (u_o, 0)), "asymmetric\nstretch", "along the line",
        "even in $Q$", "infrared", style.color(2))
    row(ax, -1.7, ((0, -u_o), (0, -u_c), (0, -u_o)), "bend", "across the line",
        "even in $Q$", "infrared", style.color(2))
    ax.text(-BOND, 2.18, r"$\delta-$", ha="center", va="bottom", fontsize=8)
    ax.text(0.0, 2.18, r"$2\delta+$", ha="center", va="bottom", fontsize=8)
    ax.text(BOND, 2.18, r"$\delta-$", ha="center", va="bottom", fontsize=8)
    ax.set_xlim(-4.2, 9.0)
    ax.set_ylim(-2.6, 3.2)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    return fig


style.main(draw)
