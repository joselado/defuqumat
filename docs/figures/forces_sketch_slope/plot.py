"""Sketch: the force on a bond is minus the slope of the energy.

A schematic, with no data.npz. The curve is a Morse potential,
E(R) = D [(1 - exp(-a (R - R0)))^2 - 1], in units of D and R0, with a R0 = 2.
The force on the bond length is F = -dE/dR, so F > 0 means that the two atoms
push apart and F < 0 that they pull together.
"""
import numpy as np
import style

A = 2.0                                  # the Morse parameter a, in units of 1/R0
POINTS = (0.78, 1.0, 1.45)               # compressed, equilibrium, stretched


def energy(r):
    return (1.0 - np.exp(-A * (r - 1.0))) ** 2 - 1.0


def force(r):
    """F = -dE/dR."""
    x = np.exp(-A * (r - 1.0))
    return -2.0 * A * (1.0 - x) * x


def colors():
    return style.color(1), style.ink(), style.color(0)


def energy_panel(ax):
    r = np.linspace(0.62, 2.6, 400)
    ax.plot(r, energy(r), color=style.ink2())
    for r0, color in zip(POINTS, colors()):
        half = 0.09 if r0 < 1.0 else 0.26
        t = np.array([r0 - half, r0 + half])
        ax.plot(t, energy(r0) - force(r0) * (t - r0), color=color, lw=1.2)
        ax.plot([r0], [energy(r0)], "o", color=color, zorder=4)
    ax.annotate("slope $< 0$", (POINTS[0], energy(POINTS[0])), (0.95, -0.25),
                fontsize=9, color=colors()[0], ha="left",
                arrowprops=dict(arrowstyle="-", color=colors()[0], lw=0.6))
    ax.text(1.0, -1.09, "slope $= 0$", fontsize=9, ha="center", va="top")
    ax.annotate("slope $> 0$", (POINTS[2], energy(POINTS[2])), (1.75, -0.86),
                fontsize=9, color=colors()[2], ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=colors()[2], lw=0.6))
    ax.axhline(0.0, color=style.ink2(), lw=0.8, ls=":")
    ax.text(2.58, 0.03, "two free atoms", fontsize=8, ha="right", va="bottom",
            color=style.ink2())
    ax.set_xlim(0.55, 2.65)
    ax.set_ylim(-1.25, 0.45)
    ax.set_xlabel(r"bond length $R/R_0$")
    ax.set_ylabel(r"energy $E(R)/D$")


def molecule(ax, x, y, bond, f, color):
    """Two atoms at x -/+ bond/2, with the force on each one as an arrow."""
    left, right = x - 0.5 * bond, x + 0.5 * bond
    ax.plot([left, right], [y, y], "-", color=style.ink2(), lw=1.0, zorder=2)
    ax.plot([left, right], [y, y], "o", color=color, ms=9, zorder=3)
    if f != 0.0:
        d = 0.16 * np.sign(f)
        for site, sign in ((left, -1.0), (right, +1.0)):
            ax.annotate("", xy=(site + sign * d + sign * 0.035, y + 0.38),
                        xytext=(site + sign * 0.035, y + 0.38),
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4,
                                        mutation_scale=9, shrinkA=0, shrinkB=0))


def force_panel(ax):
    r = np.linspace(0.74, 2.6, 400)
    ax.plot(r, force(r), color=style.ink2())
    style.zero_line(ax)
    for r0, color in zip(POINTS, colors()):
        ax.plot([r0], [force(r0)], "o", color=color, zorder=4)
    t = np.array([0.86, 1.14])
    ax.plot(t, -2.0 * A ** 2 * (t - 1.0), **style.reference())
    ax.annotate(r"$F \approx -k\,(R - R_0)$", (1.1, -2.0 * A ** 2 * 0.1), (1.22, -1.75),
                fontsize=9, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=style.ink(), lw=0.6))
    rows = ((3.55, 0.20, +1.0, "compressed: $F > 0$,\nthe atoms push apart"),
            (2.35, 0.26, 0.0, "equilibrium: $F = 0$"),
            (1.15, 0.38, -1.0, "stretched: $F < 0$,\nthe atoms pull together"))
    for (y, bond, f, text), color in zip(rows, colors()):
        molecule(ax, 1.55, y, bond, f, color)
        ax.text(1.88, y, text, fontsize=9, ha="left", va="center")
    ax.set_xlim(0.55, 2.65)
    ax.set_ylim(-2.3, 4.3)
    ax.set_xlabel(r"bond length $R/R_0$")
    ax.set_ylabel(r"force $F = -dE/dR$, in $D/R_0$")


def draw():
    fig, (a, b) = style.figure(2)
    energy_panel(a)
    force_panel(b)
    fig.tight_layout()
    return fig


style.main(draw)
