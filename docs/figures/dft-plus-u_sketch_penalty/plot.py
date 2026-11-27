"""Sketch: the Hubbard penalty of one orbital, and what it corrects.

A schematic, with no data.npz. For one orbital with the occupation n the
simplest Hubbard energy is E_U = (U/2) n (1 - n), and its potential is
V = dE_U/dn = U (1/2 - n). The middle panel is the energy of an isolated shell
between two whole numbers of electrons. The exact energy is a straight line.
The model of a local functional here is that line minus (U/2) n (1 - n), so
adding E_U gives the line back.
"""
import numpy as np
import style

U = 1.0
N = np.linspace(0.0, 1.0, 201)


def parabola(ax):
    ax.plot(N, 0.5 * U * N * (1 - N), color=style.color(0), label=r"$E_U$")
    ax.plot(N, U * (0.5 - N), color=style.color(1), label=r"$V = dE_U/dn$")
    style.zero_line(ax)
    ax.plot([0.0, 1.0], [0.5 * U, -0.5 * U], "o", color=style.color(1), ms=6,
            mec=style.ink(), mew=0.8, zorder=4, clip_on=False)
    ax.text(0.04, 0.5 * U, r"empty: $+U/2$", ha="left", va="center", fontsize=9)
    ax.text(0.96, -0.5 * U, r"full: $-U/2$", ha="right", va="center", fontsize=9)
    ax.set_xlim(0.0, 1.0)
    ax.set_xticks([0.0, 0.5, 1.0], ["0", "1/2", "1"])
    ax.set_yticks([-0.5, 0.0, 0.5], [r"$-U/2$", "0", r"$U/2$"])
    ax.set_xlabel("occupation $n$ of the orbital")
    ax.legend(loc="lower left")


def shell(ax):
    slope = -1.2                                 # the energy of the added electron
    exact = slope * N
    local = exact - 0.5 * U * N * (1 - N)
    ax.plot(N, exact, color=style.ink(), label="exact")
    ax.plot(N, local, color=style.color(2), label="local functional")
    ax.plot(N, local + 0.5 * U * N * (1 - N), color=style.color(0), ls=(0, (4, 4)),
            label=r"local functional $+\,E_U$")
    ax.set_xlim(0.0, 1.0)
    ax.set_xticks([0.0, 0.5, 1.0], ["$N$", r"$N + 1/2$", "$N + 1$"])
    ax.set_yticks([])
    ax.set_xlabel("electrons in the shell")
    ax.set_ylabel("energy")
    ax.legend(loc="lower left")


def levels(ax):
    ink, full, empty = style.ink(), style.color(0), style.color(1)
    gap = 0.3                                    # the gap without U, in units of U
    for x, half in ((0.0, 0.5 * gap), (2.0, 0.5 * gap + 0.5 * U)):
        ax.plot([x, x + 1.0], [half, half], color=empty, lw=2.2, solid_capstyle="butt")
        ax.plot([x, x + 1.0], [-half, -half], color=full, lw=2.2, solid_capstyle="butt")
        ax.plot(x + 0.5, -half, "o", color=full, ms=8, mec=ink, mew=0.8, zorder=4)
        ax.plot(x + 0.5, half, "o", color="none", ms=8, mec=empty, mew=1.2, zorder=4)
    for sign in (+1, -1):
        ax.plot([1.0, 2.0], [sign * 0.5 * gap, sign * (0.5 * gap + 0.5 * U)],
                color=style.ink2(), lw=0.8, ls=":")
    ax.text(3.1, 0.5 * gap + 0.5 * U, r"empty, $+U/2$", ha="left", va="center",
            fontsize=9)
    ax.text(3.1, -0.5 * gap - 0.5 * U, r"full, $-U/2$", ha="left", va="center",
            fontsize=9)
    ax.text(0.5, -0.45, "without $U$", ha="center", fontsize=9)
    ax.text(2.5, -1.02, "with $U$", ha="center", fontsize=9)
    ax.text(2.0, -1.2, "the gap grows by $U$", ha="center", va="top", fontsize=9)
    ax.set_xlim(-0.3, 4.6)
    ax.set_ylim(-1.45, 0.95)
    ax.axis("off")


def draw():
    fig, (a, b, c) = style.figure(3, gridspec_kw={"width_ratios": [1.0, 1.0, 0.85]})
    parabola(a)
    shell(b)
    levels(c)
    fig.tight_layout()
    return fig


style.main(draw)
