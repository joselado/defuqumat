"""Sketch: one electron in two degenerate orbitals, shared or in one of them.

A schematic, with no data.npz. The two orbitals have the occupations n_1 = x
and n_2 = 1 - x. The simplest Hubbard energy is then
E_U = (U/2) [x (1 - x) + (1 - x) x] = U x (1 - x), and the potentials of the
two orbitals are U (1/2 - x) and U (x - 1/2). At x = 1/2 both potentials are
zero.
"""
import numpy as np
import style

U = 1.0


def energy(ax):
    x = np.linspace(0.0, 1.0, 201)
    ax.plot(x, U * x * (1 - x), color=style.color(0))
    ax.plot(0.5, 0.25 * U, "o", color=style.color(1), ms=8, mec=style.ink(), mew=0.8,
            zorder=4)
    ax.plot([0.0, 1.0], [0.0, 0.0], "o", color=style.color(2), ms=8, mec=style.ink(),
            mew=0.8, zorder=4, clip_on=False)
    ax.text(0.5, 0.265 * U, "shared: the symmetric state", ha="center", va="bottom",
            fontsize=9)
    ax.text(0.04, 0.012 * U, "in orbital 2", ha="left", va="bottom", fontsize=9)
    ax.text(0.96, 0.012 * U, "in orbital 1", ha="right", va="bottom", fontsize=9)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 0.32 * U)
    ax.set_xticks([0.0, 0.5, 1.0], ["0", "1/2", "1"])
    ax.set_yticks([0.0, 0.25 * U], ["0", r"$U/4$"])
    ax.set_xlabel("occupation $n_1$, with $n_2 = 1 - n_1$")
    ax.set_ylabel(r"$E_U$")


def levels(ax):
    ink, shared, alone = style.ink(), style.color(1), style.color(2)
    # the symmetric state: two levels at the Fermi level, half an electron each
    for x in (0.0, 1.2):
        ax.plot([x, x + 1.0], [0.0, 0.0], color=shared, lw=2.2, solid_capstyle="butt")
        ax.plot(x + 0.5, 0.0, "o", color=shared, ms=8, mec=ink, mew=0.8, zorder=4,
                fillstyle="left", markerfacecoloralt="none")
    ax.text(1.1, 0.14, r"$n_1 = n_2 = 1/2$, so $V = 0$", ha="center", va="bottom",
            fontsize=9)
    ax.text(1.1, -0.92, "shared: a metal", ha="center", fontsize=9)
    # the broken state: one full level at -U/2, one empty level at +U/2
    ax.plot([3.4, 4.4], [-0.5 * U, -0.5 * U], color=alone, lw=2.2, solid_capstyle="butt")
    ax.plot([4.6, 5.6], [0.5 * U, 0.5 * U], color=alone, lw=2.2, solid_capstyle="butt")
    ax.plot(3.9, -0.5 * U, "o", color=alone, ms=8, mec=ink, mew=0.8, zorder=4)
    ax.plot(5.1, 0.5 * U, "o", color="none", ms=8, mec=alone, mew=1.2, zorder=4)
    ax.text(3.9, -0.5 * U - 0.10, r"$n_1 = 1$, $V = -U/2$", ha="center", va="top",
            fontsize=9)
    ax.text(5.1, 0.5 * U + 0.10, r"$n_2 = 0$, $V = +U/2$", ha="center", va="bottom",
            fontsize=9)
    ax.text(4.5, -0.92, "in one orbital: a gap $U$", ha="center", fontsize=9)
    ax.plot([-0.2, 5.9], [0.0, 0.0], color=style.ink2(), lw=0.8, ls="--", zorder=1)
    ax.text(6.0, 0.0, r"$E_F$", ha="left", va="center", fontsize=10)
    ax.set_xlim(-0.3, 6.5)
    ax.set_ylim(-1.05, 0.95)
    ax.axis("off")


def draw():
    fig, (a, b) = style.figure(2, gridspec_kw={"width_ratios": [1.0, 1.35]})
    energy(a)
    levels(b)
    fig.tight_layout()
    return fig


style.main(draw)
