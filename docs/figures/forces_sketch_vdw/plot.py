"""Sketch: two fluctuating dipoles, and the damped pair energy of D2.

A schematic, with no data.npz. Left: atom A has a dipole p_A for an instant.
On the line that joins the atoms its field is E = 2 p_A / R^3 (Gaussian
units), along p_A. It polarizes atom B, p_B = alpha E, and the energy of the
induced dipole is -alpha E^2 / 2 = -2 alpha p_A^2 / R^6. A dipole points from
the negative charge to the positive one, so a cloud that moves to the left of
its nucleus gives a dipole to the right. Right: the pair energy of the D2
correction, -C6 f_damp(R) / R^6 with f_damp = 1 / (1 + exp(-d (R/R_vdW - 1)))
and d = 20, against the bare -C6 / R^6.
"""
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch
import style

D = 20.0                                 # the steepness of the damping in D2


def arrow(ax, start, end, color, lw=1.6, scale=11):
    ax.add_patch(FancyArrowPatch(start, end, color=color, arrowstyle="-|>",
                                 mutation_scale=scale, lw=lw, shrinkA=0, shrinkB=0,
                                 zorder=4))


def atom(ax, x, shift, name):
    """A nucleus at x, and its electron cloud moved by -shift."""
    ax.add_patch(Circle((x - shift, 0.0), 0.95, color=style.color(0), alpha=0.28, lw=0))
    ax.add_patch(Circle((x - shift, 0.0), 0.95, fill=False, ec=style.color(0), lw=1.0))
    ax.add_patch(Circle((x, 0.0), 0.11, color=style.ink(), zorder=3))
    ax.text(x + 0.03, 0.2, "+", ha="left", va="bottom", fontsize=10)
    ax.text(x - shift - 0.55, 0.0, "$-$", ha="center", va="center", fontsize=11,
            color=style.color(0))
    ax.text(x, 1.2, name, ha="center", va="bottom", fontsize=10)


def dipoles(ax):
    atom(ax, 0.0, 0.34, "atom A")
    atom(ax, 5.4, 0.17, "atom B")
    arrow(ax, (-0.55, -1.42), (0.55, -1.42), style.color(1))
    ax.text(0.0, -1.58, r"$\mathbf{p}_A$", ha="center", va="top", fontsize=11,
            color=style.color(1))
    arrow(ax, (5.05, -1.42), (5.75, -1.42), style.color(1))
    ax.text(5.4, -1.58, r"$\mathbf{p}_B = \alpha\,\mathbf{E}$", ha="center", va="top",
            fontsize=11, color=style.color(1))
    arrow(ax, (3.35, 0.0), (4.15, 0.0), style.color(2), lw=1.3, scale=9)
    ax.text(2.5, 0.42, r"$E = 2p_A/R^3$", ha="center", va="bottom", fontsize=10,
            color=style.color(2))
    ax.annotate("", xy=(0.0, 2.05), xytext=(5.4, 2.05),
                arrowprops=dict(arrowstyle="|-|", color=style.ink(), lw=0.9,
                                mutation_scale=3, shrinkA=0, shrinkB=0))
    ax.text(2.7, 2.12, "$R$, the two clouds do not overlap", ha="center", va="bottom",
            fontsize=9)
    ax.text(2.7, -2.5, r"energy of the pair: $-\frac{1}{2}\alpha E^2 = -2\alpha\,p_A^2/R^6$",
            ha="center", va="top", fontsize=10)
    ax.text(2.7, -3.15, r"the mean of $p_A$ is zero, the mean of $p_A^2$ is not",
            ha="center", va="top", fontsize=9)
    ax.set_xlim(-1.7, 7.1)
    ax.set_ylim(-3.7, 2.8)
    ax.set_aspect("equal")
    ax.axis("off")


def damping(ax):
    x = np.linspace(0.72, 2.2, 400)
    f = 1.0 / (1.0 + np.exp(-D * (x - 1.0)))
    ax.plot(x, -1.0 / x ** 6, **style.reference(), label=r"$-C_6/R^6$")
    ax.plot(x, -f / x ** 6, color=style.color(0),
            label=r"$-C_6\,f_{\rm damp}(R)/R^6$, the D2 pair energy")
    ax.axvline(1.0, color=style.ink2(), lw=0.8, ls=":")
    ax.text(0.985, -1.9, r"$f_{\rm damp} = 1/2$", ha="right", va="center", fontsize=9,
            rotation=90, color=style.ink2())
    ax.text(1.32, -0.75, "left of the dotted line the densities overlap,\n"
            "and the functional has this part already", ha="left", va="top", fontsize=8)
    style.zero_line(ax)
    ax.set_xlim(0.72, 2.2)
    ax.set_ylim(-2.2, 0.25)
    ax.set_xlabel(r"distance $R/R_{\rm vdW}$")
    ax.set_ylabel(r"pair energy, in $C_6/R_{\rm vdW}^6$")
    ax.legend(loc="lower right")


def draw():
    fig, (a, b) = style.figure(2, gridspec_kw={"width_ratios": [1.15, 1.0]})
    dipoles(a)
    damping(b)
    fig.tight_layout()
    return fig


style.main(draw)
