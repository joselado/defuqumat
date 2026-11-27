"""Sketch: spin-orbit coupling splits a p level, in an atom and in a crystal.

A schematic, with no data.npz. In the atom H = xi L.S (hbar = 1), so a level
with l = 1 goes to +xi/2 for j = 3/2 (four states) and to -xi for j = 1/2
(two states), and the centre of gravity does not move. In the crystal the
right panel shows the top of the valence band of a cubic semiconductor at
Gamma as three parabolas: heavy and light holes (j = 3/2) and the split-off
band (j = 1/2), lower by the spin-orbit gap. For a band made of one p shell
this gap is 3 xi / 2 again.
"""
import numpy as np
import style

XI = 1.0                         # the coupling constant, the unit of the left panel


def level(ax, x0, x1, y, color, lw=2.2):
    ax.plot([x0, x1], [y, y], color=color, lw=lw, solid_capstyle="butt")


def atom(ax):
    ink, up, down = style.ink(), style.color(0), style.color(1)
    level(ax, 0.0, 1.0, 0.0, ink)
    ax.text(0.5, 0.10, r"$l = 1$, six states", ha="center", va="bottom", fontsize=9)
    level(ax, 2.0, 3.0, 0.5 * XI, up)
    level(ax, 2.0, 3.0, -XI, down)
    for y in (0.5 * XI, -XI):
        ax.plot([1.0, 2.0], [0.0, y], color=style.ink2(), lw=0.8, ls=":")
    ax.plot([2.0, 3.0], [0.0, 0.0], color=style.ink2(), lw=0.9, ls="--")
    ax.text(3.08, 0.5 * XI, r"$j = 3/2$, four states, $+\xi/2$", ha="left",
            va="center", fontsize=9, color=up)
    ax.text(3.08, -XI, r"$j = 1/2$, two states, $-\xi$", ha="left", va="center",
            fontsize=9, color=down)
    ax.text(3.08, 0.0, "the average,\nscalar-relativistic", ha="left", va="center",
            fontsize=8, color=style.ink2())
    ax.annotate("", xy=(2.5, 0.5 * XI), xytext=(2.5, -XI),
                arrowprops=dict(arrowstyle="<->", color=ink, lw=0.9, shrinkA=0,
                                shrinkB=0))
    ax.text(2.44, -0.45 * XI, r"$\frac{3}{2}\xi$", ha="right", va="center", fontsize=11)
    ax.text(0.5, -1.55, "without the coupling", ha="center", fontsize=9)
    ax.text(2.5, -1.55, r"with $H_{\rm SO} = \xi\,\mathbf{L}\cdot\mathbf{S}$",
            ha="center", fontsize=9)
    ax.set_title("an atom", fontsize=10)
    ax.set_xlim(-0.2, 5.6)
    ax.set_ylim(-1.75, 1.05)
    ax.axis("off")


def crystal(ax):
    k = np.linspace(-1.0, 1.0, 201)
    split = 0.75                                     # the spin-orbit gap
    ax.plot(k, -0.35 * k**2, color=style.color(0), label="heavy holes")
    ax.plot(k, -1.30 * k**2, color=style.color(0), ls="--", label="light holes")
    ax.plot(k, -split - 0.70 * k**2, color=style.color(1), label="split-off band")
    ax.annotate("", xy=(0.0, 0.0), xytext=(0.0, -split),
                arrowprops=dict(arrowstyle="<->", color=style.ink(), lw=0.9, shrinkA=0,
                                shrinkB=0))
    ax.text(0.05, -0.5 * split, r"$\Delta_{\rm SO}$", ha="left",
            va="center", fontsize=10)
    ax.set_xticks([0.0], [r"$\Gamma$"])
    ax.set_yticks([])
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-2.0, 0.25)
    ax.set_xlabel(r"$k$")
    ax.set_ylabel(r"$E$")
    ax.set_title("the top of a valence band made of p states", fontsize=10)
    ax.legend(loc="lower center", ncol=1)


def draw():
    fig, (a, b) = style.figure(2, gridspec_kw={"width_ratios": [1.25, 1.0]})
    atom(a)
    crystal(b)
    fig.tight_layout()
    return fig


style.main(draw)
