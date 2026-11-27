"""Sketch: the band edges in a uniform field, and the breakdown field of a k-mesh.

A schematic, with no data.npz. In a field E along z the potential energy of
an electron is e E z, so both band edges rise with the slope e E. An electron
at the top of the valence band has the energy of the bottom of the conduction
band at the distance L_t = E_gap / (e E) to the left. A string of N k-points
is a crystal that is periodic over the length N a. The electric enthalpy has
a minimum roughly while N a < L_t, that is while e E N a < E_gap. This is an
estimate of the order of magnitude, not a sharp line.
"""
import numpy as np
from matplotlib.patches import FancyArrowPatch
import style

GAP = 1.0          # the gap, the unit of energy
SLOPE = 0.25       # e E a, in units of the gap, so L_t = 4 a


def draw():
    fig, ax = style.figure(1)
    z = np.linspace(-0.6, 8.6, 50)
    valence, conduction = SLOPE * z, SLOPE * z + GAP
    ax.fill_between(z, valence - 0.7, valence, color=style.color(0), alpha=0.25, lw=0)
    ax.fill_between(z, conduction, conduction + 0.7, color=style.color(1), alpha=0.25, lw=0)
    ax.plot(z, valence, color=style.color(0))
    ax.plot(z, conduction, color=style.color(1))
    ax.text(8.5, SLOPE * 8.5 - 0.42, "valence band", ha="right", va="center",
            fontsize=9, color=style.color(0), rotation=17)
    ax.text(0.2, SLOPE * 0.2 + GAP + 0.52, "conduction band", ha="left", va="center",
            fontsize=9, color=style.color(1), rotation=17)

    # the gap, vertical
    ax.annotate("", xy=(7.6, SLOPE * 7.6 + GAP), xytext=(7.6, SLOPE * 7.6),
                arrowprops=dict(arrowstyle="<->", color=style.ink(), lw=0.9))
    ax.text(7.72, SLOPE * 7.6 + 0.5 * GAP, r"$E_{\rm gap}$", ha="left", va="center")

    # the tunnelling path, horizontal: from the valence top at z0 to the conduction bottom
    z0 = 6.0
    length = GAP / SLOPE
    energy = SLOPE * z0
    ax.add_patch(FancyArrowPatch((z0, energy), (z0 - length, energy), color=style.color(4),
                                 arrowstyle="-|>", mutation_scale=11, lw=1.6, ls="--",
                                 shrinkA=0, shrinkB=0, zorder=4))
    ax.plot([z0], [energy], "o", color=style.color(4), ms=6, zorder=5)
    ax.text(z0 - 0.5 * length, energy + 0.07, r"tunnelling over $L_t = E_{\rm gap}/(e\,E)$",
            ha="center", va="bottom", fontsize=9, color=style.color(4))

    # two k-meshes: N a shorter and longer than L_t
    for n, y, text in ((3, -1.05, r"$N = 3$:  $N a < L_t$, the enthalpy has a minimum"),
                       (6, -1.55, r"$N = 6$:  $N a > L_t$, no minimum")):
        ax.annotate("", xy=(0.0, y), xytext=(n, y),
                    arrowprops=dict(arrowstyle="|-|", color=style.ink(), lw=1.0,
                                    mutation_scale=3, shrinkA=0, shrinkB=0))
        ax.plot(np.arange(n + 1), np.full(n + 1, y), "|", color=style.ink(), ms=5)
        ax.text(n + 0.2, y, text, ha="left", va="center", fontsize=9)
    ax.text(0.0, -0.72, r"the length $N a$ that a string of $N$ k-points describes",
            ha="left", va="bottom", fontsize=8, color=style.ink2())

    ax.set_xlim(-0.6, 8.6)
    ax.set_ylim(-1.85, 3.4)
    ax.set_xlabel(r"$z/a$, along the field")
    ax.set_ylabel("energy")
    ax.set_yticks([])
    fig.tight_layout()
    return fig


style.main(draw)
