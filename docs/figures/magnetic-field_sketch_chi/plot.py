"""Sketch: the energy of an insulator against the field, and the three runs that give chi.

A schematic, with no data.npz. The curves are E(B) - E(0) = -chi B^2 / 2 for a
diamagnet (chi < 0, the energy goes up) and for a paramagnet (chi > 0). The
three points are the runs at -1, 0 and +1 flux quantum through the supercell.
"""
import numpy as np
import style


def draw():
    fig, ax = style.figure(1)
    b = np.linspace(-1.35, 1.35, 300)
    ax.plot(b, b**2, color=style.color(0), label=r"diamagnet, $\chi < 0$")
    ax.plot(b, -0.45 * b**2, color=style.color(1), label=r"paramagnet, $\chi > 0$")
    points = np.array([-1.0, 0.0, 1.0])
    ax.plot(points, points**2, "o", color=style.color(0), ms=8, mec=style.ink(), mew=0.8,
            zorder=4)
    ax.plot([-1, 1], [1, 1], **style.reference())
    ax.annotate("", xy=(0.0, 1.0), xytext=(0.0, 0.0),
                arrowprops=dict(arrowstyle="<|-|>", color=style.ink(), lw=1.0,
                                shrinkA=5, shrinkB=0))
    ax.text(0.06, 0.5, r"$-\frac{1}{2}\chi\,\Delta B^2$", ha="left", va="center", fontsize=11)
    ax.text(0.0, 1.08, r"$E(-\Delta B) = E(+\Delta B)$ by time reversal", ha="center",
            va="bottom", fontsize=9)
    style.zero_line(ax)
    ax.set_xticks([-1, 0, 1], [r"$-\Delta B$", "0", r"$+\Delta B$"])
    ax.set_yticks([])
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-0.9, 1.9)
    ax.set_xlabel("field along $\\mathbf{a}_3$")
    ax.set_ylabel(r"$E(B) - E(0)$")
    ax.legend(loc="lower center", ncol=2)
    fig.tight_layout()
    return fig


style.main(draw)
