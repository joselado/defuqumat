"""Sketch: a saw-tooth potential in a cell with vacuum, and a crystal with none.

A schematic, with no data.npz. The saw-tooth is the function of the code
(defuqumat/scf/sawtooth.py, extfield.f90 of pw.x) with emaxpos = 0.5 and
eopreg = 0.1, the values of the CO example of the page. It is the potential
energy of an electron: it rises along z with the slope eamp, so the force on
the electrons points to -z and the field E points to +z.
"""
import numpy as np
from matplotlib.patches import FancyArrowPatch
import style

EMAXPOS, EOPREG = 0.5, 0.1


def saw(x):
    """saw() of the code: slope one, and a fall in [emaxpos, emaxpos + eopreg]."""
    y = (x - EMAXPOS) - np.floor(x - EMAXPOS)
    rising = (-0.5 + (y - EOPREG) / (1.0 - EOPREG)) * (1.0 - EOPREG)
    falling = (0.5 - y / EOPREG) * (1.0 - EOPREG)
    return np.where(y <= EOPREG, falling, rising)


def arrow(ax, start, end, color, lw=1.4):
    ax.add_patch(FancyArrowPatch(start, end, color=color, arrowstyle="-|>",
                                 mutation_scale=10, lw=lw, shrinkA=0, shrinkB=0, zorder=4))


def cell_edges(ax, lo, hi):
    for edge in (-0.5, 0.5, 1.5):
        ax.plot([edge, edge], [lo, hi], color=style.ink2(), lw=0.8, ls=":")


def atoms(ax, x, y, color):
    ax.plot(x, np.full(len(x), y), "o", color=color, ms=7, zorder=3)


def with_vacuum(ax):
    z = np.linspace(-0.5, 1.5, 2001)
    ax.plot(z, saw(z), color=style.color(0))
    for n in (0, 1):
        ax.fill_between([n + EMAXPOS, n + EMAXPOS + EOPREG], -0.55, 0.62,
                        color=style.color(3), alpha=0.25, lw=0)
        ax.plot([n - 0.11, n + 0.11], [-0.78, -0.78], color=style.ink2(), lw=1.2, zorder=2)
        atoms(ax, [n - 0.11], -0.78, style.color(1))
        atoms(ax, [n + 0.11], -0.78, style.ink2())
    ax.text(-0.11, -0.70, "O", ha="center", va="bottom", fontsize=8)
    ax.text(0.11, -0.70, "C", ha="center", va="bottom", fontsize=8)
    cell_edges(ax, -0.85, 0.62)
    ax.text(0.0, 0.66, "one cell", ha="center", va="bottom", fontsize=8, color=style.ink2())
    ax.annotate("it falls back in the vacuum,\nfrom emaxpos over eopreg",
                xy=(EMAXPOS + 0.5 * EOPREG, 0.05), xytext=(0.70, 0.80), fontsize=8,
                ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=style.ink(), lw=0.8))
    ax.text(-0.22, -0.02, "slope eamp", ha="left", va="bottom", fontsize=8,
            color=style.color(0), rotation=38)
    arrow(ax, (1.02, -1.08), (1.32, -1.08), style.color(2))
    ax.text(0.99, -1.08, r"the field $\mathbf{E}$", ha="right", va="center", fontsize=8,
            color=style.color(2))
    arrow(ax, (-0.12, -1.08), (-0.42, -1.08), style.color(1))
    ax.text(-0.09, -1.08, "force on the electrons", ha="left", va="center",
            fontsize=8, color=style.color(1))
    ax.set_title("a molecule or a slab: a saw-tooth", fontsize=10)
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(-1.25, 0.95)
    ax.set_xlabel(r"$z$, in units of the cell")
    ax.set_ylabel("potential energy of an electron")
    ax.set_xticks([-0.5, 0, 0.5, 1.0, 1.5])
    ax.set_yticks([])


def no_vacuum(ax):
    z = np.linspace(-0.5, 1.5, 200)
    ax.plot(z, 0.9 * (z - 0.5), color=style.color(0), ls="--")
    atoms(ax, np.arange(-0.375, 1.5, 0.25), -0.78, style.ink2())
    ax.plot([-0.5, 1.5], [-0.78, -0.78], color=style.ink2(), lw=1.0, zorder=2)
    cell_edges(ax, -0.85, 0.62)
    ax.text(-0.45, 0.50, r"$e\,\mathbf{E}\cdot\mathbf{r}$ is not periodic," "\n"
            "and there is no vacuum\nto fall back in", ha="left", va="center", fontsize=8)
    # the string of k-points of the electric enthalpy
    y0 = -0.30
    kpts = np.linspace(0.55, 1.42, 6)
    ax.plot(kpts, np.full(6, y0), "-", color=style.ink2(), lw=0.9, zorder=2)
    ax.plot(kpts, np.full(6, y0), "o", color=style.color(4), ms=6, zorder=3)
    ax.plot([kpts[2]], [y0], "o", color=style.color(4), ms=10, mfc="none", zorder=3)
    for a, b in ((2, 1), (2, 3)):
        ax.annotate("", xy=(kpts[b], y0 + 0.07), xytext=(kpts[a], y0 + 0.07),
                    arrowprops=dict(arrowstyle="->", color=style.ink(), lw=0.9,
                                    connectionstyle="arc3,rad=%.1f" % (0.6 if b > a else -0.6)))
    ax.text(0.985, y0 - 0.10, r"a string of k-points along $\mathbf{E}$:" "\n"
            r"$-\Omega\,\mathbf{E}\cdot\mathbf{P}$ couples each one to its two neighbours",
            ha="center", va="top", fontsize=8)
    ax.set_title("a crystal: the Berry phase", fontsize=10)
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(-1.25, 0.95)
    ax.set_xlabel(r"$z$, in units of the cell")
    ax.set_xticks([-0.5, 0, 0.5, 1.0, 1.5])
    ax.set_yticks([])


def draw():
    fig, (a, b) = style.figure(2)
    with_vacuum(a)
    no_vacuum(b)
    fig.tight_layout()
    return fig


style.main(draw)
