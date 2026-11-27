"""Sketch: the self-consistent loop, and why the new density is mixed with the old one.

A schematic, with no data.npz. The middle and the right panel are a model with
one number x in place of the density: the map x_out = F(x_in) falls with x_in,
as the Hartree potential makes it, and its slope at the fixed point is -1.6.
The plain iteration x -> F(x) and the mixed one x -> x + beta (F(x) - x) are
computed, not drawn.
"""
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import style

X_STAR = 0.5          # the fixed point
SLOPE = -1.6          # dF/dx at the fixed point
BETA = 0.4            # the mixing
START = 0.44
STEPS = 9


def F(x):
    """The model map: more charge in gives a more repulsive potential, so less charge out."""
    return X_STAR - 0.45 * np.tanh(-SLOPE / 0.45 * (x - X_STAR))


def iterate(beta):
    x = [START]
    for _ in range(STEPS):
        x.append(x[-1] + beta * (F(x[-1]) - x[-1]))
    return np.array(x)


def box(ax, xy, text, color):
    w, h = 1.55, 0.62
    ax.add_patch(FancyBboxPatch((xy[0] - w / 2, xy[1] - h / 2), w, h,
                                boxstyle="round,pad=0.04", fc="none", ec=color, lw=1.4))
    ax.text(*xy, text, ha="center", va="center", fontsize=9)


def link(ax, start, end, rad=-0.25):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=11, lw=1.2,
                                 color=style.ink(), connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=0, shrinkB=0))


def cycle(ax):
    top, right, bottom, left = (0.0, 1.45), (1.75, 0.0), (0.0, -1.45), (-1.75, 0.0)
    box(ax, top, "density\n" + r"$n_{\rm in}(\mathbf{r})$", style.color(0))
    box(ax, right, "potential\n" + r"$v_{\rm eff}[n_{\rm in}]$", style.ink2())
    box(ax, bottom, "states\n" + r"$\psi_{n\mathbf{k}},\ \varepsilon_{n\mathbf{k}}$",
        style.ink2())
    box(ax, left, "new density\n" + r"$n_{\rm out}(\mathbf{r})$", style.color(1))
    link(ax, (0.85, 1.38), (1.72, 0.40))
    link(ax, (1.72, -0.40), (0.85, -1.38))
    link(ax, (-0.85, -1.38), (-1.72, -0.40))
    link(ax, (-1.72, 0.40), (-0.85, 1.38))
    ax.text(1.62, 1.10, "Hartree, xc,\nions", ha="left", va="center", fontsize=8,
            color=style.ink2())
    ax.text(1.62, -1.10, "diagonalize\nat each $\\mathbf{k}$", ha="left", va="center",
            fontsize=8, color=style.ink2())
    ax.text(-1.62, -1.10, r"$\sum f_{n\mathbf{k}}|\psi_{n\mathbf{k}}|^2$", ha="right",
            va="center", fontsize=8, color=style.ink2())
    ax.text(-1.62, 1.10, "mix with\nthe old one", ha="right", va="center", fontsize=8,
            color=style.ink2())
    ax.text(0.0, 0.0, "stop when\n" + r"$n_{\rm out} = n_{\rm in}$", ha="center",
            va="center", fontsize=9)
    ax.add_patch(FancyArrowPatch((0.0, 2.55), (0.0, 1.82), arrowstyle="-|>",
                                 mutation_scale=11, lw=1.2, color=style.ink(),
                                 shrinkA=0, shrinkB=0))
    ax.text(0.0, 2.62, "start: a sum of atomic densities", ha="center", va="bottom",
            fontsize=8)
    ax.set_xlim(-3.1, 3.1)
    ax.set_ylim(-2.0, 3.0)
    ax.set_aspect("equal")
    ax.axis("off")


def cobweb(ax):
    x = np.linspace(0.0, 1.0, 300)
    ax.plot(x, F(x), color=style.ink(), label=r"$x_{\rm out} = F(x_{\rm in})$")
    ax.plot(x, x, **style.reference(), label=r"$x_{\rm out} = x_{\rm in}$")
    plain = iterate(1.0)
    web_x, web_y = [plain[0]], [plain[0]]
    for a, b in zip(plain[:-1], plain[1:]):
        web_x += [a, b]
        web_y += [b, b]
    ax.plot(web_x, web_y, color=style.color(1), lw=1.0, label="plain iteration")
    ax.plot(X_STAR, X_STAR, "o", color=style.color(0), ms=7, mec=style.ink(), mew=0.8,
            zorder=5)
    ax.annotate("fixed point", (X_STAR, X_STAR), (0.60, 0.94), fontsize=8,
                arrowprops=dict(arrowstyle="-", color=style.ink2(), lw=0.8))
    ax.plot(START, START, "o", color=style.color(1), ms=5, zorder=5, label="start")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel(r"$x_{\rm in}$ (the density that goes in)")
    ax.set_ylabel(r"$x_{\rm out}$ (the density that comes out)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8, ncol=2)


def history(ax):
    n = np.arange(STEPS + 1)
    ax.plot(n, iterate(1.0), "o-", color=style.color(1), label=r"plain, $\beta = 1$")
    ax.plot(n, iterate(BETA), "o-", color=style.color(0),
            label=r"mixed, $\beta = %g$" % BETA)
    ax.axhline(X_STAR, **style.reference())
    ax.set_xlabel("iteration")
    ax.set_ylabel(r"$x_{\rm in}$")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right", fontsize=8, ncol=2)


def draw():
    fig, (a, b, c) = style.figure(3, gridspec_kw={"width_ratios": [1.25, 1.0, 1.0]})
    cycle(a)
    cobweb(b)
    history(c)
    fig.tight_layout()
    return fig


style.main(draw)
