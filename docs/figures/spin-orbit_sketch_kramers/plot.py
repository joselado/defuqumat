"""Sketch: Kramers pairs with and without an inversion centre.

A schematic, with no data.npz. With inversion every band is twice degenerate at
every k. Without it the simplest model is the Rashba Hamiltonian of a surface
with its normal along z,

    H = k^2 / 2m + alpha (k_y sigma_x - k_x sigma_y),

with the bands E = k^2 / 2m -+ alpha |k|. In the lower band the spin is
z x k / |k|, so it turns counter-clockwise on the outer circle, and it is the
opposite on the inner circle. The other sign of alpha exchanges the two senses.
"""
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch
import style

ALPHA = 0.55                     # in units where m = 1
LEVEL = 0.35                     # the energy of the cut of the right panel


def degenerate(ax):
    k = np.linspace(-1.5, 1.5, 201)
    ax.plot(k, 0.5 * k**2, color=style.ink())
    ax.plot(k, 0.5 * k**2, color=style.color(2), ls=(0, (4, 4)))
    ax.text(0.0, 0.92, "two states at every $k$", ha="center", fontsize=9)
    ax.text(0.0, 0.80, r"$E_\uparrow(\mathbf{k}) = E_\downarrow(\mathbf{k})$",
            ha="center", fontsize=10)
    ax.set_title("with an inversion centre", fontsize=10)


def rashba(ax):
    k = np.linspace(-1.5, 1.5, 301)
    lower, upper = style.color(0), style.color(1)
    ax.plot(k, 0.5 * k**2 - ALPHA * abs(k), color=lower)
    ax.plot(k, 0.5 * k**2 + ALPHA * abs(k), color=upper)
    ax.axhline(LEVEL, color=style.ink2(), lw=0.8, ls=":")
    ax.plot(0.0, 0.0, "o", color=style.ink(), ms=5, zorder=5)
    ax.text(0.0, 0.93, "the pair meets at $k = 0$", ha="center", fontsize=9)
    # along k_x the lower band has the spin along +y for k_x > 0, -y for k_x < 0
    ax.text(1.30, 0.02, "$+y$", ha="left", va="center", fontsize=9, color=lower)
    ax.text(-1.30, 0.02, "$-y$", ha="right", va="center", fontsize=9, color=lower)
    ax.text(0.50, 0.62, "$-y$", ha="right", va="center", fontsize=9, color=upper)
    ax.text(-0.50, 0.62, "$+y$", ha="left", va="center", fontsize=9, color=upper)
    ax.annotate("", xy=(ALPHA, -0.22), xytext=(-ALPHA, -0.22),
                arrowprops=dict(arrowstyle="<->", color=style.ink(), lw=0.9, shrinkA=0,
                                shrinkB=0))
    ax.text(0.0, -0.25, r"$2 m \alpha$", ha="center", va="top", fontsize=9)
    ax.set_title("without it: a Rashba pair", fontsize=10)


def texture(ax):
    root = np.sqrt(ALPHA**2 + 2 * LEVEL)
    for radius, sense, count, color in ((root + ALPHA, +1, 12, style.color(0)),  # lower
                                        (root - ALPHA, -1, 6, style.color(1))):  # upper
        ax.add_patch(Circle((0, 0), radius, fc="none", ec=color, lw=1.0, ls=":"))
        for t in np.linspace(0.0, 2 * np.pi, count + 1)[:-1]:
            centre = radius * np.array([np.cos(t), np.sin(t)])
            d = 0.24 * sense * np.array([-np.sin(t), np.cos(t)])
            ax.add_patch(FancyArrowPatch(centre - d, centre + d, color=color,
                                         arrowstyle="-|>", mutation_scale=10, lw=1.6,
                                         shrinkA=0, shrinkB=0, zorder=3))
    for a, b in (((-1.75, 0), (1.75, 0)), ((0, -1.75), (0, 1.75))):
        ax.plot(*zip(a, b), color=style.ink2(), lw=0.7, ls=":", zorder=1)
    ax.text(1.8, 0.0, r"$k_x$", ha="left", va="center", fontsize=10)
    ax.text(0.0, 1.8, r"$k_y$", ha="center", va="bottom", fontsize=10)
    ax.set_title("the spins at one energy", fontsize=10)
    ax.set_xlim(-2.1, 2.1)
    ax.set_ylim(-2.1, 2.1)
    ax.set_aspect("equal")
    ax.axis("off")


def draw():
    fig, (a, b, c) = style.figure(3, gridspec_kw={"width_ratios": [1.0, 1.0, 0.95]})
    degenerate(a)
    rashba(b)
    for ax in (a, b):
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-0.42, 1.05)
        ax.set_xticks([0.0], ["0"])
        ax.set_yticks([])
        ax.set_xlabel(r"$k_x$")
    a.set_ylabel(r"$E$")
    texture(c)
    fig.tight_layout()
    return fig


style.main(draw)
