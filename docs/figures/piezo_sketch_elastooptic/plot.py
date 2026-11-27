"""Sketch: a sound wave is a grating for light, through the elasto-optic tensor.

A schematic, with no data.npz. A sound wave of wavevector q is a strain
x(z, t) = x0 cos(q z - W t). The elasto-optic tensor turns it into a change
of the inverse dielectric constant, p x, so the refractive index changes by
-n^3 p x / 2. Light that crosses this moving grating is diffracted with
k' = k +- q and w' = w +- W, which is Brillouin scattering.
"""
import numpy as np
from matplotlib.patches import FancyArrowPatch
import style


def arrow(ax, start, end, color, lw=1.6):
    ax.add_patch(FancyArrowPatch(start, end, color=color, arrowstyle="-|>",
                                 mutation_scale=11, lw=lw, shrinkA=0, shrinkB=0, zorder=4))


def grating(ax):
    z = np.linspace(0, 4, 400)
    strain = np.cos(2 * np.pi * z)
    ax.imshow(strain[:, None], extent=(0.0, 3.0, 0.0, 4.0), origin="lower", aspect="auto",
              cmap="RdBu_r", alpha=0.45, vmin=-1.6, vmax=1.6, zorder=0)
    ax.plot(3.25 + 0.3 * strain, z, color=style.ink(), lw=1.2)
    ax.plot([3.25, 3.25], [0, 4], color=style.ink2(), lw=0.6)
    ax.text(3.25, 4.08, r"strain $x(z)$", ha="center", va="bottom", fontsize=8)
    ax.annotate("", xy=(-0.25, 1.0), xytext=(-0.25, 2.0),
                arrowprops=dict(arrowstyle="|-|", color=style.ink(), lw=0.9,
                                mutation_scale=3, shrinkA=0, shrinkB=0))
    ax.text(-0.33, 1.5, r"$2\pi/q$", ha="right", va="center", fontsize=9)
    ax.text(1.5, 4.08, "stretched and compressed layers", ha="center", va="bottom",
            fontsize=8)
    # the light: in from the lower left, out to the upper left
    arrow(ax, (0.25, 0.9), (1.5, 2.0), style.color(2))
    arrow(ax, (1.5, 2.0), (2.75, 3.1), style.color(2), lw=1.0)
    arrow(ax, (1.5, 2.0), (2.75, 0.9), style.color(4))
    ax.text(0.5, 0.82, r"$\mathbf{k},\ \omega$", ha="left", va="top", fontsize=10,
            color=style.color(2))
    ax.text(2.7, 0.72, r"$\mathbf{k}' = \mathbf{k} \pm \mathbf{q}$" "\n"
            r"$\omega' = \omega \pm \Omega$", ha="right", va="top", fontsize=9,
            color=style.color(4))
    ax.set_xlim(-1.0, 3.7)
    ax.set_ylim(-0.3, 4.5)
    ax.axis("off")


def chain(ax):
    """The three steps from the strain to the scattered light."""
    steps = [(r"sound wave", r"strain $x_{kl}(\mathbf{r}, t)$"),
             (r"elasto-optic tensor", r"$\Delta(\varepsilon^{-1})_{ij} = p_{ijkl}\,x_{kl}$"),
             (r"a moving grating", r"$\Delta n = -\frac{1}{2}\,n^3\,p\,x$"),
             (r"Brillouin scattering", r"intensity $\propto p^2$")]
    for i, (name, formula) in enumerate(steps):
        y = 3.6 - 1.05 * i
        ax.text(0.0, y, name, ha="left", va="center", fontsize=9, color=style.ink2())
        ax.text(1.75, y, formula, ha="left", va="center", fontsize=10)
        if i < len(steps) - 1:
            arrow(ax, (0.5, y - 0.28), (0.5, y - 0.75), style.ink2(), lw=1.0)
    ax.set_xlim(-0.2, 4.6)
    ax.set_ylim(-0.3, 4.5)
    ax.axis("off")


def draw():
    fig, (a, b) = style.figure(2, gridspec_kw={"width_ratios": [1.0, 1.0]})
    grating(a)
    chain(b)
    fig.tight_layout()
    return fig


style.main(draw)
