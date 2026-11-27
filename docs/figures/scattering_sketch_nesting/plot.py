"""Sketch: the gap at 2 k_F of a chain, nested Fermi surfaces, and N(q) in 1, 2, 3 dimensions.

A schematic, with no data.npz. Left: the band -2t cos(kc) at half filling, and
the two bands -+sqrt(eps^2 + V^2) that a potential of wavevector 2 k_F with
the Fourier component V gives (exact for this band, because eps(k + pi/c) =
-eps(k)). Right: the nesting function of the page,
N(q) = (1/N_k) sum_k g(k) g(k + q), with g a Gaussian of the same width at the
Fermi level, computed on a grid for the half-filled chain and for free
electrons in two and in three dimensions.
"""
import numpy as np
from matplotlib.patches import FancyArrowPatch
import style

V = 0.60            # the Fourier component of the potential, in units of t
SIGMA = 0.20        # the Gaussian width of the delta: 0.2 of the Fermi energy for the
                    # free electrons, and 0.2 of half the band width for the chain


def arrow(ax, start, end, color, lw=1.4, scale=10):
    ax.add_patch(FancyArrowPatch(start, end, color=color, arrowstyle="-|>",
                                 mutation_scale=scale, lw=lw, shrinkA=0, shrinkB=0,
                                 zorder=5))


def chain(ax):
    k = np.linspace(-1.0, 1.0, 801)                  # in units of pi / c
    eps = -2.0 * np.cos(np.pi * k)
    gapped = np.where(np.abs(k) < 0.5, -1.0, 1.0) * np.sqrt(eps ** 2 + V ** 2)
    inside, left, right = np.abs(k) < 0.5, k < -0.5, k > 0.5
    ax.plot(k, eps, **style.reference())
    for part in (inside, left, right):
        ax.plot(k[part], gapped[part], color=style.color(0))
    ax.fill_between(k[inside], eps[inside], gapped[inside], color=style.color(0),
                    alpha=0.45, lw=0)
    style.zero_line(ax)
    arrow(ax, (-0.5, 0.0), (0.5, 0.0), style.color(1))
    ax.text(0.0, 0.12, r"$q = 2k_F$", color=style.color(1), ha="center", va="bottom")
    ax.annotate("", xy=(0.58, -V), xytext=(0.58, V),
                arrowprops=dict(arrowstyle="<->", color=style.ink(), lw=0.9,
                                shrinkA=0, shrinkB=0))
    ax.text(0.63, -0.3, r"gap $2|V|$", ha="left", va="center", fontsize=9)
    ax.text(0.0, 1.75, "the occupied states\ngo down (shaded)", ha="center", va="top",
            fontsize=9)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1],
                  [r"$-\pi/c$", r"$-k_F$", "0", r"$k_F$", r"$\pi/c$"])
    ax.set_xlim(-1, 1)
    ax.set_xlabel(r"$k$")
    ax.set_ylabel(r"$\varepsilon(k) - E_F$  (units of $t$)")


def surfaces(ax):
    angle = np.linspace(0, 2 * np.pi, 721)
    # a circle, shifted by 2 k_F: the two touch at one point
    y0 = 1.45
    ax.plot(np.cos(angle), y0 + np.sin(angle), color=style.ink())
    ax.plot(2.0 + np.cos(angle), y0 + np.sin(angle), color=style.ink(), ls="--", lw=1.0)
    ax.plot(1.0, y0, "o", color=style.color(1), ms=6, zorder=5)
    arrow(ax, (0.0, y0), (2.0, y0), style.color(1), lw=1.2, scale=8)
    ax.text(0.5, y0 + 0.10, r"$\mathbf{q}$", color=style.color(1), ha="center",
            va="bottom", fontsize=10)
    ax.text(3.25, y0, "they touch\nat one point", ha="left", va="center", fontsize=9)
    # a Fermi surface with flat sides, |x|^6 + |y|^6 = 1, shifted by 2 k_F
    y1 = -1.45
    x = np.sign(np.cos(angle)) * np.abs(np.cos(angle)) ** (1 / 3)
    y = np.sign(np.sin(angle)) * np.abs(np.sin(angle)) ** (1 / 3)
    ax.plot(x, y1 + y, color=style.ink())
    ax.plot(2.0 + x, y1 + y, color=style.ink(), ls="--", lw=1.0)
    flat = np.linspace(-0.62, 0.62, 2)
    ax.plot([1.0, 1.0], y1 + flat, color=style.color(1), lw=4.0, solid_capstyle="butt",
            zorder=5)
    arrow(ax, (0.0, y1), (2.0, y1), style.color(1), lw=1.2, scale=8)
    ax.text(0.5, y1 + 0.10, r"$\mathbf{q}$", color=style.color(1), ha="center",
            va="bottom", fontsize=10)
    ax.text(3.25, y1, "the flat sides\nfall on each other", ha="left", va="center",
            fontsize=9)
    ax.text(-1.1, 2.75, r"a Fermi surface (line) and its copy shifted by $\mathbf{q}$ (dashed)",
            ha="left", va="bottom", fontsize=9)
    ax.set_xlim(-1.3, 5.4)
    ax.set_ylim(-2.75, 3.2)
    ax.set_aspect("equal")
    ax.axis("off")


def autocorrelation(g):
    """N(q) = (1/N_k) sum_k g(k) g(k + q) on a periodic grid, by two FFTs."""
    return np.fft.ifftn(np.abs(np.fft.fftn(g)) ** 2).real / g.size


def delta(energy):
    return np.exp(-(energy / SIGMA) ** 2) / (SIGMA * np.sqrt(np.pi))


def nesting(ax):
    # the chain at half filling: eps = -cos(k), E_F = 0, 2 k_F = pi
    n = 2000
    k = 2 * np.pi * np.arange(n) / n
    one = autocorrelation(delta(-np.cos(k)))
    ax.plot(k[: 3 * n // 4] / np.pi, one[: 3 * n // 4] / one[0], color=style.color(0),
            label="chain, half filling")
    # free electrons, eps = k^2 in units of E_F, so k_F = 1 and 2 k_F = 2
    for dim, m, k_color in ((2, 480, 1), (3, 160, 2)):
        axis = 6.4 * (np.arange(m) - m // 2) / m
        grids = np.meshgrid(*([axis] * dim), indexing="ij", sparse=True)
        g = delta(sum(x ** 2 for x in grids) - 1.0)
        full = autocorrelation(g)
        cut = full[(slice(0, m // 2),) + (0,) * (dim - 1)]       # along one axis
        q = 6.4 * np.arange(m // 2) / m
        ax.plot(q / 2.0, cut / cut[0], color=style.color(k_color),
                label="free electrons, %dD" % dim)
    ax.set_xlim(0, 1.4)
    ax.set_ylim(0, 1.45)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel(r"$q / 2k_F$")
    ax.set_ylabel(r"$N(q)/N(0)$")
    ax.legend(loc="upper right")


def draw():
    fig, (a, b, c) = style.figure(3, gridspec_kw={"width_ratios": [1.0, 1.15, 1.0]})
    chain(a)
    surfaces(b)
    nesting(c)
    fig.tight_layout()
    return fig


style.main(draw)
