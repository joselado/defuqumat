"""Sketch: the density of states as a count of the levels of a k-mesh, with a broadening.

A schematic, with no data.npz. The left and the middle panel are the band of
a chain with first-neighbour hopping, E(k) = -2 t cos(k a). Its exact density
of states per site and per spin is 1 / (pi sqrt(4 t^2 - E^2)). The mesh has 32
k-points in the zone, 17 of them different, and each level is replaced by a
Gaussian. The right panel is free electrons in one, two and three dimensions.
"""
import numpy as np
import style

NK = 32                      # k-points in the whole zone
WIDTHS = (0.05, 0.30)        # standard deviation of the Gaussian, in units of t
EF = -0.8                    # the Fermi level of the drawing, in units of t


def band(ax):
    k = np.linspace(0.0, 1.0, 300)                     # in units of pi / a
    ax.plot(k, -2 * np.cos(np.pi * k), color=style.color(0))
    mesh = np.arange(NK // 2 + 1) / (NK // 2)
    levels = -2 * np.cos(np.pi * mesh)
    for x, e in zip(mesh, levels):
        ax.plot([x, 1.0], [e, e], color=style.ink2(), lw=0.5)
    ax.plot(mesh, levels, "o", color=style.color(0), ms=4, mec=style.ink(), mew=0.5, zorder=4)
    ax.axhline(EF, **style.reference())
    ax.text(0.03, EF + 0.08, r"$E_F$", ha="left", va="bottom", fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(-2.7, 2.7)
    ax.set_xticks([0, 1], ["0", r"$\pi/a$"])
    ax.set_xlabel(r"$k$ (the dots are the mesh)")
    ax.set_ylabel(r"$E/t$")


def dos(ax):
    e = np.linspace(-2.7, 2.7, 1081)
    inside = abs(e) < 1.999
    exact = np.zeros_like(e)
    exact[inside] = 1.0 / (np.pi * np.sqrt(4.0 - e[inside] ** 2))
    levels = -2 * np.cos(2 * np.pi * np.arange(NK) / NK)
    ax.plot(np.where(inside, exact, np.nan), e, color=style.ink(), lw=1.2, label="exact")
    for n, width in enumerate(WIDTHS):
        g = np.exp(-0.5 * ((e[:, None] - levels[None, :]) / width) ** 2)
        smeared = g.sum(axis=1) / (NK * width * np.sqrt(2 * np.pi))
        ax.plot(smeared, e, color=style.color(n + 1), lw=1.2,
                label=r"mesh, width %g $t$" % width)
        if n == 1:
            ax.fill_betweenx(e, 0.0, smeared, where=e <= EF, color=style.color(n + 1),
                             alpha=0.25, lw=0)
    ax.axhline(EF, **style.reference())
    ax.text(0.78, EF - 0.1, r"shaded: $N(E_F)$", ha="right", va="top", fontsize=8)
    ax.set_xlim(0, 0.8)
    ax.set_ylim(-2.7, 2.7)
    ax.set_yticklabels([])
    ax.set_xlabel(r"$D(E)$ (states per $t$, per site and spin)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8, ncol=3,
              columnspacing=1.0, handlelength=1.4)


def dimensions(ax):
    e = np.linspace(1e-3, 1.0, 400)
    ax.plot(e, 0.5 / np.sqrt(e), color=style.color(0), label=r"1D:  $E^{-1/2}$")
    ax.plot(e, np.ones_like(e), color=style.color(1), label="2D:  constant")
    ax.plot(e, 1.5 * np.sqrt(e), color=style.color(2), label=r"3D:  $E^{1/2}$")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 3)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xlabel(r"$E/E_F$ of free electrons")
    ax.set_ylabel(r"$D(E)\,E_F/N$")
    ax.legend(loc="upper right", fontsize=8)


def draw():
    fig, (a, b, c) = style.figure(3, gridspec_kw={"width_ratios": [0.8, 1.0, 1.0]})
    band(a)
    dos(b)
    dimensions(c)
    fig.tight_layout()
    return fig


style.main(draw)
