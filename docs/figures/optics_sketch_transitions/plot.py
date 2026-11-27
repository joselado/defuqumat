"""Sketch: vertical transitions between two bands, and the joint density of states.

A schematic, with no data.npz. The model is a chain with a valence band
E_v(k) = -E_g/2 - t_v (1 - cos k) and a conduction band
E_c(k) = +E_g/2 + t_c (1 - cos k). A photon carries almost no momentum, so
it takes an electron from E_v(k) to E_c(k) at the same k. The right panel is
the joint density of states, the number of k-points whose transition energy
E_c(k) - E_v(k) is the photon energy, with a Lorentzian of half width ETA.
"""
import numpy as np
from matplotlib.patches import FancyArrowPatch
import style

GAP, TV, TC = 1.0, 0.35, 0.65     # in units of the gap
ETA = 0.03


def bands(k):
    return -0.5 * GAP - TV * (1 - np.cos(k)), 0.5 * GAP + TC * (1 - np.cos(k))


def band_panel(ax):
    k = np.linspace(-np.pi, np.pi, 400)
    ev, ec = bands(k)
    ax.plot(k / np.pi, ev, color=style.color(0))
    ax.plot(k / np.pi, ec, color=style.color(1))
    ax.fill_between(k / np.pi, ev, -1.45, color=style.color(0), alpha=0.18, lw=0)
    for kk, col in ((0.0, style.color(2)), (0.45 * np.pi, style.ink2()),
                    (0.97 * np.pi, style.color(4))):
        a, b = bands(kk)
        ax.add_patch(FancyArrowPatch((kk / np.pi, a), (kk / np.pi, b), color=col,
                                     arrowstyle="-|>", mutation_scale=10, lw=1.5,
                                     shrinkA=1, shrinkB=1, zorder=4))
    ax.text(0.04, 0.0, r"$E_g$", ha="left", va="center", fontsize=10, color=style.color(2))
    ax.text(-0.95, 1.35, "empty", ha="left", va="center", fontsize=9, color=style.color(1))
    ax.text(-0.95, -1.36, "occupied", ha="left", va="center", fontsize=9, color=style.color(0))
    ax.text(-0.45, 0.25, "the photon gives\nno momentum:\n" r"$\mathbf{k}$ does not change",
            ha="center", va="center", fontsize=8)
    ax.set_xlabel(r"$k\,a/\pi$")
    ax.set_ylabel(r"energy, in units of $E_g$")
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1.45, 1.95)


def jdos_panel(ax):
    k = (np.arange(4000) + 0.5) / 4000 * 2 * np.pi - np.pi
    ev, ec = bands(k)
    w = np.linspace(0.5, 3.6, 800)
    jdos = np.mean(ETA / np.pi / ((w[:, None] - (ec - ev)[None, :]) ** 2 + ETA ** 2), axis=1)
    ax.plot(w, jdos, color=style.ink())
    ax.fill_between(w, jdos, 0, color=style.ink2(), alpha=0.15, lw=0)
    top = GAP + 2 * (TV + TC)
    ax.axvline(GAP, color=style.color(2), lw=1.0, ls="--")
    ax.axvline(top, color=style.color(4), lw=1.0, ls="--")
    ax.text(GAP - 0.05, 0.92 * jdos.max(), "nothing\nbelow\nthe gap", ha="right", va="top",
            fontsize=8)
    ax.text(0.5 * (GAP + top), 0.80 * jdos.max(),
            "peaks where the two\nbands are parallel", ha="center", va="top", fontsize=8)
    ax.set_xlabel(r"photon energy $\hbar\omega$, in units of $E_g$")
    ax.set_ylabel("joint density of states")
    ax.set_yticks([])
    ax.set_xlim(0.5, 3.6)
    ax.set_ylim(0, 1.05 * jdos.max())


def draw():
    fig, (a, b) = style.figure(2)
    band_panel(a)
    jdos_panel(b)
    fig.tight_layout()
    return fig


style.main(draw)
