"""Sketch: the shift current, the second harmonic and a high harmonic on two bands.

A schematic, with no data.npz. The bands are E = +-sqrt(D^2 + (W cos(k/2))^2),
a valence and a conduction band with the gap 2 D at the zone boundary. The
arrows are photons: a straight arrow up is a photon that is absorbed, a wavy
arrow down is a photon that comes out. In the middle panel the photon energy
is 0.4 of the gap, so two photons together are still below the gap. A dashed
level is not a state of the crystal.
"""
import numpy as np
from matplotlib.patches import FancyArrowPatch
import style

D, W = 0.5, 1.2


def bands(ax, k0=np.pi):
    k = np.linspace(0.2 * np.pi, 1.8 * np.pi, 300)
    e = np.sqrt(D ** 2 + (W * np.cos(0.5 * k)) ** 2)
    ax.plot(k, e, color=style.color(1))
    ax.plot(k, -e, color=style.color(0))
    ax.fill_between(k, -e, -1.55, color=style.color(0), alpha=0.15, lw=0)
    ax.set_xlim(0.2 * np.pi, 1.8 * np.pi)
    ax.set_ylim(-2.35, 2.0)
    ax.axis("off")


def photon_in(ax, x, y0, y1, color):
    ax.add_patch(FancyArrowPatch((x, y0), (x, y1), color=color, arrowstyle="-|>",
                                 mutation_scale=10, lw=1.6, shrinkA=0, shrinkB=0, zorder=4))


def photon_out(ax, x, y0, y1, color, waves=5):
    """A wavy arrow from y0 down to y1."""
    y = np.linspace(y0, y1 + 0.12, 200)
    ax.plot(x + 0.10 * np.sin(2 * np.pi * waves * (y - y0) / (y1 - y0)), y, color=color,
            lw=1.4, zorder=4)
    ax.add_patch(FancyArrowPatch((x, y1 + 0.13), (x, y1), color=color, arrowstyle="-|>",
                                 mutation_scale=10, lw=1.4, shrinkA=0, shrinkB=0, zorder=4))


def shift_current(ax):
    bands(ax)
    photon_in(ax, np.pi, -D, D, style.color(2))
    ax.text(np.pi + 0.18, 0.0, r"$\hbar\omega$", ha="left", va="center", fontsize=10,
            color=style.color(2))
    ax.plot([np.pi], [D], "o", color=style.color(1), ms=6, zorder=5)
    ax.plot([np.pi], [-D], "o", color=style.color(0), ms=6, mfc="none", zorder=5)
    # in real space: the electron is born away from the hole
    y = -2.0
    ax.plot([1.6, 4.7], [y, y], color=style.ink2(), lw=0.8)
    ax.plot([2.4], [y], "o", color=style.color(0), ms=7, mfc="none")
    ax.plot([3.9], [y], "o", color=style.color(1), ms=7)
    ax.add_patch(FancyArrowPatch((2.55, y + 0.14), (3.75, y + 0.14), color=style.ink(),
                                 arrowstyle="-|>", mutation_scale=8, lw=1.0,
                                 shrinkA=0, shrinkB=0))
    ax.text(3.15, y + 0.2, "shift", ha="center", va="bottom", fontsize=8)
    ax.text(1.5, y, "in real\nspace", ha="right", va="center", fontsize=8, color=style.ink2())
    ax.set_title("shift current: light in, a direct current out", fontsize=9)
    ax.text(np.pi, 1.75, r"one photon is absorbed, $\hbar\omega \geq$ gap", ha="center",
            va="center", fontsize=8)


def second_harmonic(ax):
    bands(ax)
    w = 0.8 * D                      # 0.4 of the gap 2 D
    x = np.pi - 0.25
    ax.plot([x - 0.5, x + 0.5], [-D + w, -D + w], color=style.ink2(), lw=0.9, ls="--")
    ax.plot([x - 0.5, x + 0.5], [-D + 2 * w, -D + 2 * w], color=style.ink2(), lw=0.9, ls="--")
    photon_in(ax, x, -D, -D + w, style.color(2))
    photon_in(ax, x, -D + w, -D + 2 * w, style.color(2))
    photon_out(ax, x + 1.0, -D + 2 * w, -D, style.color(4))
    ax.text(x - 0.15, -D + 0.5 * w, r"$\hbar\omega$", ha="right", va="center", fontsize=10,
            color=style.color(2))
    ax.text(x - 0.15, -D + 1.5 * w, r"$\hbar\omega$", ha="right", va="center", fontsize=10,
            color=style.color(2))
    ax.text(x + 1.2, 0.1, r"$2\hbar\omega$", ha="left", va="center", fontsize=10,
            color=style.color(4))
    ax.set_title("second harmonic: two photons in, one out", fontsize=9)
    ax.text(np.pi, 1.75, r"nothing has to be absorbed: $2\hbar\omega <$ gap", ha="center",
            va="center", fontsize=8)
    ax.text(np.pi, -2.0, r"large when $\hbar\omega$ or $2\hbar\omega$" "\n"
            "is a transition energy", ha="center", va="center", fontsize=8)


def high_harmonic(ax):
    bands(ax)
    # the field takes an electron across the gap, then drives it along the band
    photon_in(ax, np.pi, -D, D, style.ink2())
    k1 = np.pi + 1.7
    e1 = np.sqrt(D ** 2 + (W * np.cos(0.5 * k1)) ** 2)
    path = np.linspace(np.pi, k1, 30)
    ax.plot(path, np.sqrt(D ** 2 + (W * np.cos(0.5 * path)) ** 2) + 0.09, color=style.color(2),
            lw=1.6)
    ax.add_patch(FancyArrowPatch((path[-2], np.sqrt(D ** 2 + (W * np.cos(0.5 * path[-2])) ** 2)
                                  + 0.09), (k1, e1 + 0.09), color=style.color(2),
                                 arrowstyle="-|>", mutation_scale=10, lw=1.6,
                                 shrinkA=0, shrinkB=0, zorder=4))
    ax.plot(path, -np.sqrt(D ** 2 + (W * np.cos(0.5 * path)) ** 2) - 0.09,
            color=style.color(2), lw=1.6)
    ax.text(np.pi + 0.85, 1.25, r"$\mathbf{k} + \mathbf{A}(t)/c$", ha="center", va="center",
            fontsize=9, color=style.color(2))
    photon_out(ax, k1, e1, -e1, style.color(4), waves=9)
    ax.text(k1 - 0.17, 0.0, r"$n\hbar\omega$", ha="right", va="center", fontsize=10,
            color=style.color(4))
    ax.text(np.pi - 0.15, 0.0, "strong\nfield", ha="right", va="center", fontsize=8,
            color=style.ink2())
    ax.set_title("high harmonics: a strong field, many photons out", fontsize=9)
    ax.text(np.pi, 1.75, "the electron and the hole move along the bands", ha="center",
            va="center", fontsize=8)
    ax.text(np.pi, -2.0, "the pair gives back its energy\nfar from the band edge",
            ha="center", va="center", fontsize=8)


def draw():
    fig, (a, b, c) = style.figure(3)
    shift_current(a)
    second_harmonic(b)
    high_harmonic(c)
    fig.tight_layout()
    return fig


style.main(draw)
