"""Sketch: the two parts of the optical conductivity of a metal.

A schematic, with no data.npz. The left panel has two bands of a chain, with
the Fermi level inside the lower one. The right panel is a model
conductivity: the Drude term w_p^2 gamma / (4 pi (gamma^2 + w^2)), which is
the real part of w_p^2 / (4 pi (gamma - i w)), plus one broadened interband
band that starts at the smallest vertical transition from an occupied state.
"""
import numpy as np
from matplotlib.patches import FancyArrowPatch
import style

EF = -0.35
GAMMA = 0.12
WP2 = 4.0 * np.pi * 0.5       # the Drude weight, so that sigma(0) = 0.5 / GAMMA


def lower(k):
    return -np.cos(k)


def upper(k):
    return 2.2 + 0.4 * np.cos(k)


def band_panel(ax):
    k = np.linspace(-np.pi, np.pi, 400)
    ax.plot(k / np.pi, lower(k), color=style.color(0))
    ax.plot(k / np.pi, upper(k), color=style.color(1))
    occupied = lower(k) < EF
    ax.plot(np.where(occupied, k / np.pi, np.nan), lower(k), color=style.color(0), lw=4,
            alpha=0.45)
    ax.axhline(EF, color=style.ink2(), lw=0.9, ls="--")
    ax.text(0.97, EF + 0.06, r"$E_F$", ha="right", va="bottom", fontsize=10)
    kf = np.arccos(-EF)
    # intraband: along the band, at the Fermi level
    ax.add_patch(FancyArrowPatch(((kf - 0.22) / np.pi, lower(kf - 0.22)),
                                 ((kf + 0.25) / np.pi, lower(kf + 0.25)),
                                 color=style.color(2), arrowstyle="<|-|>", mutation_scale=9,
                                 lw=1.6, shrinkA=0, shrinkB=0, zorder=4))
    ax.text(kf / np.pi + 0.10, EF - 0.18, "inside one band,\nat the Fermi level:\nthe Drude term",
            ha="left", va="top", fontsize=8, color=style.color(2))
    # interband: vertical, from an occupied state
    k0 = -0.25 * np.pi
    ax.add_patch(FancyArrowPatch((k0 / np.pi, lower(k0)), (k0 / np.pi, upper(k0)),
                                 color=style.color(4), arrowstyle="-|>", mutation_scale=10,
                                 lw=1.5, shrinkA=1, shrinkB=1, zorder=4))
    ax.text(k0 / np.pi - 0.04, 1.0, "between\ntwo bands", ha="right", va="center", fontsize=8,
            color=style.color(4))
    ax.set_xlabel(r"$k\,a/\pi$")
    ax.set_ylabel("energy")
    ax.set_yticks([])
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1.2, 2.9)


def sigma_panel(ax):
    w = np.linspace(0.0, 4.2, 600)
    drude = WP2 * GAMMA / (4 * np.pi * (GAMMA ** 2 + w ** 2))
    k = (np.arange(4000) + 0.5) / 4000 * 2 * np.pi - np.pi
    k = k[lower(k) < EF]
    gap = upper(k) - lower(k)
    inter = 0.9 * np.mean(GAMMA / np.pi / ((w[:, None] - gap[None, :]) ** 2 + GAMMA ** 2),
                          axis=1)
    ax.plot(w, drude + inter, color=style.ink(), label="the sum")
    ax.fill_between(w, drude, 0, color=style.color(2), alpha=0.35, lw=0, label="Drude")
    ax.fill_between(w, inter, 0, color=style.color(4), alpha=0.35, lw=0, label="interband")
    ax.annotate("", xy=(0.0, 0.5 * drude[0]), xytext=(GAMMA, 0.5 * drude[0]),
                arrowprops=dict(arrowstyle="<->", color=style.ink(), lw=0.8,
                                shrinkA=0, shrinkB=0))
    ax.text(GAMMA + 0.06, 0.5 * drude[0], r"width $\gamma$", ha="left", va="center", fontsize=9)
    ax.text(0.55, 0.20 * drude[0], r"area $\omega_p^2/8$", ha="left", va="center",
            fontsize=9, color=style.color(2))
    ax.set_xlabel(r"$\hbar\omega$")
    ax.set_ylabel(r"$\mathrm{Re}\,\sigma_{xx}$")
    ax.set_xticks([0])
    ax.set_yticks([])
    ax.set_xlim(0, 4.2)
    ax.set_ylim(0, 1.05 * drude[0])
    ax.legend(loc="upper right")


def draw():
    fig, (a, b) = style.figure(2)
    band_panel(a)
    sigma_panel(b)
    fig.tight_layout()
    return fig


style.main(draw)
