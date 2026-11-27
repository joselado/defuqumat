"""Sketch: the Raman process, the spectrum it gives, and which modes take part.

A schematic, with no data.npz. Left: a photon of frequency omega_L takes the
crystal to a virtual level, below the electronic excitations, and a second
photon leaves. If the crystal is left with one phonon more, the photon has
omega_L - omega (Stokes). If it gives one phonon away, the photon has
omega_L + omega (anti-Stokes). Middle: the spectrum against the Raman shift.
The anti-Stokes line is drawn weaker by exp(-hbar omega / k_B T), here
exp(-2.5). Right: the polarizability against the coordinate Q of a mode. A
slope at Q = 0 makes the polarizability oscillate at omega. A curve that is
even in Q has no slope, and it oscillates at 2 omega only.
"""
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle
import style

VIRTUAL, PHONON = 3.0, 0.55              # the photon and the phonon, arbitrary units


def arrow(ax, start, end, color, lw=1.5):
    ax.add_patch(FancyArrowPatch(start, end, color=color, arrowstyle="-|>",
                                 mutation_scale=10, lw=lw, shrinkA=0, shrinkB=0,
                                 zorder=4))


def levels(ax):
    ax.plot([0.0, 4.2], [0.0, 0.0], color=style.ink(), lw=1.4)
    ax.plot([0.0, 4.2], [PHONON, PHONON], color=style.ink(), lw=1.4)
    ax.text(4.28, 0.0, "no phonon", ha="left", va="center", fontsize=8)
    ax.text(4.28, PHONON, "one phonon", ha="left", va="center", fontsize=8)
    ax.add_patch(Rectangle((0.0, 4.35), 4.2, 0.5, color=style.ink2(), alpha=0.3, lw=0))
    ax.text(2.1, 4.6, "electronic excitations", ha="center", va="center", fontsize=8)
    columns = ((0.7, 0.0, 0.0, style.ink2(), "Rayleigh", r"$\omega_L$"),
               (2.1, 0.0, PHONON, style.color(1), "Stokes", r"$\omega_L - \omega$"),
               (3.5, PHONON, 0.0, style.color(0), "anti-Stokes", r"$\omega_L + \omega$"))
    for x, start, end, color, name, label in columns:
        top = start + VIRTUAL
        ax.plot([x - 0.5, x + 0.5], [top, top], color=style.ink2(), lw=0.9, ls="--")
        arrow(ax, (x - 0.2, start), (x - 0.2, top), style.ink())
        arrow(ax, (x + 0.2, top), (x + 0.2, end), color)
        ax.text(x, -0.3, name, ha="center", va="top", fontsize=9, color=color)
        ax.text(x, -0.78, label, ha="center", va="top", fontsize=10, color=color)
    ax.text(0.7, VIRTUAL + 0.12, "virtual level", ha="center", va="bottom", fontsize=8,
            color=style.ink2())
    ax.set_xlim(-0.2, 5.6)
    ax.set_ylim(-1.3, 5.0)
    ax.axis("off")


def spectrum(ax):
    shift = np.linspace(-1.8, 1.8, 900)

    def line(centre, height, width=0.035):
        return height * width ** 2 / ((shift - centre) ** 2 + width ** 2)

    ax.plot(shift, line(0.0, 8.0), color=style.ink2())
    ax.plot(shift, line(1.0, 1.0), color=style.color(1))
    ax.plot(shift, line(-1.0, np.exp(-2.5)), color=style.color(0))
    ax.text(0.13, 1.38, "Rayleigh", ha="left", va="center", fontsize=9, color=style.ink2())
    ax.text(1.0, 1.05, "Stokes", ha="center", va="bottom", fontsize=9, color=style.color(1))
    ax.text(-1.05, 0.14, "anti-Stokes,\nweaker by\n" r"$e^{-\hbar\omega/k_BT}$",
            ha="center", va="bottom", fontsize=9, color=style.color(0))
    ax.set_xlim(-1.8, 1.8)
    ax.set_ylim(0.0, 1.5)
    ax.set_yticks([])
    ax.set_xlabel(r"Raman shift $(\omega_L - \omega_{\rm out})/\omega$")
    ax.set_ylabel("scattered intensity")


def polarizability(ax):
    q = np.linspace(-1.0, 1.0, 200)
    ax.axvspan(-0.45, 0.45, color=style.ink2(), alpha=0.15, lw=0)
    ax.plot(q, 1.0 + 0.45 * q, color=style.color(1),
            label="slope: Raman active,\na line at $\\omega$")
    ax.plot(q, 1.0 - 0.38 * q ** 2, color=style.color(0),
            label="no slope: silent,\nonly $2\\omega$ is left")
    ax.text(0.0, 1.5, "the mode\nmoves here", ha="center", va="center",
            fontsize=8, color=style.ink2())
    ax.axvline(0.0, color=style.ink2(), lw=0.8, ls=":")
    ax.legend(loc="upper left")
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(0.5, 2.15)
    ax.set_xticks([0.0])
    ax.set_xticklabels(["0"])
    ax.set_yticks([])
    ax.set_xlabel("coordinate of the mode $Q$")
    ax.set_ylabel(r"polarizability $\alpha(Q)$")


def draw():
    fig, (a, b, c) = style.figure(3, gridspec_kw={"width_ratios": [1.25, 1.0, 1.0]})
    levels(a)
    spectrum(b)
    polarizability(c)
    fig.tight_layout()
    return fig


style.main(draw)
