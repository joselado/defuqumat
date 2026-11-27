"""Sketch: why a crystal without inversion gives a second harmonic and a constant part.

A schematic, with no data.npz. The response is a polarization that follows
the field at once, P(E) = E + C2 E^2 without inversion and P(E) = E - C3 E^3
with inversion, in arbitrary units. For E = cos(w t),
    cos^2 = 1/2 + cos(2 w t) / 2,      cos^3 = (3 cos(w t) + cos(3 w t)) / 4,
so the first one has a constant part and a part at 2 w, and the second one
has only odd harmonics.
"""
import numpy as np
import style

C2, C3 = 0.45, 0.45


def response(ax):
    e = np.linspace(-1.25, 1.25, 200)
    ax.plot(e, e, **style.reference(), label="linear")
    ax.plot(e, e + C2 * e ** 2, color=style.color(1), label="no inversion")
    ax.plot(e, e - C3 * e ** 3, color=style.color(0), label="inversion")
    ax.axhline(0, color=style.ink2(), lw=0.6)
    ax.axvline(0, color=style.ink2(), lw=0.6)
    ax.set_xlabel(r"field $E$")
    ax.set_ylabel(r"polarization $P$")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.3, 2.0)
    ax.legend(loc="upper left", fontsize=8)
    ax.text(1.2, -1.2, r"inversion: $P(-E) = -P(E)$", ha="right", va="bottom", fontsize=8,
            color=style.color(0))


def in_time(ax):
    t = np.linspace(0, 2.0, 600)
    e = np.cos(2 * np.pi * t)
    ax.plot(t, e, **style.reference(), label="linear")
    ax.plot(t, e + C2 * e ** 2, color=style.color(1))
    ax.plot(t, e - C3 * e ** 3, color=style.color(0))
    ax.axhline(0, color=style.ink2(), lw=0.6)
    ax.axhline(0.5 * C2, color=style.color(1), lw=0.9, ls=":")
    ax.text(2.02, 0.5 * C2, "its mean\nis not zero", ha="left", va="center", fontsize=8,
            color=style.color(1))
    ax.set_xlabel(r"time, in periods of the light")
    ax.set_ylabel(r"$P(t)$")
    ax.set_yticks([])
    ax.set_xlim(0, 2.6)
    ax.set_xticks([0, 1, 2])
    ax.set_ylim(-1.3, 2.0)


def harmonics(ax):
    t = np.arange(256) / 256.0
    e = np.cos(2 * np.pi * t)
    width = 0.36
    for shift, signal, color, label in (
            (-0.5 * width, e + C2 * e ** 2, style.color(1), "no inversion"),
            (+0.5 * width, e - C3 * e ** 3, style.color(0), "inversion")):
        c = np.fft.rfft(signal) / len(t)
        size = np.abs(c[:5]) * np.array([1, 2, 2, 2, 2])     # the amplitude of cos(n w t)
        ax.bar(np.arange(5) + shift, size, width=width, color=color, label=label)
    ax.set_xticks(range(5))
    ax.set_xticklabels(["0", r"$\omega$", r"$2\omega$", r"$3\omega$", r"$4\omega$"])
    ax.set_yscale("log")
    ax.set_ylim(3e-3, 3.0)
    ax.set_ylabel("size of each harmonic")
    ax.text(0.0, 0.33, "a constant\npart", ha="center", va="bottom", fontsize=8,
            color=style.color(1))
    ax.text(2.0, 0.33, "second\nharmonic", ha="center", va="bottom", fontsize=8,
            color=style.color(1))
    ax.text(3.0, 0.17, "third\nharmonic", ha="center", va="bottom", fontsize=8,
            color=style.color(0))


def draw():
    fig, (a, b, c) = style.figure(3)
    response(a)
    in_time(b)
    harmonics(c)
    fig.tight_layout()
    return fig


style.main(draw)
