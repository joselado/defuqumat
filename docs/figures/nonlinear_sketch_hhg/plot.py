"""Sketch: an electron driven along a band that is not a parabola gives harmonics.

A schematic, with no data.npz. One electron in the band E(k) = -cos(k a)
starts at k = 0. The field moves it as k(t) = K0 sin(w t), with
K0 = e E0 a / (hbar w), and its velocity is dE/dk = sin(k a). So
    v(t) = sin(K0 sin(w t)),
which is a sine for a small K0 and has only odd harmonics for any K0, with
the amplitudes 2 J_n(K0). The spectrum is |n w v_n|^2, as for the radiated
power of the page, over its value at n = 1. Here it comes from a Fourier
transform of v(t), with numpy only.
"""
import numpy as np
import style

WEAK, STRONG = 0.2, 1.7        # K0 = e E0 a / (hbar w), in units of 1/a


def band(ax):
    k = np.linspace(-np.pi, np.pi, 300)
    ax.plot(k / np.pi, -np.cos(k), color=style.ink())
    ax.plot(k / np.pi, -1 + 0.5 * k ** 2, **style.reference())
    ax.text(0.47, 1.05, "a parabola", ha="right", va="center", fontsize=8)
    for k0, color, y, text in ((WEAK, style.color(0), -1.22, "weak field"),
                               (STRONG, style.color(1), -1.48, "strong field")):
        ax.annotate("", xy=(-k0 / np.pi, y), xytext=(k0 / np.pi, y),
                    arrowprops=dict(arrowstyle="<->", color=color, lw=1.6,
                                    shrinkA=0, shrinkB=0))
        ax.text(k0 / np.pi + 0.04, y, text, ha="left", va="center", fontsize=8, color=color)
    ax.set_xlabel(r"$k\,a/\pi$")
    ax.set_ylabel(r"band energy $E(k)$")
    ax.set_yticks([])
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1.7, 1.25)


def velocity(ax):
    t = np.linspace(0, 2, 600)
    for k0, color in ((WEAK, style.color(0)), (STRONG, style.color(1))):
        v = np.sin(k0 * np.sin(2 * np.pi * t))
        ax.plot(t, v / np.abs(v).max(), color=color)
    ax.axhline(0, color=style.ink2(), lw=0.6)
    ax.set_xlabel("time, in periods of the light")
    ax.set_ylabel("velocity of the electron")
    ax.set_yticks([])
    ax.set_xticks([0, 1, 2])
    ax.set_xlim(0, 2)


def spectrum(ax):
    t = np.arange(512) / 512.0
    orders = np.arange(1, 14)
    for shift, k0, color, label in ((-0.18, WEAK, style.color(0), "weak field"),
                                    (+0.18, STRONG, style.color(1), "strong field")):
        c = np.abs(np.fft.rfft(np.sin(k0 * np.sin(2 * np.pi * t)))) / len(t)
        power = (orders * c[orders]) ** 2
        ax.bar(orders + shift, power / power[0], width=0.36, color=color, label=label)
    ax.set_yscale("log")
    ax.set_ylim(1e-9, 30)
    ax.set_xticks(orders[::2])
    ax.set_xlabel("harmonic order")
    ax.set_ylabel(r"$|\omega\,v(\omega)|^2$, over the fundamental")
    ax.legend(loc="upper right", fontsize=8)


def draw():
    fig, (a, b, c) = style.figure(3)
    band(a)
    velocity(b)
    spectrum(c)
    fig.tight_layout()
    return fig


style.main(draw)
