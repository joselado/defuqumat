"""Sketch: a delta function as a cut Chebyshev series, without and with the Jackson kernel.

A schematic, with no data.npz. The series of delta(x - x0) cut at N moments
is (g_0 + 2 sum_n g_n T_n(x0) T_n(x)) / (pi sqrt(1 - x^2)), with g_n = 1 for
the plain series and the Jackson factors of defuqumat/kpm/kernels.py
otherwise. The Gaussian has the standard deviation of the Jackson peak,
(pi / N) sqrt(1 - x0^2 + x0^2 / N).
"""
import numpy as np
import style

N = 40                                   # moments
X0 = 0.3                                 # the centre of the left panel
CENTRES = (-0.9, -0.6, 0.0, 0.6, 0.9)    # the centres of the right panel


def jackson(n_moments):
    n = np.arange(n_moments)
    q = np.pi / (n_moments + 1)
    return ((n_moments - n + 1) * np.cos(q * n) + np.sin(q * n) / np.tan(q)) / (n_moments + 1)


def series(x, x0, factors):
    n = np.arange(len(factors))
    weight = np.where(n == 0, 1.0, 2.0) * factors * np.cos(n * np.arccos(x0))
    total = (weight[None, :] * np.cos(n[None, :] * np.arccos(x)[:, None])).sum(axis=1)
    return total / (np.pi * np.sqrt(1.0 - x**2))


def sigma(x0):
    return (np.pi / N) * np.sqrt(1.0 - x0**2 + x0**2 / N)


def one_peak(ax):
    x = np.linspace(-0.999, 0.999, 2001)
    plain = series(x, X0, np.ones(N))
    smooth = series(x, X0, jackson(N))
    assert smooth.min() > -1e-12                       # the Jackson peak is positive
    assert abs(np.trapezoid(smooth, x) - 1.0) < 1e-3   # and it holds one state
    ax.plot(x, plain, color=style.color(1), lw=1.1, label="plain series")
    ax.plot(x, smooth, color=style.color(0), label="with the Jackson kernel")
    gauss = np.exp(-0.5 * ((x - X0) / sigma(X0)) ** 2) / (sigma(X0) * np.sqrt(2 * np.pi))
    ax.plot(x, gauss, **style.reference(), label="Gaussian of the same width")
    style.zero_line(ax)
    ax.set_xlim(-1, 1)
    ax.set_xlabel(r"rescaled energy $x = (E - c)/s$")
    ax.set_ylabel(r"series of $\delta(x - x_0)$, %d moments" % N)
    ax.legend(loc="upper left", fontsize=8)


def many_peaks(ax):
    x = np.linspace(-0.9995, 0.9995, 4001)
    for n, x0 in enumerate(CENTRES):
        ax.plot(x, series(x, x0, jackson(N)), color=style.color(n))
    edge = np.linspace(-0.98, 0.98, 400)
    ax.plot(edge, 1.0 / (sigma(edge) * np.sqrt(2 * np.pi)), **style.reference(),
            label=r"height of a Gaussian of width $\sigma(x_0)$")
    ax.set_xlim(-1, 1)
    ax.set_ylim(0, 14)
    ax.set_xlabel(r"rescaled energy $x$")
    ax.set_ylabel("the same peak at five energies")
    ax.legend(loc="upper center", fontsize=8)


def draw():
    fig, (a, b) = style.figure(2)
    one_peak(a)
    many_peaks(b)
    fig.tight_layout()
    return fig


style.main(draw)
