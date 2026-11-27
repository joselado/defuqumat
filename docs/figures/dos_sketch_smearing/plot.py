"""Sketch: the four smearings, as occupations of a metal and as broadened delta functions.

A schematic, with no data.npz. The formulas are those of wgauss in
defuqumat/scf/occupations.py (QE's Modules/wgauss.f90), with
x = (E_F - e) / degauss, positive for an occupied state. The delta function
of each is the derivative of its occupation with respect to x.
"""
import math
import numpy as np
import style

erf = np.vectorize(math.erf)


def occupation(x, kind):
    if kind == "gaussian":
        return 0.5 * (1.0 + erf(x))
    if kind == "m-p":                      # Methfessel-Paxton of order 1
        return 0.5 * (1.0 + erf(x)) + x * np.exp(-x**2) / (2.0 * np.sqrt(np.pi))
    if kind == "m-v":                      # Marzari-Vanderbilt, the cold smearing
        xp = x - 1.0 / np.sqrt(2.0)
        return 0.5 * erf(xp) + np.exp(-xp**2) / np.sqrt(2.0 * np.pi) + 0.5
    return 1.0 / (1.0 + np.exp(-x))        # Fermi-Dirac


def delta(x, kind):
    if kind == "gaussian":
        return np.exp(-x**2) / np.sqrt(np.pi)
    if kind == "m-p":
        return np.exp(-x**2) / np.sqrt(np.pi) * (1.5 - x**2)
    if kind == "m-v":
        xp = x - 1.0 / np.sqrt(2.0)
        return np.exp(-xp**2) / np.sqrt(np.pi) * (2.0 - np.sqrt(2.0) * x)
    return np.exp(-x) / (1.0 + np.exp(-x)) ** 2


KINDS = (("gaussian", "Gaussian"), ("m-p", "Methfessel-Paxton, order 1"),
         ("m-v", "Marzari-Vanderbilt"), ("f-d", "Fermi-Dirac"))


def draw():
    fig, (a, b) = style.figure(2)
    t = np.linspace(-4.0, 4.0, 801)                    # (e - E_F) / degauss
    step = 1e-5
    a.plot(t, (t < 0).astype(float), **style.reference(), label="no smearing")
    for n, (kind, name) in enumerate(KINDS):
        # the delta function is the derivative of the occupation
        slope = (occupation(-t + step, kind) - occupation(-t - step, kind)) / (2 * step)
        assert np.allclose(slope, delta(-t, kind), atol=1e-8)
        wide = np.linspace(-40.0, 40.0, 80001)
        assert abs(np.trapezoid(delta(wide, kind), wide) - 1.0) < 1e-6
        a.plot(t, occupation(-t, kind), color=style.color(n), label=name)
        b.plot(t, delta(-t, kind), color=style.color(n), label=name)
    for ax in (a, b):
        style.zero_line(ax)
        ax.set_xlim(-4, 4)
    a.axhline(1.0, color=style.ink2(), lw=0.8)
    a.set_ylim(-0.15, 1.6)
    a.set_xlabel(r"$(\varepsilon - E_F)\,/\,$degauss")
    a.set_ylabel("occupation")
    a.legend(loc="upper right", fontsize=8)
    b.set_xlabel(r"$(\varepsilon - E)\,/\,$degauss")
    b.set_ylabel(r"broadened $\delta(E - \varepsilon)$, in units of 1/degauss")
    return fig


style.main(draw)
