"""Sketch: the current is the area of a window of states, and dI/dV is the density of states.

A schematic, with no data.npz. The density of states is the one of the
honeycomb lattice with first-neighbour hopping t, eps = +-t |1 + exp(i k.a_1)
+ exp(i k.a_2)|, on a mesh of 900 x 900 k-points, with a Gaussian of width
0.03 t. The current is its integral from the Fermi level to the bias.
"""
import numpy as np
import style

WIDTH = 0.03          # the Gaussian width, in units of t
BIAS = 1.45           # the bias of the shaded window, in units of t / e


def honeycomb_dos(energy):
    n = 900
    k1, k2 = np.meshgrid(np.arange(n) / n, np.arange(n) / n)
    eps = np.abs(1 + np.exp(2j * np.pi * k1) + np.exp(2j * np.pi * k2)).ravel()
    edges = np.linspace(-3.6, 3.6, 2881)                 # fine bins, 0.0025 t wide
    counts, _ = np.histogram(np.concatenate([eps, -eps]), bins=edges)
    centres = 0.5 * (edges[1:] + edges[:-1])
    kernel = np.exp(-((energy[:, None] - centres[None, :]) / WIDTH) ** 2)
    return kernel @ counts / (WIDTH * np.sqrt(np.pi)) / n ** 2


def draw():
    energy = np.linspace(-3.4, 3.4, 681)
    dos = honeycomb_dos(energy)
    step = energy[1] - energy[0]
    current = np.cumsum(dos) * step
    current -= np.interp(0.0, energy, current)            # I(0) = 0

    fig, (a, b) = style.figure(2)
    a.plot(energy, dos, color=style.color(0))
    window = (energy >= 0) & (energy <= BIAS)
    a.fill_between(energy[window], 0, dos[window], color=style.color(1), alpha=0.45, lw=0)
    a.axvline(0.0, color=style.ink2(), lw=0.8)
    a.axvline(BIAS, color=style.color(1), lw=1.0, ls="--")
    a.text(0.03, 1.02, r"$E_F$", ha="left", va="bottom", fontsize=9,
           transform=a.get_xaxis_transform())
    a.text(BIAS + 0.03, 1.02, r"$E_F + eV$", color=style.color(1), ha="left", va="bottom",
           fontsize=9, transform=a.get_xaxis_transform())
    a.text(1.95, 0.72, "the shaded\narea is $I(V)$", color=style.color(1), ha="left",
           va="center", fontsize=9, transform=a.get_xaxis_transform())
    a.set_xlim(-3.4, 3.4)
    a.set_ylim(0, None)
    a.set_xlabel(r"$E - E_F$  (units of $t$)")
    a.set_ylabel(r"$\rho(\mathbf{r}_{\rm tip}, E)$")
    a.set_yticks([])

    b.plot(energy, current / np.abs(current).max(), color=style.color(1), label=r"$I(V)$")
    b.plot(energy, dos / dos.max(), color=style.color(0), label=r"$\mathrm{d}I/\mathrm{d}V$")
    b.plot(BIAS, np.interp(BIAS, energy, current) / np.abs(current).max(), "o",
           color=style.color(1), ms=6, mec=style.ink(), mew=0.8, zorder=4)
    style.zero_line(b)
    b.axvline(0.0, color=style.ink2(), lw=0.8)
    b.set_xlim(-3.4, 3.4)
    b.set_xlabel(r"bias $eV$  (units of $t$)")
    b.set_ylabel("each divided by its maximum")
    b.legend(loc="upper left")
    fig.tight_layout()
    return fig


style.main(draw)
