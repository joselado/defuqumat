"""Sketch: the charge and the magnetization of an antiferromagnetic chain.

A schematic, with no data.npz. Two equal atoms per cell, at 0 and at c/2, with
opposite moments. The density of each atom is a Gaussian. The arrows of the
right panel are the two terms of F(l) = f (1 + exp(i pi l)) for the charge and
of F(l) = mu (1 - exp(i pi l)) for the magnetization, the magnetic part of the
neutron signal (the nuclei scatter neutrons on the even l as well).
"""
import numpy as np
from matplotlib.patches import FancyArrowPatch
import style

WIDTH = 0.10                    # the width of the density of one atom, in units of c
NATOMS = 6


def arrow(ax, start, end, color, lw=1.6, scale=10):
    ax.add_patch(FancyArrowPatch(start, end, color=color, arrowstyle="-|>",
                                 mutation_scale=scale, lw=lw, shrinkA=0, shrinkB=0,
                                 zorder=4))


def real_space(ax):
    sites = 0.5 * np.arange(-2, NATOMS + 2)               # in units of c
    signs = np.where(np.arange(-2, NATOMS + 2) % 2 == 0, 1.0, -1.0)
    z = np.linspace(-0.25, 0.5 * (NATOMS - 1) + 0.25, 600)
    shape = np.exp(-0.5 * ((z[:, None] - sites[None, :]) / WIDTH) ** 2)
    charge, moment = shape.sum(axis=1), (shape * signs).sum(axis=1)
    ax.plot(z, 0.9 * charge / charge.max() + 1.2, color=style.color(0))
    ax.plot(z, 0.9 * moment / moment.max() - 1.1, color=style.color(1))
    ax.plot([z[0], z[-1]], [-1.1, -1.1], color=style.ink2(), lw=0.6)
    ax.plot([z[0], z[-1]], [1.2, 1.2], color=style.ink2(), lw=0.6)
    for n in range(NATOMS):
        x, sign = 0.5 * n, 1.0 if n % 2 == 0 else -1.0
        ax.plot(x, 3.35, "o", color=style.ink2(), ms=6, zorder=2)
        arrow(ax, (x, 3.35 - 0.36 * sign), (x, 3.35 + 0.36 * sign), style.color(1))
    ax.text(z[0], 2.42, r"charge $\rho(z)$, the period is $c/2$", color=style.color(0),
            ha="left", va="bottom", fontsize=9)
    ax.text(z[0], 0.02, r"magnetization $m(z)$, the period is $c$", color=style.color(1),
            ha="left", va="bottom", fontsize=9)
    ax.annotate("", xy=(0.0, 4.05), xytext=(1.0, 4.05),
                arrowprops=dict(arrowstyle="|-|", color=style.ink(), lw=0.9,
                                mutation_scale=3, shrinkA=0, shrinkB=0))
    ax.text(0.5, 4.15, r"one cell, $c$", ha="center", va="bottom", fontsize=9)
    ax.set_xlim(z[0] - 0.05, z[-1] + 0.05)
    ax.set_ylim(-2.3, 4.7)
    ax.axis("off")


def pair(ax, x0, y0, second, color):
    """Two arrows head to tail: 1, then `second` (+1 or -1)."""
    ax.plot([x0 - 0.3, x0 + 2.3], [y0, y0], color=style.ink2(), lw=0.6, zorder=1)
    arrow(ax, (x0, y0 + 0.10), (x0 + 1.0, y0 + 0.10), color)
    arrow(ax, (x0 + 1.0, y0 - 0.10), (x0 + 1.0 + second, y0 - 0.10), color)
    total = 1.0 + second
    ax.text(x0 + 1.0, y0 - 0.42, "they cancel" if total == 0 else "they add",
            ha="center", va="top", fontsize=9)


def phasors(ax):
    columns = [(0.0, 1), (3.6, 2)]
    for x0, l in columns:
        phase = np.cos(np.pi * l)                           # exp(i pi l), a real number
        ax.text(x0 + 1.0, 3.5, r"$l = %d$" % l, ha="center", va="bottom", fontsize=10)
        pair(ax, x0, 2.3, phase, style.color(0))
        pair(ax, x0, 0.0, -phase, style.color(1))
    ax.text(-0.5, 3.0, r"X-rays:  $F = f\,(1 + e^{i\pi l})$", color=style.color(0),
            ha="left", va="bottom", fontsize=9)
    ax.text(-0.5, 0.7, r"the magnetic part:  $F = \mu\,(1 - e^{i\pi l})$", color=style.color(1),
            ha="left", va="bottom", fontsize=9)
    ax.text(-0.5, -1.35, r"the atom at $c/2$ has the phase $e^{i\pi l}$,"
            "\nand its moment has the opposite sign", ha="left", va="top", fontsize=9)
    ax.set_xlim(-0.8, 6.4)
    ax.set_ylim(-2.3, 4.7)
    ax.set_aspect("equal")
    ax.axis("off")


def draw():
    fig, (a, b) = style.figure(2, gridspec_kw={"width_ratios": [1.15, 1.0]})
    real_space(a)
    phasors(b)
    fig.tight_layout()
    return fig


style.main(draw)
