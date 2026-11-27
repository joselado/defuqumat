"""Sketch: an applied potential over eight cells, the induced charge, and what is felt.

A schematic, with no data.npz. The two amplitudes, 20 mRy applied and 2 mRy
felt, are the printed output of the silicon run of the page. The potential is
the potential energy of an electron, so the electrons gather where it is low,
and the potential of the induced charge has the opposite sign.
"""
import numpy as np
import style

N = 8                 # unit cells in one period
APPLIED = 20.0        # mRy
FELT = 2.0            # mRy


def potentials(ax):
    x = np.linspace(0, N, 400)
    wave = np.cos(2 * np.pi * x / N)
    ax.plot(x, APPLIED * wave, color=style.color(0), label="applied, 20 mRy")
    ax.plot(x, (FELT - APPLIED) * wave, color=style.color(1),
            label="from the induced charge")
    ax.plot(x, FELT * wave, color=style.ink(), label="what an electron feels, 2 mRy")
    style.zero_line(ax)
    ax.set_xlim(0, N)
    ax.set_ylim(-24, 38)
    ax.set_xlabel(r"$x_1$ (unit cells)")
    ax.set_ylabel("potential (mRy)")
    ax.legend(loc="upper center")


def charge(ax):
    x = np.linspace(0, N, 400)
    induced = -np.cos(2 * np.pi * x / N)
    ax.plot(x, induced, color=style.color(1))
    ax.fill_between(x, 0, induced, where=induced > 0, color=style.color(1), alpha=0.35, lw=0)
    ax.fill_between(x, 0, induced, where=induced < 0, color=style.color(0), alpha=0.35, lw=0)
    style.zero_line(ax)
    ax.text(0.5 * N, 0.45, "more electrons\nwhere the potential is low", ha="center",
            va="center", fontsize=9)
    ax.text(0.9, -0.5, "fewer", ha="center", va="center", fontsize=9)
    ax.text(N - 0.9, -0.5, "fewer", ha="center", va="center", fontsize=9)
    ax.set_xlim(0, N)
    ax.set_ylim(-1.25, 1.6)
    ax.set_yticks([0])
    ax.set_xlabel(r"$x_1$ (unit cells)")
    ax.set_ylabel("induced electron density")


def draw():
    fig, (a, b) = style.figure(2)
    potentials(a)
    charge(b)
    fig.tight_layout()
    return fig


style.main(draw)
