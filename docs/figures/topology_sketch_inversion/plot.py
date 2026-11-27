"""Sketch: a band inversion, with the parities at the time-reversal-invariant momenta.

A schematic, with no data.npz. The model is one spin block of the
Bernevig-Hughes-Zhang model on a square lattice, with an even (s-like) and an
odd (p-like) orbital on each site:

    h(k) = A (sin kx sigma_x + sin ky sigma_y) + m(k) sigma_z,
    m(k) = M - 2 B (2 - cos kx - cos ky).

Inversion is sigma_z. The other spin block is the time-reversed copy, so each
band is a Kramers pair with one parity. The parities and nu are computed from
the model, and the script asserts the values that the titles quote.
"""
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import style

A, B = 1.0, 0.5
MASSES = (-1.2, 0.0, 1.2)
TITLES = ("normal order", "the gap closes", r"inverted at $\Gamma$")
TRIMS = {r"\Gamma": (0.0, 0.0), "X": (np.pi, 0.0), "Y": (0.0, np.pi), "M": (np.pi, np.pi)}
NPATH = 200


def h(kx, ky, mass):
    m = mass - 2 * B * (2 - np.cos(kx) - np.cos(ky))
    return np.array([[m, A * (np.sin(kx) - 1j * np.sin(ky))],
                     [A * (np.sin(kx) + 1j * np.sin(ky)), -m]])


def parity_of_the_occupied_band(k, mass):
    """The expectation value of sigma_z in the lower band, +1 or -1 at a TRIM."""
    vector = np.linalg.eigh(h(*k, mass))[1][:, 0]
    return float(np.real(np.vdot(vector, np.array([1, -1]) * vector)))


def path():
    """X, Gamma, M: the k-points and the distance along the path."""
    first = [(np.pi * (1 - t), 0.0) for t in np.linspace(0, 1, NPATH)]
    second = [(np.pi * t, np.pi * t) for t in np.linspace(0, 1, NPATH)[1:]]
    points = np.array(first + second)
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return points, np.concatenate([[0.0], np.cumsum(steps)])


def panel(ax, mass, title, cmap):
    points, x = path()
    energy, character = [], []
    for k in points:
        w, v = np.linalg.eigh(h(*k, mass))
        energy.append(w)
        character.append(np.real(np.sum(np.conj(v) * (np.array([1, -1])[:, None] * v), axis=0)))
    energy, character = np.array(energy), np.array(character)
    for band in range(2):
        xy = np.column_stack([x, energy[:, band]])
        segments = np.stack([xy[:-1], xy[1:]], axis=1)
        colors = 0.5 * (character[:-1, band] + character[1:, band])
        ax.add_collection(LineCollection(segments, array=colors, cmap=cmap, lw=2.2,
                                         clim=(-1, 1)))
    ticks = [x[0], x[NPATH - 1], x[-1]]
    for t in ticks:
        ax.axvline(t, color=style.ink2(), lw=0.6)
    ax.set_xticks(ticks, ["X", r"$\Gamma$", "M"])
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(-6.9, 6.9)
    ax.axhline(0.0, color=style.ink2(), lw=0.6, ls=":")
    deltas = {name: parity_of_the_occupied_band(k, mass) for name, k in TRIMS.items()}
    if mass != 0.0:
        assert all(abs(abs(d) - 1) < 1e-12 for d in deltas.values())
        nu = int(np.prod([round(d) for d in deltas.values()]) < 0)
        signs = "".join("(+)" if d > 0 else "(-)" for d in deltas.values())
        line = (r"$\delta_\Gamma\delta_X\delta_Y\delta_M = %s$,  $\nu = %d$" % (signs, nu))
        for t, name in zip(ticks, ("X", r"\Gamma", "M")):
            sign = "+" if deltas[name] > 0 else r"$-$"
            ax.text(t + (0.14 if name != "M" else -0.14), energy[np.argmin(abs(x - t)), 0] - 0.55,
                    sign, ha="left" if name != "M" else "right", va="top", fontsize=12,
                    fontweight="bold")
    else:
        nu = None
        line = r"$\nu$ is not defined"
    ax.set_title(title + "\n" + line, fontsize=10)
    return nu


def draw():
    cmap = LinearSegmentedColormap.from_list("parity", [style.color(1), style.color(0)])
    fig, axs = style.figure(3, sharey=True)
    nus = [panel(ax, mass, title, cmap) for ax, mass, title in zip(axs, MASSES, TITLES)]
    assert nus == [0, None, 1], nus
    axs[0].set_ylabel("energy (units of $A$)")
    axs[0].legend(handles=[Line2D([], [], color=style.color(0), lw=2.2, label="even (s-like)"),
                           Line2D([], [], color=style.color(1), lw=2.2, label="odd (p-like)")],
                  loc="upper center", ncol=1)
    fig.tight_layout()
    return fig


style.main(draw)
