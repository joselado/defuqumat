"""Sketch: unfolding a supercell, on a chain with one defect in every six sites.

A schematic, with no data.npz. The model is a ring of 240 sites with
first-neighbour hopping t, seen as 40 supercells of 6 sites. The weight of an
eigenstate on the plane wave of wavevector k of the one-site chain is the
square of its Fourier component at k. The maps are the sum of these weights
over the states, each with a Gaussian in energy, so they do not depend on how
the eigensolver mixes degenerate states. In the right panel one site of each
supercell has the onsite energy -1.5 t.
"""
import numpy as np
import style

CELL = 6                 # sites in a supercell
NCELLS = 40
DEFECT = -1.5            # onsite energy of the defect, in units of t
WIDTH = 0.05             # of the Gaussian in energy, in units of t


def spectral(onsite):
    m = CELL * NCELLS
    h = -(np.eye(m, k=1) + np.eye(m, k=-1))
    h[0, -1] = h[-1, 0] = -1.0
    h[np.arange(0, m, CELL), np.arange(0, m, CELL)] = onsite
    energies, states = np.linalg.eigh(h)
    weights = abs(np.fft.fft(states, axis=0)) ** 2 / m          # (k, state)
    assert np.allclose(weights.sum(axis=0), 1.0)
    e = np.linspace(-3.2, 2.6, 300)
    g = np.exp(-0.5 * ((e[:, None] - energies[None, :]) / WIDTH) ** 2)
    a = g @ weights.T / (WIDTH * np.sqrt(2 * np.pi))             # (energy, k)
    order = np.argsort(np.fft.fftfreq(m))
    return e, a[:, order]


def panel(ax, onsite, title):
    e, a = spectral(onsite)
    ax.imshow(a, origin="lower", aspect="auto", extent=(-1, 1, e[0], e[-1]),
              vmin=0.0, vmax=4.0, interpolation="nearest")
    k = np.linspace(-1.0, 1.0, 400)
    for shift in range(CELL):
        ax.plot(k, -2 * np.cos(np.pi * (k + 2 * shift / CELL)), color="white", lw=0.5,
                ls=":")
    for edge in (-1.0 / CELL, 1.0 / CELL):
        ax.axvline(edge, color="white", lw=0.8)
    ax.set_xlim(-1, 1)
    ax.set_xticks([-1, -1 / CELL, 1 / CELL, 1], [r"$-\pi/a$", "", "", r"$\pi/a$"])
    ax.set_xlabel(r"$k$ of the one-site chain")
    ax.set_title(title, fontsize=9)


def draw():
    fig, (a, b) = style.figure(2)
    panel(a, 0.0, "perfect chain, as a supercell of 6 sites")
    panel(b, DEFECT, "one defect in each supercell")
    a.set_ylabel(r"$E/t$")
    fig.tight_layout()
    return fig


style.main(draw)
