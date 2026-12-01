"""The energy of a buckled hBN layer against the height of the cell, with and without the cutoff."""
import numpy as np
import style

d = np.load("data.npz")
RY = 13605.693  # meV


def draw():
    fig, ax = style.figure()
    reference = d["energy_cut"][-1]
    ax.plot(1.0 / d["height"], (d["energy_3d"] - reference) * RY, "o-",
            color=style.color(0), label="3D Coulomb interaction")
    ax.plot(1.0 / d["height"], (d["energy_cut"] - reference) * RY, "s-",
            color=style.color(1), label="2D cutoff (assume_isolated = '2D')")
    ax.set_xlim(left=0.0)
    ax.set_xlabel(r"$1/c$ (1/bohr), $c$ the height of the cell")
    ax.set_ylabel(r"$E - E_{\rm cut}(c = 48)$ (meV)")
    ax.legend(loc="lower left")
    return fig


style.main(draw)
