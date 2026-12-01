"""The force on B in a buckled hBN layer against the height of the cell, with and without the cutoff."""
import numpy as np
import style

d = np.load("data.npz")


def draw():
    fig, (a, b) = style.figure(2)
    x = 1.0 / d["height"]
    a.plot(x, d["force_3d"] * 1e3, "o-", color=style.color(0), label="3D Coulomb interaction")
    a.plot(x, d["force_cut"] * 1e3, "s-", color=style.color(1), label="2D cutoff")
    a.set_xlim(left=0.0)
    a.set_xlabel(r"$1/c$ (1/bohr)")
    a.set_ylabel(r"$F_z$ on B (mRy/bohr)")
    a.legend(loc="lower left")
    b.plot(x, (d["energy_3d"] - d["energy_cut"]) * 1e3, "o-", color=style.color(2))
    b.set_xlim(left=0.0)
    b.set_xlabel(r"$1/c$ (1/bohr)")
    b.set_ylabel(r"$E_{\rm 3D} - E_{\rm cut}$ (mRy)")
    return fig


style.main(draw)
