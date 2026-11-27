"""Sketch: how U opens a gap in a half-filled shell.

A schematic, with no data.npz. One orbital per atom holds one electron. Each
spin channel is a band with a semicircular density of states of half-width 1.
Without U the functional puts the majority band at -D/2 and the minority band
at +D/2, with D = 1.2 smaller than the band width, so the two overlap. The
Hubbard potential U (1/2 - n) moves each band by its own occupation, and the
occupations are found self-consistently. The Fermi level stays at zero by
symmetry.
"""
import numpy as np
import style

D = 1.2                          # the splitting without U, in half band widths
E = np.linspace(-1.0, 1.0, 4001)
DOS = 2.0 / np.pi * np.sqrt(1.0 - E**2)
FILLED = np.concatenate([[0.0], np.cumsum(0.5 * (DOS[1:] + DOS[:-1]) * np.diff(E))])


def majority_centre(u):
    """The centre of the majority band, self-consistent with its occupation."""
    n = 1.0
    for _ in range(500):
        centre = -0.5 * D - u * (n - 0.5)
        n = 0.5 * n + 0.5 * np.interp(-centre, E, FILLED)
    return centre


def dos_panel(ax, u, title):
    centre = majority_centre(u)
    for sign, shift, color in ((+1, centre, style.color(0)), (-1, -centre, style.color(1))):
        e = E + shift
        ax.plot(sign * DOS, e, color=color)
        ax.fill_betweenx(e, 0.0, sign * DOS, where=e <= 0.0, color=color, alpha=0.35, lw=0)
    ax.axhline(0.0, **style.reference())
    ax.text(0.72, 0.05, r"$E_F$", ha="right", va="bottom", fontsize=10)
    style.zero_line(ax, vertical=True)
    ax.text(0.97, 0.03, "majority", transform=ax.transAxes, ha="right",
            color=style.color(0), fontsize=9)
    ax.text(0.03, 0.03, "minority", transform=ax.transAxes, color=style.color(1),
            fontsize=9)
    ax.set_title(title, fontsize=10)
    ax.set_xlim(-0.75, 0.75)
    ax.set_ylim(-3.2, 3.2)
    ax.set_xticks([])
    ax.set_xlabel("density of states")
    return centre


def draw():
    fig, (a, b, c) = style.figure(3, gridspec_kw={"width_ratios": [1.0, 1.0, 1.25]})
    dos_panel(a, 0.0, "$U = 0$: the bands overlap, a metal")
    a.set_ylabel("$E$ (half band widths)")
    centre = dos_panel(b, 2.0, "$U = 2$: a gap")
    b.annotate("", xy=(0.5, -centre - 1.0), xytext=(0.5, centre + 1.0),
               arrowprops=dict(arrowstyle="<->", color=style.ink(), lw=0.9, shrinkA=0,
                               shrinkB=0))
    b.text(0.54, -0.35, "gap", ha="left", va="center", fontsize=9)
    b.set_yticklabels([])

    u = np.linspace(0.0, 3.0, 121)
    gap = np.array([max(0.0, -2.0 * majority_centre(x) - 2.0) for x in u])
    c.plot(u, gap, color=style.color(2))
    c.text(1.75, 0.80, "the gap is $D + U$\nminus the band width", ha="left", va="top",
           fontsize=9)
    c.text(0.4, 0.12, "a metal", ha="center", va="bottom", fontsize=9)
    c.set_xlim(0.0, 3.0)
    c.set_ylim(0.0, 2.4)
    c.set_xlabel("$U$ (half band widths)")
    c.set_ylabel("gap (half band widths)")
    fig.tight_layout()
    return fig


style.main(draw)
