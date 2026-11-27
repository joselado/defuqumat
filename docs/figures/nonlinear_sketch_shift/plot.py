"""Sketch: the valence and the conduction state of a chain sit at different places.

A schematic, with no data.npz. The model is a chain with two atoms per cell,
A at x = n and B at x = n + 1/2, with the onsite energies -DELTA and +DELTA,
and with the hoppings T1 inside the cell and T2 between cells (the Rice-Mele
chain). On a ring of N cells we build the Wannier function of each band as an
eigenvector of P exp(2 pi i x / N) P, with P the projector on the band, which
gives the most localized ones in one dimension. The centre of each is the
phase of its eigenvalue. Three chains are drawn:

    DELTA = 0, T1 != T2    inversion centre on the bond: the two centres agree
    DELTA != 0, T1 = T2    inversion centre on the atom: they are half a cell
                           apart, which is the same as minus half a cell
    DELTA != 0, T1 != T2   no inversion centre: a distance that has a direction
"""
import numpy as np
import style

N = 40
CASES = ((0.0, 1.3, 0.7, "two bonds, one atom:\ninversion centre on the bond"),
         (0.6, 1.0, 1.0, "two atoms, one bond:\ninversion centre on the atom"),
         (0.6, 1.3, 0.7, "two atoms and two bonds:\nno inversion centre"))


def wannier(delta, t1, t2):
    """(x, |w_v|^2, centre_v, |w_c|^2, centre_c) near the middle of the ring."""
    x = 0.5 * np.arange(2 * N)                    # A at n, B at n + 1/2
    h = np.zeros((2 * N, 2 * N))
    for n in range(N):
        a, b, a_next = 2 * n, 2 * n + 1, (2 * n + 2) % (2 * N)
        h[a, a], h[b, b] = -delta, delta
        h[a, b] = h[b, a] = -t1
        h[b, a_next] = h[a_next, b] = -t2
    _, states = np.linalg.eigh(h)
    phase = np.exp(2j * np.pi * x / N)
    out = []
    for band in (states[:, :N], states[:, N:]):
        values, vectors = np.linalg.eig(band.conj().T @ (phase[:, None] * band))
        centres = (np.angle(values) * N / (2 * np.pi)) % N
        pick = np.argmin(np.abs(centres - 0.5 * N))
        out += [np.abs(band @ vectors[:, pick]) ** 2, centres[pick]]
    return (x,) + tuple(out)


def panel(ax, delta, t1, t2, title):
    x, wv, cv, wc, cc = wannier(delta, t1, t2)
    origin = np.floor(cv + 1e-6)
    x = x - origin
    cv, cc = cv - origin, cc - origin
    keep = np.abs(x - 0.5) < 2.3
    width = 0.17
    ax.bar(x[keep] - 0.5 * width, wv[keep], width=width, color=style.color(0),
           label="valence")
    ax.bar(x[keep] + 0.5 * width, wc[keep], width=width, color=style.color(1),
           label="conduction")
    top = 1.08 * max(wv.max(), wc.max())
    ax.plot([cv, cv], [0, top], color=style.color(0), lw=1.0, ls="--")
    ax.plot([cc, cc], [0, top], color=style.color(1), lw=1.0, ls="--")
    # the chain under the axis: atoms and bonds
    y = -0.16 * top
    for n in range(-2, 3):
        ax.plot([n, n + 0.5], [y, y], color=style.ink2(), lw=1.0 + 2.2 * (t1 - 0.7), zorder=1)
        ax.plot([n + 0.5, n + 1.0], [y, y], color=style.ink2(), lw=1.0 + 2.2 * (t2 - 0.7),
                zorder=1)
    sites = np.arange(-2, 3.01, 0.5)
    is_a = np.isclose(sites % 1.0, 0.0)
    ax.plot(sites[is_a], np.full(is_a.sum(), y), "o", color=style.ink(), ms=7, zorder=2)
    ax.plot(sites[~is_a], np.full((~is_a).sum(), y), "o", color=style.ink(),
            ms=7 if delta == 0 else 4, zorder=2)
    distance = cc - cv
    ax.text(0.5, 1.22 * top, title, ha="center", va="bottom", fontsize=8)
    ax.text(0.5, 1.10 * top, "distance of the centres: %+.2f a" % distance if delta and t1 != t2
            else ("distance: 0" if abs(distance) < 1e-6 else r"distance: $\pm a/2$"),
            ha="center", va="bottom", fontsize=8)
    ax.set_xlim(-1.9, 2.9)
    ax.set_ylim(-0.26 * top, 1.5 * top)
    ax.set_xlabel(r"$x/a$")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_position(("data", -0.26 * top))


def draw():
    fig, axes = style.figure(3)
    for ax, case in zip(axes, CASES):
        panel(ax, *case)
    axes[0].legend(loc="center left", fontsize=8)
    fig.tight_layout()
    return fig


style.main(draw)
