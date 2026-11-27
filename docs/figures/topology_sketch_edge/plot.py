"""Sketch: the edge states of a Chern insulator.

A schematic, with no data.npz. The model is two bands on a square lattice,

    h(k) = sin kx sigma_x + sin ky sigma_y + (m + cos kx + cos ky) sigma_z,

which has C = 0 for |m| > 2 and |C| = 1 for 0 < |m| < 2. The left and middle
panels are the levels of a ribbon of NY sites, open along y, against kx. The
Chern number of the lower band is computed on a mesh with the plaquette phases
of the page, and the direction of each edge state in the right panel is the
sign of its computed velocity dE/dkx.
"""
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle
import style

NY = 30
MASSES = (3.0, 1.0)
NK = 241
SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]])
SZ = np.array([[1, 0], [0, -1]], dtype=complex)


def bulk(kx, ky, m):
    return np.sin(kx) * SX + np.sin(ky) * SY + (m + np.cos(kx) + np.cos(ky)) * SZ


def chern(m, n=24):
    """The Chern number of the lower band: minus the sum of the plaquette phases, over 2 pi."""
    k = 2 * np.pi * np.arange(n) / n
    u = np.array([[np.linalg.eigh(bulk(kx, ky, m))[1][:, 0] for ky in k] for kx in k])
    link1 = np.einsum("ijs,ijs->ij", u.conj(), np.roll(u, -1, axis=0))
    link2 = np.einsum("ijs,ijs->ij", u.conj(), np.roll(u, -1, axis=1))
    product = link1 * np.roll(link2, -1, axis=0) / (np.roll(link1, -1, axis=1) * link2)
    return -np.angle(product).sum() / (2 * np.pi)


def ribbon(kx, m):
    """The ribbon Hamiltonian at kx: cos ky and sin ky become hops between rows."""
    onsite = np.sin(kx) * SX + (m + np.cos(kx)) * SZ
    hop = 0.5 * (SZ - 1j * SY)                      # the coefficient of exp(i ky)
    up = np.diag(np.ones(NY - 1), 1)                # row y couples to row y + 1
    return np.kron(np.eye(NY), onsite) + np.kron(up, hop) + np.kron(up.T, hop.conj().T)


def levels(m):
    k = np.linspace(-np.pi, np.pi, NK)
    energy, bottom, top = [], [], []
    for kx in k:
        w, v = np.linalg.eigh(ribbon(kx, m))
        weight = (np.abs(v) ** 2).reshape(NY, 2, -1).sum(axis=1)     # (row, state)
        energy.append(w)
        bottom.append(weight[:4].sum(axis=0))
        top.append(weight[-4:].sum(axis=0))
    return k, np.array(energy), np.array(bottom), np.array(top)


def edge_velocity(k, energy, weight):
    """The sign of dE/dkx of the state in the gap that lives on one edge."""
    slopes = []
    for band in range(energy.shape[1]):
        inside = (weight[:, band] > 0.6) & (np.abs(energy[:, band]) < 0.5)
        if inside.sum() > 3:
            slopes.append(np.polyfit(k[inside], energy[inside, band], 1)[0])
    assert slopes and all(np.sign(s) == np.sign(slopes[0]) for s in slopes), slopes
    return np.sign(slopes[0])


def spectrum(ax, m, c):
    k, energy, bottom, top = levels(m)
    for band in range(energy.shape[1]):
        ax.plot(k, energy[:, band], color=style.ink2(), lw=0.5, zorder=1)
        for weight, color in ((bottom, style.color(0)), (top, style.color(1))):
            edge = np.where(weight[:, band] > 0.6, energy[:, band], np.nan)
            ax.plot(k, edge, color=color, lw=2.4, zorder=3)
    ax.set_xlim(-np.pi, np.pi)
    ax.set_ylim(-3.2, 3.2)
    ax.set_xticks([-np.pi, 0, np.pi], [r"$-\pi$", "0", r"$\pi$"])
    ax.set_xlabel(r"$k_x$ along the ribbon")
    ax.set_title(r"$m = %g$,  $C = %d$" % (m, c), fontsize=10)
    return k, energy, bottom, top


def cartoon(ax, v_bottom, v_top):
    ax.add_patch(Rectangle((-2.0, -0.9), 4.0, 1.8, fc="none", ec=style.ink2(), lw=1.0))
    ax.text(0, 0, "gap in the bulk", ha="center", va="center", fontsize=9, color=style.ink2())
    for y, v, color, name in ((-0.9, v_bottom, style.color(0), "lower edge"),
                              (0.9, v_top, style.color(1), "upper edge")):
        inside = y - 0.22 * np.sign(y)
        for x0 in (-1.3, 0.0, 1.3):
            ax.add_patch(FancyArrowPatch((x0 - 0.45 * v, inside), (x0 + 0.45 * v, inside),
                                         color=color, arrowstyle="-|>", mutation_scale=12,
                                         lw=2.0, shrinkA=0, shrinkB=0))
        ax.text(0, y + 0.22 * np.sign(y), name + ", moves to %s$x$" % ("$+$" if v > 0 else "$-$"),
                ha="center", va="center", fontsize=9, color=color)
    ax.annotate("", xy=(2.6, 0.6), xytext=(2.6, -0.6),
                arrowprops=dict(arrowstyle="-|>", color=style.ink2(), lw=0.9))
    ax.text(2.72, 0.0, "$y$", ha="left", va="center", fontsize=9, color=style.ink2())
    ax.annotate("", xy=(0.6, -1.75), xytext=(-0.6, -1.75),
                arrowprops=dict(arrowstyle="-|>", color=style.ink2(), lw=0.9))
    ax.text(0.0, -1.85, "$x$", ha="center", va="top", fontsize=9, color=style.ink2())
    ax.set_xlim(-2.4, 3.0)
    ax.set_ylim(-2.3, 1.7)
    ax.set_aspect("equal")
    ax.axis("off")


CHERN = [chern(m) for m in MASSES]
assert abs(CHERN[0]) < 1e-9 and abs(abs(CHERN[1]) - 1) < 1e-9, CHERN


def draw():
    fig, (a, b, c) = style.figure(3, gridspec_kw={"width_ratios": [1.0, 1.0, 1.05]})
    k, energy, bottom, top = spectrum(a, MASSES[0], round(CHERN[0]))
    assert not ((bottom > 0.6) | (top > 0.6))[np.abs(energy) < 0.5].any(), "no edge state at C = 0"
    k, energy, bottom, top = spectrum(b, MASSES[1], round(CHERN[1]))
    a.set_ylabel("energy")
    v_bottom, v_top = edge_velocity(k, energy, bottom), edge_velocity(k, energy, top)
    assert v_bottom == -v_top
    cartoon(c, v_bottom, v_top)
    fig.tight_layout()
    return fig


style.main(draw)
