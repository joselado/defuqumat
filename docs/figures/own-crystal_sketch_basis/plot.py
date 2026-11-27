"""Sketch: the two numerical parameters, the cutoff of the plane waves and the k-mesh.

A schematic, with no data.npz. The left and the middle panel are a square
lattice in two dimensions. The mesh is the one of the code (monkhorst_pack in
defuqumat/system/kpoints.py): k = i / n, plus half a step with a shift, folded
into the zone, with the point -1/2 drawn at +1/2, which is the same point. The
right panel is the band energy of two chains on a mesh of
N k-points: a chain with one hopping at half filling, which is a metal, and a
chain with two alternating hoppings, 1.2 and 0.8, with its lower band full,
which is an insulator.
"""
import numpy as np
from matplotlib.patches import Circle, Polygon
import style

CUTS = (2.3, 3.4)        # sqrt(E_cut), in units of 2 pi / a
NMESH = 4


def sphere(ax):
    counts = [0, 0]
    for gx in range(-4, 5):
        for gy in range(-4, 5):
            r = np.hypot(gx, gy)
            if r < CUTS[0]:
                ax.add_patch(Circle((gx, gy), 0.14, color=style.color(0), lw=0, zorder=3))
                counts[0] += 1
            elif r < CUTS[1]:
                ax.add_patch(Circle((gx, gy), 0.14, color=style.color(1), lw=0, zorder=3))
            else:
                ax.add_patch(Circle((gx, gy), 0.05, color=style.ink2(), lw=0, zorder=2))
            counts[1] += r < CUTS[1]
    for n, cut in enumerate(CUTS):
        ax.add_patch(Circle((0, 0), cut, fill=False, ec=style.color(n), lw=1.4, zorder=1))
    ax.text(0.0, 4.75, r"$|\mathbf{k}+\mathbf{G}|^2 < E_{\rm cut}$, here at $\mathbf{k} = 0$",
            ha="center", va="bottom", fontsize=9)
    ax.text(0.0, -4.75, "%d plane waves, and %d with the larger cutoff" % tuple(counts),
            ha="center", va="top", fontsize=8)
    ax.set_xlim(-4.6, 4.6)
    ax.set_ylim(-5.5, 5.5)
    ax.set_aspect("equal")
    ax.axis("off")


def mesh(shift):
    k = np.arange(NMESH) / NMESH + shift / 2 / NMESH
    k = k - np.round(k)                                 # back into the zone
    return np.array([(x, y) for x in k for y in k])


def wedge_count(points):
    """How many points differ under the eight operations of the square and a lattice vector."""
    seen = set()
    for x, y in points:
        images = []
        for a, b in ((x, y), (y, x)):
            for sx in (1, -1):
                for sy in (1, -1):
                    p = np.array([sx * a, sy * b])
                    p = p - np.floor(p + 0.5 - 1e-9)   # fold, with -1/2 moved to +1/2
                    images.append(tuple(np.round(p, 6)))
        seen.add(min(images))
    return len(seen)


def kmesh(ax):
    ax.add_patch(Polygon([(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)], closed=True,
                         fill=False, ec=style.ink(), lw=1.2))
    ax.add_patch(Polygon([(0, 0), (0.5, 0), (0.5, 0.5)], closed=True, fc=style.ink2(),
                         alpha=0.25, lw=0))
    plain, shifted = mesh(0), mesh(1)
    ax.plot(plain[:, 0], plain[:, 1], "o", color=style.color(0), ms=7,
            label="%d x %d mesh: %d of %d points differ" % (NMESH, NMESH, wedge_count(plain),
                                                           len(plain)))
    ax.plot(shifted[:, 0], shifted[:, 1], "s", color=style.color(1), ms=6,
            label="shifted by half a step: %d of %d" % (wedge_count(shifted), len(shifted)))
    ax.text(0.02, -0.06, r"$\Gamma$", ha="left", va="top", fontsize=10)
    ax.annotate("wedge", (0.42, 0.08), (0.56, -0.2), fontsize=8, ha="left",
                arrowprops=dict(arrowstyle="-", color=style.ink2(), lw=0.8))
    ax.set_xlim(-0.62, 0.85)
    ax.set_ylim(-0.62, 0.95)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(loc="upper center", fontsize=8)


def metal(n):
    """Band energy per site and spin of -2 cos k at half filling, on n k-points."""
    e = -2 * np.cos(2 * np.pi * np.arange(n) / n)
    weight = np.where(e < -1e-12, 1.0, np.where(e > 1e-12, 0.0, 0.5))
    return (weight * e).sum() / n


def insulator(n):
    """Energy per cell and spin of the full lower band of the chain with hoppings 1.2 and 0.8."""
    k = 2 * np.pi * np.arange(n) / n
    return -np.sqrt(1.2**2 + 0.8**2 + 2 * 1.2 * 0.8 * np.cos(k)).sum() / n


def convergence(ax):
    n = np.arange(2, 41)
    ax.semilogy(n, [abs(metal(m) + 2 / np.pi) for m in n], "o-", ms=3, color=style.color(1),
                label="metal")
    exact = insulator(4096)
    ax.semilogy(n, [max(abs(insulator(m) - exact), 1e-17) for m in n], "o-", ms=3,
                color=style.color(0), label="insulator")
    ax.set_ylim(1e-15, 2)
    ax.set_xlim(2, 40)
    ax.set_xlabel("k-points $N$ of the mesh of a chain")
    ax.set_ylabel("error of the band energy (hopping)")
    ax.legend(loc="upper right", fontsize=8)


def draw():
    fig, (a, b, c) = style.figure(3, gridspec_kw={"width_ratios": [1.0, 1.0, 1.05]})
    sphere(a)
    kmesh(b)
    convergence(c)
    fig.tight_layout()
    return fig


style.main(draw)
