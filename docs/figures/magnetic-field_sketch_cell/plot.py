"""Sketch: the magnetic cell with a cyclotron orbit, and the two Landau ladders.

A schematic, with no data.npz. The left panel is a hexagonal lattice at a flux
of p/q = 1/8 flux quanta per cell. The magnetic cell is q cells along a1. The
circle has the radius of the magnetic length, so its area is q/(2p) cells,
which the script asserts. The field is along a3, toward the reader, and the
electron turns counter-clockwise (H = (p + a)^2 gives dv/dt = 2 B z x v). The
arrows under the cell are the Landau gauge of the code,
a(r) = 2 pi (p/q) (b1 . r) b2. The other two panels are the levels of a Dirac
cone and of a parabolic band against the field.
"""
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Polygon
import style

P, Q = 1, 8
A1 = np.array([1.0, 0.0])
A2 = np.array([-0.5, np.sqrt(3) / 2])
B2 = np.array([0.0, 2 / np.sqrt(3)])          # a_i . b_j = delta_ij
AREA = A1[0] * A2[1] - A1[1] * A2[0]          # of one cell
ELL = np.sqrt(Q * AREA / (2 * np.pi * P))     # the magnetic length, from flux = B * area
assert abs(np.pi * ELL**2 / AREA - Q / (2 * P)) < 1e-12
assert abs(A2 @ B2 - 1) < 1e-12 and abs(A1 @ B2) < 1e-12


def cell(ax, origin, n1, **kwargs):
    corners = [origin, origin + n1 * A1, origin + n1 * A1 + A2, origin + A2]
    ax.add_patch(Polygon(corners, closed=True, fill=False, **kwargs))


def magnetic_cell(ax):
    for row in (-1, 0, 1):
        for j in range(Q):
            cell(ax, j * A1 + row * A2, 1, ec=style.ink2(), lw=0.5, alpha=0.6)
    cell(ax, np.zeros(2), Q, ec=style.ink(), lw=1.6)
    cell(ax, np.zeros(2), 1, ec=style.color(1), lw=1.6)
    ax.text(0.25, -0.12, "one cell", ha="center", va="top", fontsize=8, color=style.color(1))
    centre = 0.5 * (Q * A1 + A2)
    ax.add_patch(Circle(centre, ELL, fill=False, ec=style.color(0), lw=1.8, zorder=4))
    # the electron goes counter-clockwise when the field points to the reader
    for angle in (70.0, 250.0):
        t = np.deg2rad(angle)
        start = centre + ELL * np.array([np.cos(t - 0.12), np.sin(t - 0.12)])
        end = centre + ELL * np.array([np.cos(t + 0.12), np.sin(t + 0.12)])
        ax.add_patch(FancyArrowPatch(start, end, color=style.color(0), arrowstyle="-|>",
                                     mutation_scale=13, lw=0, shrinkA=0, shrinkB=0, zorder=5))
    ax.plot([centre[0], centre[0] + ELL], [centre[1], centre[1]], color=style.color(0), lw=0.9)
    ax.text(centre[0] + 0.5 * ELL, centre[1] + 0.06, r"$\ell_B$", ha="center", va="bottom",
            fontsize=10, color=style.color(0))
    ax.text(centre[0], centre[1] + ELL + 0.55,
            r"area $\pi\ell_B^2 = q/2p$ cells, here %g" % (np.pi * ELL**2 / AREA),
            ha="center", va="bottom", fontsize=9, color=style.color(0))
    # the field, toward the reader
    spot = np.array([Q - 0.9, 1.75])
    ax.add_patch(Circle(spot, 0.16, fill=False, ec=style.ink(), lw=1.2))
    ax.add_patch(Circle(spot, 0.05, color=style.ink(), lw=0))
    ax.text(spot[0] + 0.28, spot[1], r"$\mathbf{B}\parallel\mathbf{a}_3$", ha="left",
            va="center", fontsize=9)
    # the lattice vectors
    for vector, name in ((A1, r"$\mathbf{a}_1$"), (A2, r"$\mathbf{a}_2$")):
        base = np.array([-1.5, -1.6])
        ax.add_patch(FancyArrowPatch(base, base + vector, color=style.ink(), arrowstyle="-|>",
                                     mutation_scale=8, lw=1.0, shrinkA=0, shrinkB=0))
        ax.text(*(base + vector + (0.05, 0.12)), name, ha="center", va="bottom", fontsize=9)
    # the Landau gauge: along b2, and it grows with the coordinate along a1
    for j in range(1, Q + 1):
        base = (j - 0.5) * A1 + np.array([0.0, -1.75])
        length = 0.085 * (j - 0.5)
        ax.add_patch(FancyArrowPatch(base, base + length * B2, color=style.color(2),
                                     arrowstyle="-|>", mutation_scale=7, lw=1.2,
                                     shrinkA=0, shrinkB=0))
    ax.text(0.5 * Q, -1.9,
            r"$\mathbf{a}(\mathbf{r}) = 2\pi\,\frac{p}{q}\,(\mathbf{b}_1\cdot\mathbf{r})\,\mathbf{b}_2$",
            ha="center", va="top", fontsize=10, color=style.color(2))
    ax.text(0.5 * Q, -1.0, r"magnetic cell: $q = %d$ cells, flux $p/q = %d/%d$" % (Q, P, Q),
            ha="center", va="top", fontsize=9)
    ax.set_xlim(-1.9, Q + 0.6)
    ax.set_ylim(-2.75, 2.75)
    ax.set_aspect("equal")
    ax.axis("off")


def dirac(ax):
    b = np.linspace(0.0, 1.0, 300)
    for n in range(-4, 5):
        ax.plot(b, np.sign(n) * np.sqrt(abs(n) * b), color=style.color(0 if n else 1),
                lw=2.0 if n == 0 else 1.4)
        if n:
            ax.text(1.02, np.sign(n) * np.sqrt(abs(n)), "%d" % n, ha="left", va="center",
                    fontsize=8)
    ax.text(1.02, 0.0, "0", ha="left", va="center", fontsize=8, color=style.color(1))
    ax.set_xlim(0, 1.12)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xlabel(r"$B$")
    ax.set_ylabel(r"$E_n - E_D$")
    ax.set_title(r"Dirac cone: $\mathrm{sgn}(n)\sqrt{|n|B}$", fontsize=10)


def parabola(ax):
    b = np.linspace(0.0, 1.0, 300)
    for n in range(0, 5):
        ax.plot(b, (n + 0.5) * b, color=style.color(0), lw=1.4)
        ax.text(1.02, n + 0.5, "%d" % n, ha="left", va="center", fontsize=8)
    ax.set_xlim(0, 1.12)
    ax.set_ylim(0, None)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xlabel(r"$B$")
    ax.set_ylabel(r"$E_n$ above the band edge")
    ax.set_title(r"parabolic band: $(n+\frac{1}{2})\,\hbar\omega_c$", fontsize=10)


def draw():
    fig, (a, b, c) = style.figure(3, gridspec_kw={"width_ratios": [1.9, 1.0, 1.0]})
    magnetic_cell(a)
    dirac(b)
    parabola(c)
    fig.tight_layout()
    return fig


style.main(draw)
