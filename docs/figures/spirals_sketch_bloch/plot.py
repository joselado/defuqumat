"""Sketch: a spin spiral, its two plane-wave spheres, and why a spiral wins.

A schematic, with no data.npz. The right panel is the classical chain with
first and second neighbour exchange, E(q) = -J1 cos q - J2 cos 2q.
"""
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle, Wedge
import style

Q = 1.0                         # the angle between neighbours, in rad
NATOMS = 8
K = np.array([0.15, 0.25])      # the Bloch vector, in units of 2 pi / a
QVEC = np.array([0.90, 0.0])    # the spiral wavevector, same units
GCUT = 2.35                     # the radius of the sphere, sqrt(E_cut)
J2 = (0.0, -0.25, -0.6)         # second neighbour coupling, in units of J1


def moment(ax, x, y, angle, color, length=0.62):
    """An arrow of fixed length centred on (x, y), at an angle from the x axis."""
    dx, dy = 0.5 * length * np.cos(angle), 0.5 * length * np.sin(angle)
    ax.add_patch(FancyArrowPatch((x - dx, y - dy), (x + dx, y + dy), color=color,
                                 arrowstyle="-|>", mutation_scale=9, lw=1.5,
                                 shrinkA=0, shrinkB=0, zorder=3))


def chain(ax, y, angles):
    for n, angle in enumerate(angles):
        ax.add_patch(Circle((n, y), 0.10, color=style.ink2(), zorder=2))
        moment(ax, n, y, angle, style.color(0))
    ax.add_patch(Rectangle((2.5, y - 0.48), 1.0, 0.96, fill=False, ls="--",
                           lw=0.9, ec=style.ink2()))


def real_space(ax):
    n = np.arange(NATOMS)
    # the moment turns by -q n, the sense of the code (up at k + q/2)
    chain(ax, 1.55, 0.5 * np.pi - Q * n)
    ax.text(3.0, 2.18, "one cell", ha="center", va="bottom", fontsize=8,
            color=style.ink2())
    ax.text(-0.35, 2.55, "in the laboratory", ha="left", va="bottom", fontsize=9)
    wavelength = 2 * np.pi / Q
    ax.annotate("", xy=(0.0, 0.93), xytext=(wavelength, 0.93),
                arrowprops=dict(arrowstyle="|-|", color=style.ink(), lw=0.9,
                                mutation_scale=3, shrinkA=0, shrinkB=0))
    ax.text(0.5 * wavelength, 0.84,
            r"$2\pi/q = %.2f$ cells, not a multiple of the cell" % wavelength,
            ha="center", va="top", fontsize=8)
    chain(ax, -0.55, np.full(NATOMS, 0.5 * np.pi))
    ax.text(-0.35, 0.05, "in the frame that turns with the spins", ha="left",
            va="bottom", fontsize=9)
    ax.text(3.5, -1.15, "periodic again, one cell", ha="center", va="top", fontsize=8)
    ax.set_xlim(-0.6, NATOMS - 0.4)
    ax.set_ylim(-1.6, 3.0)
    ax.set_aspect("equal")
    ax.axis("off")


def spheres(ax):
    up, down = style.color(0), style.color(1)
    c_up, c_down = -(K + 0.5 * QVEC), -(K - 0.5 * QVEC)
    for gx in range(-3, 4):
        for gy in range(-3, 4):
            g = np.array([gx, gy], dtype=float)
            in_up = np.linalg.norm(g - c_up) < GCUT
            in_down = np.linalg.norm(g - c_down) < GCUT
            if in_up and in_down:
                ax.add_patch(Wedge(g, 0.13, 90, 270, color=up, lw=0, zorder=3))
                ax.add_patch(Wedge(g, 0.13, 270, 90, color=down, lw=0, zorder=3))
            elif in_up or in_down:
                ax.add_patch(Circle(g, 0.13, color=up if in_up else down, lw=0, zorder=3))
            else:
                ax.add_patch(Circle(g, 0.05, color=style.ink2(), lw=0, zorder=2))
    for centre, color in ((c_up, up), (c_down, down)):
        ax.add_patch(Circle(centre, GCUT, fill=False, ec=color, lw=1.4, zorder=1))
    ax.plot(*(-K), marker="x", color=style.ink(), ms=6, mew=1.4, zorder=5)
    ax.text(-K[0], -K[1] - 0.22, r"$-\mathbf{k}$", ha="center", va="top", fontsize=9)
    ax.add_patch(FancyArrowPatch(c_up + [0, 0.45], c_down + [0, 0.45], color=style.ink(),
                                 arrowstyle="-|>", mutation_scale=9, lw=1.2,
                                 shrinkA=0, shrinkB=0, zorder=5))
    ax.text(-K[0], -K[1] + 0.55, r"$\mathbf{q}$", ha="center", va="bottom", fontsize=10)
    ax.text(0.0, 3.55, r"up:  $|\mathbf{k}+\mathbf{q}/2+\mathbf{G}|^2 < E_{\rm cut}$",
            color=up, ha="center", va="bottom", fontsize=9)
    ax.text(0.0, -3.55, r"down:  $|\mathbf{k}-\mathbf{q}/2+\mathbf{G}|^2 < E_{\rm cut}$",
            color=down, ha="center", va="top", fontsize=9)
    ax.set_xlim(-3.7, 3.7)
    ax.set_ylim(-4.3, 4.3)
    ax.set_aspect("equal")
    ax.axis("off")


def energy(ax):
    q = np.linspace(0.0, np.pi, 400)
    for k, j2 in enumerate(J2):
        ax.plot(q, -np.cos(q) - j2 * np.cos(2 * q), color=style.color(k),
                label=r"$J_2/J_1 = %g$" % j2)
        q0 = np.arccos(-1.0 / (4 * j2)) if -4 * j2 > 1 else 0.0
        ax.plot(q0, -np.cos(q0) - j2 * np.cos(2 * q0), "o", color=style.color(k),
                ms=7, mec=style.ink(), mew=0.8, zorder=4, clip_on=False)
    ax.set_xticks([0, np.pi / 2, np.pi], ["0", r"$\pi/2$", r"$\pi$"])
    ax.set_xlim(0, np.pi)
    ax.set_xlabel(r"$q$ (angle between neighbours)")
    ax.set_ylabel(r"$E(q)/J_1$")
    ax.legend(loc="upper left")


def draw():
    fig, (a, b, c) = style.figure(3, gridspec_kw={"width_ratios": [1.25, 1.0, 0.95]})
    real_space(a)
    spheres(b)
    energy(c)
    fig.tight_layout()
    return fig


style.main(draw)
