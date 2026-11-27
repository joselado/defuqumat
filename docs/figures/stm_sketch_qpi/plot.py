"""Sketch: quasiparticle interference of a square lattice with one impurity.

A schematic, with no data.npz. The band is eps(k) = -2t (cos k_x + cos k_y),
at the energy E = -2.4 t. The impurity is a potential V = 2t on one site, and
the change of the density of states is that of the T-matrix,
delta rho(r) = -(1/pi) Im[G0(r) T G0(-r)], T = V / (1 - V G0(0)), with
G0(k) = 1 / (E - eps(k) + i eta) on a mesh of 256 x 256 k-points, which is a
supercell of 256 x 256 sites.
"""
import numpy as np
from matplotlib.patches import FancyArrowPatch
import style

N = 256
ENERGY, ETA, POTENTIAL = -2.4, 0.06, 2.0          # in units of t


def arrow(ax, start, end, color, lw=1.6, scale=10):
    ax.add_patch(FancyArrowPatch(start, end, color=color, arrowstyle="-|>",
                                 mutation_scale=scale, lw=lw, shrinkA=0, shrinkB=0,
                                 zorder=5))


def model():
    k = 2 * np.pi * np.fft.fftfreq(N)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    eps = -2.0 * (np.cos(kx) + np.cos(ky))
    g0 = np.fft.ifft2(1.0 / (ENERGY - eps + 1j * ETA))       # G0(r), r on the lattice
    t_matrix = POTENTIAL / (1.0 - POTENTIAL * g0[0, 0])
    g0_minus = np.roll(g0[::-1, ::-1], 1, axis=(0, 1))       # G0(-r)
    change = -np.imag(g0 * t_matrix * g0_minus) / np.pi
    transform = np.abs(np.fft.fftshift(np.fft.fft2(change)))
    return np.fft.fftshift(change), transform


def draw():
    change, transform = model()
    k_axis = np.arccos(-ENERGY / 2.0 - 1.0)                  # the contour on the k_x axis
    k_diag = np.arccos(-ENERGY / 4.0)                        # and on the diagonal
    fig, (a, b, c) = style.figure(3)

    k = np.linspace(-np.pi, np.pi, 301)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    a.contour(kx / np.pi, ky / np.pi, -2.0 * (np.cos(kx) + np.cos(ky)), levels=[ENERGY],
              linestyles="solid",
              colors=style.ink(), linewidths=1.6)
    arrow(a, (-k_axis / np.pi, 0.0), (k_axis / np.pi, 0.0), style.color(1))
    arrow(a, (-k_diag / np.pi, -k_diag / np.pi), (k_diag / np.pi, k_diag / np.pi),
          style.color(0))
    a.text(0.12, -0.10, r"$\mathbf{q}_1$", color=style.color(1), ha="center", va="top")
    a.text(-0.03, 0.14, r"$\mathbf{q}_2$", color=style.color(0), ha="right", va="bottom")
    a.text(-k_axis / np.pi - 0.04, 0.0, r"$\mathbf{k}$", ha="right", va="center")
    a.text(k_axis / np.pi + 0.04, 0.0, r"$\mathbf{k}'$", ha="left", va="center")
    a.set_xlim(-1, 1)
    a.set_ylim(-1, 1)
    a.set_aspect("equal")
    a.set_xticks([-1, 0, 1], [r"$-\pi/a$", "0", r"$\pi/a$"])
    a.set_yticks([-1, 0, 1], [r"$-\pi/a$", "0", r"$\pi/a$"])
    a.set_xlabel(r"$k_x$")
    a.set_ylabel(r"$k_y$")
    a.set_title("the states at one energy", fontsize=10, color=style.ink())

    half = 18
    centre = N // 2
    window = change[centre - half:centre + half + 1, centre - half:centre + half + 1]
    scale = 0.05 * np.abs(window).max()
    b.imshow(window.T, origin="lower", cmap="RdBu_r", vmin=-scale, vmax=scale,
             extent=(-half - 0.5, half + 0.5, -half - 0.5, half + 0.5))
    b.set_xlabel(r"$x/a$")
    b.set_ylabel(r"$y/a$")
    b.set_title(r"$\delta\rho(\mathbf{r})$ around the impurity", fontsize=10,
                color=style.ink())

    c.imshow(transform.T, origin="lower", cmap=style.CMAP, extent=(-1, 1, -1, 1),
             vmax=np.percentile(transform, 99.7))
    line = style.heatmap_line()
    arrow(c, (0.0, 0.0), (2 * k_axis / np.pi, 0.0), style.color(1), lw=1.3, scale=8)
    arrow(c, (0.0, 0.0), (2 * k_diag / np.pi, 2 * k_diag / np.pi), line["color"], lw=1.3,
          scale=8)
    c.text(0.45, -0.07, r"$\mathbf{q}_1$", color=style.color(1), ha="center", va="top")
    c.text(0.22, 0.36, r"$\mathbf{q}_2$", color=line["color"], ha="right", va="bottom")
    c.set_xticks([-1, 0, 1], [r"$-\pi/a$", "0", r"$\pi/a$"])
    c.set_yticks([-1, 0, 1], [r"$-\pi/a$", "0", r"$\pi/a$"])
    c.set_xlabel(r"$q_x$")
    c.set_ylabel(r"$q_y$")
    c.set_title(r"$|\delta\rho(\mathbf{q})|$, its Fourier transform", fontsize=10,
                color=style.ink())
    fig.tight_layout()
    return fig


style.main(draw)
