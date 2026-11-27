"""Sketch: the transverse and the longitudinal optical mode, and the band between them.

A schematic, with no data.npz. Left: an optical mode of long wavelength in a
polar crystal gives every cell a dipole, so the polarization is a wave,
P(x) = P0 cos(q x), with q along x. In the transverse mode P is normal to q.
Its divergence is zero, so there is no charge and no field. In the
longitudinal mode P is along q. The bound charge -dP/dx is positive where the
arrows meet head to head and negative where they part. The field of these
planes of charge is E = -4 pi P, against the polarization, so it pulls every
ion back and the frequency is higher.

Right: the reflectivity at normal incidence of a crystal with one polar mode,
R = |(sqrt(eps) - 1) / (sqrt(eps) + 1)|^2, with

    eps(w) = eps_inf (w_LO^2 - w^2 - i g w) / (w_TO^2 - w^2 - i g w).

The three numbers eps_inf, w_TO and w_LO are those of the AlAs cell of the
page. The damping g = 2 cm^-1 is chosen, it is not computed.
"""
import numpy as np
from matplotlib.patches import FancyArrowPatch
import style

WAVELENGTH = 6.0
EPS_INF, W_TO, W_LO, DAMPING = 13.004, 353.3, 391.4, 2.0


def arrow(ax, start, end, color, lw=1.4, scale=8):
    ax.add_patch(FancyArrowPatch(start, end, color=color, arrowstyle="-|>",
                                 mutation_scale=scale, lw=lw, shrinkA=0, shrinkB=0,
                                 zorder=4))


def wave(ax, y0, longitudinal):
    """Three rows of dipoles with P = cos(q x), along x or along y."""
    for x in np.arange(0.0, 2.0 * WAVELENGTH + 0.01, WAVELENGTH / 8.0):
        p = 0.52 * np.cos(2.0 * np.pi * x / WAVELENGTH)
        if abs(p) < 1e-9:
            continue
        for row in (-0.75, 0.0, 0.75):
            d = np.array([p, 0.0]) if longitudinal else np.array([0.0, p])
            centre = np.array([x, y0 + row])
            arrow(ax, centre - 0.5 * d, centre + 0.5 * d, style.ink())


def modes(ax):
    top, bottom = 2.6, -1.5
    wave(ax, top, longitudinal=False)
    ax.text(-0.5, top + 1.25, "transverse: no charge, no field", ha="left", va="bottom",
            fontsize=10)
    wave(ax, bottom, longitudinal=True)
    ax.text(-0.5, bottom + 1.25, "longitudinal: planes of charge, and a field against "
            r"$\mathbf{P}$", ha="left", va="bottom", fontsize=10)
    for n in range(2):
        for offset, sign, color in ((0.25, "+", style.color(1)), (0.75, "$-$", style.color(0))):
            x = (n + offset) * WAVELENGTH
            ax.axvspan(x - 0.2, x + 0.2, ymin=0.115, ymax=0.36, color=color, alpha=0.25, lw=0)
            for row in (-0.75, 0.0, 0.75):
                ax.text(x, bottom + row, sign, ha="center", va="center", fontsize=11,
                        color=color)
    for n in range(5):
        x = 0.5 * n * WAVELENGTH
        sign = -1.0 if n % 2 == 0 else 1.0           # E = -4 pi P
        arrow(ax, (x - sign * 0.45, bottom - 1.45), (x + sign * 0.45, bottom - 1.45),
              style.color(2), lw=1.6, scale=10)
    ax.text(0.25 * WAVELENGTH, bottom - 1.45, r"$\mathbf{E}$", ha="center", va="center",
            fontsize=11, color=style.color(2))
    arrow(ax, (4.5, 4.75), (7.5, 4.75), style.ink2(), lw=1.2, scale=9)
    ax.text(7.7, 4.75, r"$\mathbf{q}$", ha="left", va="center", fontsize=11,
            color=style.ink2())
    ax.set_xlim(-0.8, 2.0 * WAVELENGTH + 0.8)
    ax.set_ylim(-3.6, 5.2)
    ax.set_aspect("equal")
    ax.axis("off")


def reflectivity(ax):
    w = np.linspace(280.0, 470.0, 1500)
    eps = EPS_INF * (W_LO ** 2 - w ** 2 - 1j * DAMPING * w) / (W_TO ** 2 - w ** 2 - 1j * DAMPING * w)
    n = np.sqrt(eps)
    ax.axvspan(W_TO, W_LO, color=style.ink2(), alpha=0.15, lw=0)
    ax.plot(w, np.abs((n - 1.0) / (n + 1.0)) ** 2, color=style.color(0))
    for freq, name in ((W_TO, r"$\omega_{\rm TO}$"), (W_LO, r"$\omega_{\rm LO}$")):
        ax.axvline(freq, color=style.ink2(), lw=0.8, ls=":")
        ax.text(freq, 1.03, name, ha="center", va="bottom", fontsize=10)
    ax.text(0.5 * (W_TO + W_LO), 0.5, r"$\varepsilon < 0$", ha="center", va="center",
            fontsize=10)
    ax.set_xlim(280.0, 470.0)
    ax.set_ylim(0.0, 1.14)
    ax.set_xlabel(r"frequency (cm$^{-1}$)")
    ax.set_ylabel("reflectivity")


def draw():
    fig, (a, b) = style.figure(2, gridspec_kw={"width_ratios": [1.5, 1.0]})
    modes(a)
    reflectivity(b)
    fig.tight_layout()
    return fig


style.main(draw)
