"""Sketch: the magnetic satellites of a spiral, as neutron diffraction sees them.

A schematic, with no data.npz. A chain of 60 atoms along z, with the moments of
a helix about z or of a conical spiral with a half angle of 50 degrees, and
q = 0.2 reciprocal lattice units. The right panel is the magnetic intensity
|M_perp(Q)|^2 along Q = G + xi b_z, where G is a Bragg point across the chain
with |G| = |b_z|. M(Q) is the Fourier sum of the moments with a Gaussian
envelope, and M_perp is its part normal to Q, the part that neutrons see.
"""
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch
import style

Q = 0.2                          # the wavevector, in units of b_z
CONE = np.deg2rad(50.0)          # the half angle of the conical spiral
N = np.arange(60)
ENVELOPE = np.exp(-0.5 * ((N - N.mean()) / 11.0)**2)
XI = np.linspace(-0.5, 0.5, 1001)


def intensity(moments):
    """|M_perp(Q)|^2 along the cut, for moments (atom, 3) given as (x, y, z)."""
    phase = np.exp(2j * np.pi * np.outer(XI, N)) * ENVELOPE
    m_q = phase @ moments                                   # (xi, 3)
    q_hat = np.stack([np.ones_like(XI), np.zeros_like(XI), XI], axis=1)   # G along x
    q_hat /= np.linalg.norm(q_hat, axis=1)[:, None]
    along = np.sum(m_q * q_hat, axis=1)
    return np.sum(abs(m_q)**2, axis=1) - abs(along)**2


def spiral(cone):
    t = -2 * np.pi * Q * N                                  # the sense of the code
    return np.stack([np.sin(cone) * np.cos(t), np.sin(cone) * np.sin(t),
                     np.cos(cone) + 0 * t], axis=1)


def reciprocal(ax):
    q = np.array([0.0, Q])
    for h in range(-1, 2):
        for l in range(-1, 2):
            g = np.array([h, l], dtype=float)
            ax.add_patch(Circle(g, 0.055, color=style.ink(), zorder=3))
            for sign in (+1, -1):
                ax.add_patch(Circle(g + sign * q, 0.035, color=style.color(0), zorder=3))
    ax.add_patch(FancyArrowPatch((0.0, 0.0), q, color=style.color(0), arrowstyle="-|>",
                                 mutation_scale=7, lw=1.2, shrinkA=0, shrinkB=0,
                                 zorder=4))
    ax.text(0.07, 0.5 * Q, r"$\mathbf{q}$", ha="left", va="center", fontsize=10,
            color=style.color(0))
    ax.plot([1.0, 1.0], [-0.5, 0.5], color=style.ink2(), lw=0.9, ls="--", zorder=1)
    ax.text(1.09, 0.42, "the cut", ha="left", va="center", fontsize=8,
            color=style.ink2())
    ax.text(0.0, -1.42, r"Bragg points $\mathbf{G}$ (large) and", ha="center",
            va="top", fontsize=9)
    ax.text(0.0, -1.60, r"satellites $\mathbf{G}\pm\mathbf{q}$ (small)", ha="center",
            va="top", fontsize=9)
    ax.text(1.42, -1.0, r"$\mathbf{b}_z$", ha="left", va="center", fontsize=9)
    ax.add_patch(FancyArrowPatch((1.32, -1.25), (1.32, -0.75), color=style.ink2(),
                                 arrowstyle="-|>", mutation_scale=7, lw=0.9))
    ax.set_xlim(-1.5, 1.75)
    ax.set_ylim(-1.85, 1.4)
    ax.set_aspect("equal")
    ax.axis("off")


def cut(ax):
    helix, cone = intensity(spiral(0.5 * np.pi)), intensity(spiral(CONE))
    scale = helix.max()
    ax.plot(XI, helix / scale, color=style.color(0), label="helix")
    ax.plot(XI, cone / scale, color=style.color(1), label="conical spiral")
    ax.axvline(0.0, color=style.ink2(), lw=0.8, ls=":")
    ax.text(0.03, 1.70, r"the Bragg point $\mathbf{G}$", ha="left", va="center",
            fontsize=8, color=style.ink2())
    ax.set_xticks([-Q, 0.0, Q], [r"$-q$", "0", r"$+q$"])
    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(0.0, 1.85)
    ax.set_xlabel(r"$\xi$ along the cut, $\mathbf{Q} = \mathbf{G} + \xi\,\mathbf{b}_z$")
    ax.set_ylabel("magnetic intensity")
    ax.legend(loc="upper right")


def draw():
    fig, (a, b) = style.figure(2, gridspec_kw={"width_ratios": [0.8, 1.2]})
    reciprocal(a)
    cut(b)
    fig.tight_layout()
    return fig


style.main(draw)
