"""Sketch: the Bragg condition, and the structure factor as a sum of arrows.

A schematic, with no data.npz. The right panel uses the convention of the
page, F(H) = sum_j f exp(+i H.tau_j), for the two atoms of diamond at 0 and
at (1/4, 1/4, 1/4) a, and the three indices are those of the printed table.
"""
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch
import style

THETA = np.deg2rad(32.0)        # the angle between the beam and the planes
D = 1.0                         # the distance between two planes
TAU = np.array([0.25, 0.25, 0.25])
REFLECTIONS = [((1, -1, -1), r"$(1,\bar1,\bar1)$"), ((2, 0, -2), r"$(2,0,\bar2)$"),
               ((2, -2, -2), r"$(2,\bar2,\bar2)$")]


def arrow(ax, start, end, color, lw=1.5, scale=10, ls="-", zorder=4):
    ax.add_patch(FancyArrowPatch(start, end, color=color, arrowstyle="-|>",
                                 mutation_scale=scale, lw=lw, ls=ls, shrinkA=0,
                                 shrinkB=0, zorder=zorder))


def bragg(ax):
    c, s = np.cos(THETA), np.sin(THETA)
    for plane in range(3):
        y = -plane * D
        ax.plot([-3.6, 3.6], [y, y], color=style.ink2(), lw=0.8, zorder=1)
        for x in np.arange(-3, 4):
            ax.add_patch(Circle((x, y), 0.09, color=style.ink2(), zorder=2))
    length = 3.3
    for hit in (np.array([0.0, 0.0]), np.array([0.0, -D])):
        arrow(ax, hit - length * np.array([c, -s]), hit, style.color(0))
        arrow(ax, hit, hit + length * np.array([c, s]), style.color(0))
    # the extra path of the lower ray: two pieces of length d sin(theta)
    low = np.array([0.0, -D])
    foot_in = low - D * s * np.array([c, -s])
    foot_out = low + D * s * np.array([c, s])
    for foot in (foot_in, foot_out):
        ax.plot([0.0, foot[0]], [0.0, foot[1]], color=style.ink(), lw=0.8, ls=":", zorder=3)
        ax.plot([foot[0], low[0]], [foot[1], low[1]], color=style.color(1), lw=3.0,
                solid_capstyle="butt", zorder=5)
    ax.text(0.0, -D - 0.22, r"extra path $2d\sin\theta$", color=style.color(1),
            ha="center", va="top", fontsize=9)
    ax.annotate("", xy=(3.35, 0.0), xytext=(3.35, -D),
                arrowprops=dict(arrowstyle="<->", color=style.ink(), lw=0.9,
                                shrinkA=0, shrinkB=0))
    ax.text(3.45, -0.5 * D, r"$d$", ha="left", va="center", fontsize=10)
    ax.text(-1.75, 0.16, r"$\theta$", ha="center", va="bottom", fontsize=10)
    ax.text(-2.9, 2.05, r"$\mathbf{k}$", color=style.color(0), ha="right", fontsize=11)
    ax.text(2.9, 2.05, r"$\mathbf{k}'$", color=style.color(0), ha="left", fontsize=11)
    # the triangle of the three vectors, k + H = k'
    origin, size = np.array([-0.95, 2.45]), 1.9
    tip_k = origin + size * np.array([c, -s])
    tip_kp = origin + size * np.array([c, s])
    arrow(ax, origin, tip_k, style.color(0), lw=1.2, scale=8)
    arrow(ax, origin, tip_kp, style.color(0), lw=1.2, scale=8)
    arrow(ax, tip_k, tip_kp, style.color(2), lw=1.6)
    ax.text(tip_kp[0] + 0.15, origin[1],
            r"$\mathbf{H}=\mathbf{k}'-\mathbf{k}$" "\n" r"$|\mathbf{H}| = 2\pi n/d$",
            color=style.color(2), ha="left", va="center", fontsize=9)
    ax.text(0.0, -2.75, r"all the planes add in phase when  $2d\sin\theta = n\lambda$",
            ha="center", va="top", fontsize=9)
    ax.set_xlim(-3.8, 3.8)
    ax.set_ylim(-3.3, 3.75)
    ax.set_aspect("equal")
    ax.axis("off")


def phasors(ax):
    for column, (hkl, name) in enumerate(REFLECTIONS):
        x0 = 3.4 * column
        phase = 2 * np.pi * np.dot(hkl, TAU)             # H . tau, in radians
        second = np.array([np.cos(phase), np.sin(phase)])
        ax.plot([x0 - 1.3, x0 + 2.3], [0, 0], color=style.ink2(), lw=0.6, zorder=1)
        ax.plot([x0, x0], [-1.5, 1.5], color=style.ink2(), lw=0.6, zorder=1)
        lift = 0.09 if abs(second[1]) < 1e-9 else 0.0     # show two arrows on one line
        arrow(ax, (x0, lift), (x0 + 1.0, lift), style.color(0))
        arrow(ax, (x0 + 1.0, -lift), (x0 + 1.0 + second[0], -lift + second[1]),
              style.color(1))
        total = np.array([1.0, 0.0]) + second
        if np.linalg.norm(total) > 1e-9:
            arrow(ax, (x0, -2 * lift), (x0 + total[0], -2 * lift + total[1]), style.ink(),
                  lw=1.1, scale=8, ls="--", zorder=5)
            size = r"$|F| = %s f$" % {1.41: r"\sqrt{2}\,", 2.0: "2"}[round(np.linalg.norm(total), 2)]
        else:
            ax.add_patch(Circle((x0, 0.0), 0.07, color=style.ink(), zorder=6))
            size = r"$F = 0$"
        ax.text(x0 + 0.5, 2.35, name, ha="center", va="bottom", fontsize=10)
        ax.text(x0 + 0.5, 1.75, r"$\mathbf{H}\cdot\boldsymbol{\tau} = %s$"
                % {-0.5: r"-\pi/2", 0.0: "0", -1.0: r"-\pi"}[round(phase / np.pi, 2)],
                ha="center", va="bottom", fontsize=9)
        ax.text(x0 + 0.5, -1.75, size, ha="center", va="top", fontsize=10)
    ax.text(-1.3, 3.35, r"$F(\mathbf{H}) = f\,\left(1 + e^{i\mathbf{H}\cdot\boldsymbol{\tau}}\right)$"
            r"  for two equal atoms, at $0$ and at $\boldsymbol{\tau}$",
            ha="left", va="bottom", fontsize=9)
    ax.text(-1.3, -2.65, "atom at 0", color=style.color(0), ha="left", va="top", fontsize=9)
    ax.text(1.6, -2.65, r"atom at $\boldsymbol{\tau}$", color=style.color(1), ha="left",
            va="top", fontsize=9)
    ax.text(4.5, -2.65, "the sum (dashed)", ha="left", va="top", fontsize=9)
    ax.set_xlim(-1.6, 9.4)
    ax.set_ylim(-3.3, 4.1)
    ax.set_aspect("equal")
    ax.axis("off")


def draw():
    fig, (a, b) = style.figure(2, gridspec_kw={"width_ratios": [1.0, 1.25]})
    bragg(a)
    phasors(b)
    fig.tight_layout()
    return fig


style.main(draw)
