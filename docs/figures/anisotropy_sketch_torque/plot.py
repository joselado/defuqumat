"""Sketch: the torque on a moment that is away from the easy axis.

A schematic, with no data.npz. The energy is E = K1 sin^2(theta) +
K2 sin^4(theta), with theta the angle from z toward x, as in the code
(run_torque turns the moment from z toward x, and its torque is -dE/dtheta).
The right panel follows the torque downhill from 45 degrees with a fixed
step, theta -> theta - step * dE/dtheta.
"""
import numpy as np
from matplotlib.patches import Arc, FancyArrowPatch
import style

K1, K2 = 1.0, 0.15           # in units of K1
STEP = 0.35                  # of the descent, in rad per unit of K1


def energy(theta):
    return K1 * np.sin(theta) ** 2 + K2 * np.sin(theta) ** 4


def slope(theta):
    return (K1 + 2 * K2 * np.sin(theta) ** 2) * np.sin(2 * theta)


def arrow(ax, start, end, color, lw=1.6, scale=11, style_="-|>", rad=0.0):
    ax.add_patch(FancyArrowPatch(start, end, color=color, arrowstyle=style_,
                                 mutation_scale=scale, lw=lw, shrinkA=0, shrinkB=0,
                                 connectionstyle=f"arc3,rad={rad}", zorder=4))


def geometry(ax):
    theta = np.radians(45.0)
    arrow(ax, (0, 0), (0, 1.25), style.ink(), lw=1.0, scale=8)
    arrow(ax, (0, 0), (1.25, 0), style.ink(), lw=1.0, scale=8)
    ax.text(0.0, 1.31, r"$z$, the easy axis", ha="center", va="bottom", fontsize=9)
    ax.text(1.3, 0.0, r"$x$", ha="left", va="center", fontsize=10)
    tip = np.array([np.sin(theta), np.cos(theta)])
    arrow(ax, (0, 0), tip, style.color(0), lw=2.0, scale=13)
    ax.text(tip[0] + 0.05, tip[1] + 0.03, r"$\mathbf{m}$", ha="left", va="bottom",
            fontsize=11, color=style.color(0))
    ax.add_patch(Arc((0, 0), 0.62, 0.62, theta1=45.0, theta2=90.0, color=style.ink2(), lw=0.9))
    ax.text(0.14, 0.37, r"$\theta$", ha="center", va="center", fontsize=10)
    # the torque turns the moment back toward z: from 38 to 14 degrees, at radius 1.08
    a0, a1 = np.radians(38.0), np.radians(14.0)
    arrow(ax, 1.1 * np.array([np.sin(a0), np.cos(a0)]),
          1.1 * np.array([np.sin(a1), np.cos(a1)]), style.color(1), lw=1.6, scale=11,
          rad=0.22)
    ax.text(0.56, 1.13, r"torque $= -dE/d\theta$", ha="left", va="bottom", fontsize=9,
            color=style.color(1))
    ax.text(0.62, -0.22, r"$E = K_1\sin^2\theta + K_2\sin^4\theta$", ha="center",
            va="top", fontsize=10)
    ax.set_xlim(-0.35, 1.75)
    ax.set_ylim(-0.5, 1.55)
    ax.set_aspect("equal")
    ax.axis("off")


def curves(ax):
    theta = np.linspace(0.0, 0.5 * np.pi, 300)
    degrees = np.degrees(theta)
    ax.plot(degrees, energy(theta), color=style.color(0), label=r"$E(\theta)$")
    ax.plot(degrees, slope(theta), color=style.color(1), label=r"$dE/d\theta$")
    mid = 0.25 * np.pi
    ax.plot([45, 45], [0, slope(mid)], color=style.ink2(), lw=0.8, ls=":")
    ax.plot(45, slope(mid), "o", color=style.color(1), ms=6, mec=style.ink(), mew=0.6,
            zorder=4)
    ax.annotate(r"slope at 45 degrees:  $K_1 + K_2$", (45, slope(mid)), xytext=(30, 16),
                textcoords="offset points", fontsize=9, ha="center")
    ax.set_xticks([0, 45, 90])
    ax.set_xlim(0, 90)
    ax.set_ylim(0, 1.5)
    ax.set_xlabel(r"angle $\theta$ of the moment from $z$ (degrees)")
    ax.set_ylabel(r"in units of $K_1$")
    ax.legend(loc="upper left")


def descent(ax):
    theta = np.linspace(0.0, 0.5 * np.pi, 300)
    ax.plot(np.degrees(theta), energy(theta), color=style.ink2(), lw=1.0)
    path = [0.25 * np.pi]
    for _ in range(7):
        path.append(path[-1] - STEP * slope(path[-1]))
    path = np.array(path)
    ax.plot(np.degrees(path), energy(path), "o-", color=style.color(0), ms=5, lw=1.0,
            mec=style.ink(), mew=0.5, zorder=4)
    ax.annotate("start", (45, energy(path[0])), xytext=(10, -4), textcoords="offset points",
                fontsize=9, va="center")
    ax.annotate("ends on the\neasy axis", (0, 0), xytext=(5, 0.85), textcoords="data",
                fontsize=9, arrowprops=dict(arrowstyle="-", color=style.ink2(), lw=0.7))
    ax.set_xticks([0, 45, 90])
    ax.set_xlim(-3, 90)
    ax.set_ylim(-0.05, 1.5)
    ax.set_xlabel(r"angle $\theta$ of the moment from $z$ (degrees)")
    ax.set_ylabel(r"$E(\theta)$, in units of $K_1$")


def draw():
    fig, (a, b, c) = style.figure(3, gridspec_kw={"width_ratios": [0.9, 1.0, 1.0]})
    geometry(a)
    curves(b)
    descent(c)
    fig.tight_layout()
    return fig


style.main(draw)
