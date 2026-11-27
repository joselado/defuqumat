"""Sketch: three energy landscapes, and the parameter that each one gives.

A schematic, with no data.npz. All curves are a chain of unit moments with
one atom per cell and lattice constant 1:

    E(q)     = J1 (1 - cos q) + J2 (1 - cos 2q) - D sin q,
    E(theta) = K sin^2(theta).

The sign of the D term is the one of the spirals page, V(q) = -D sin(q a).
"""
import numpy as np
import style

J1, J2 = 1.0, -0.15          # exchange, in units of J1
D = 0.25                     # Dzyaloshinskii-Moriya, in units of J1


def exchange(ax):
    q = np.linspace(0.0, np.pi, 300)
    first, second = J1 * (1 - np.cos(q)), J2 * (1 - np.cos(2 * q))
    ax.plot(q, first, color=style.color(1), lw=1.0, ls="--", label=r"$J_1(1-\cos q)$")
    ax.plot(q, second, color=style.color(2), lw=1.0, ls="--", label=r"$J_2(1-\cos 2q)$")
    ax.plot(q, first + second, color=style.color(0), label="the sum")
    points = np.linspace(0.0, np.pi, 9)
    ax.plot(points, J1 * (1 - np.cos(points)) + J2 * (1 - np.cos(2 * points)), "o",
            color=style.color(0), mec=style.ink(), mew=0.5, label="one SCF each", zorder=4,
            clip_on=False)
    style.zero_line(ax)
    ax.set_xticks([0, np.pi / 2, np.pi], ["0", r"$\pi/2$", r"$\pi$"])
    ax.set_xlim(0, np.pi)
    ax.set_xlabel(r"$q$ (angle between neighbours)")
    ax.set_ylabel(r"$E(q) - E(0)$, in units of $J_1$")
    ax.set_title(r"$E(q)$ gives the $J_{ij}$", fontsize=10)
    ax.legend(loc="upper left")


def chirality(ax):
    q = np.linspace(-1.2, 1.2, 300)
    even = J1 * (1 - np.cos(q)) + J2 * (1 - np.cos(2 * q))
    odd = -D * np.sin(q)
    ax.plot(q, even, color=style.ink2(), lw=1.0, ls="--", label="without spin-orbit coupling")
    ax.plot(q, odd, color=style.color(2), lw=1.0, ls="--", label=r"$-D\sin q$")
    ax.plot(q, even + odd, color=style.color(0), label="the sum")
    best = q[np.argmin(even + odd)]
    ax.plot(best, (even + odd).min(), "o", color=style.color(0), ms=7, mec=style.ink(),
            mew=0.8, zorder=4)
    ax.annotate("the pitch", (best, (even + odd).min()), xytext=(28, -30),
                textcoords="offset points", ha="center", fontsize=9,
                arrowprops=dict(arrowstyle="-", color=style.ink2(), lw=0.7))
    style.zero_line(ax)
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-0.4, 1.15)
    ax.set_xlabel(r"$q$ (angle between neighbours)")
    ax.set_ylabel(r"$E(q) - E(0)$, in units of $J_1$")
    ax.set_title(r"$E(q) - E(-q)$ gives $\mathbf{D}$", fontsize=10)
    ax.legend(loc="upper center")


def anisotropy(ax):
    theta = np.linspace(0.0, 0.5 * np.pi, 200)
    ax.plot(np.degrees(theta), np.sin(theta) ** 2, color=style.color(0))
    ax.annotate("", xy=(90, 1.0), xytext=(90, 0.0),
                arrowprops=dict(arrowstyle="<->", color=style.ink2(), lw=0.9))
    ax.text(86, 0.5, r"$K$", ha="right", va="center", fontsize=11)
    tangent = np.array([25.0, 65.0])
    ax.plot(tangent, 0.5 + np.radians(tangent - 45.0), **style.reference())
    ax.plot(45, 0.5, "o", color=style.color(0), mec=style.ink(), mew=0.6, zorder=4)
    ax.annotate("slope $K$\nat 45 degrees", (45, 0.5), xytext=(-10, 20),
                textcoords="offset points", ha="right", fontsize=9)
    ax.set_xticks([0, 45, 90])
    ax.set_xlim(0, 92)
    ax.set_ylim(0, 1.12)
    ax.set_xlabel(r"angle $\theta$ from the easy axis (degrees)")
    ax.set_ylabel(r"$E(\theta) - E(0)$, in units of $K$")
    ax.set_title(r"$E(\theta)$ gives $K$", fontsize=10)


def draw():
    fig, (a, b, c) = style.figure(3)
    exchange(a)
    chirality(b)
    anisotropy(c)
    fig.tight_layout()
    return fig


style.main(draw)
