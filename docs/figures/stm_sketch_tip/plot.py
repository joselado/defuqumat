"""Sketch: an s tip and a p tip above a node of a sample state.

A schematic, with no data.npz. The sample state at the height of the tip is
psi(x) = sin(kx). The s tip measures |psi|^2 and the p_x tip measures
|d psi / dx|^2 / kappa^2, the derivative rule of Chen, so the two curves of
the right panel are sin^2(kx) and cos^2(kx), each divided by its maximum.
"""
import numpy as np
from matplotlib.patches import Circle, Ellipse
import style


def wave(ax):
    x = np.linspace(-1.6 * np.pi, 0.6 * np.pi, 500)
    psi = np.sin(x)
    plus, minus = style.color(0), style.color(1)
    ax.plot(x, psi, color=style.ink(), lw=1.2)
    ax.fill_between(x, 0, psi, where=psi > 0, color=plus, alpha=0.40, lw=0)
    ax.fill_between(x, 0, psi, where=psi < 0, color=minus, alpha=0.40, lw=0)
    ax.plot([x[0], x[-1]], [0, 0], color=style.ink2(), lw=0.6)
    ax.text(x[0], -1.25, r"the sample state $\psi(x)$ at the height of the tip",
            ha="left", va="top", fontsize=9)
    # an s tip above the node at x = -pi
    ax.add_patch(Circle((-np.pi, 2.3), 0.55, color=plus, alpha=0.85, lw=0))
    ax.text(-np.pi, 3.05, "s tip", ha="center", va="bottom", fontsize=10)
    ax.text(-np.pi, 1.45, "the two sides\ncancel", ha="center", va="top", fontsize=9)
    # a p_x tip above the node at x = 0: the lobes have the signs of the two sides
    ax.add_patch(Ellipse((-0.48, 2.3), 0.9, 0.62, color=minus, alpha=0.85, lw=0))
    ax.add_patch(Ellipse((0.48, 2.3), 0.9, 0.62, color=plus, alpha=0.85, lw=0))
    ax.text(0.0, 3.05, r"$p_x$ tip", ha="center", va="bottom", fontsize=10)
    ax.text(0.0, 1.45, "the two sides\nadd", ha="center", va="top", fontsize=9)
    ax.text(x[-1], 3.6, "blue is +, orange is −", ha="right", va="bottom", fontsize=8,
            color=style.ink2())
    ax.set_xlim(x[0] - 0.1, x[-1] + 0.1)
    ax.set_ylim(-1.9, 4.0)
    ax.set_aspect("equal")
    ax.axis("off")


def signals(ax):
    x = np.linspace(-1.6 * np.pi, 0.6 * np.pi, 500)
    ax.plot(x / np.pi, np.sin(x) ** 2, color=style.color(0),
            label=r"s tip:  $|\psi|^2$")
    ax.plot(x / np.pi, np.cos(x) ** 2, color=style.color(1),
            label=r"$p_x$ tip:  $|\partial_x\psi|^2/\kappa^2$")
    for node in (-1.0, 0.0):
        ax.axvline(node, color=style.ink2(), lw=0.8, ls=":")
    ax.set_xticks([-1.5, -1.0, -0.5, 0.0, 0.5],
                  [r"$-3\pi/2$", r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$"])
    ax.set_xlim(-1.6, 0.6)
    ax.set_ylim(0, 1.45)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel(r"position of the tip, $kx$")
    ax.set_ylabel("current, divided by its maximum")
    ax.legend(loc="upper center", ncol=2)


def draw():
    fig, (a, b) = style.figure(2)
    wave(a)
    signals(b)
    fig.tight_layout()
    return fig


style.main(draw)
