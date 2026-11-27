"""Sketch: the polar Kerr effect, as two circular waves that reflect differently.

A schematic, with no data.npz. Linear light is the sum of two circular waves
of equal amplitude. The magnet reflects them with two different complex
amplitudes r+ and r-. The difference of the phases turns the polarization by
half of that difference, and the difference of the sizes makes it an
ellipse with tan(eta_K) = (|r+| - |r-|) / (|r+| + |r-|). The angles here are
THETA and ETA, many times larger than in a real magnet, where both are below
one degree. The sketch does not fix which sense of rotation is positive.
"""
import numpy as np
from matplotlib.patches import Arc, FancyArrowPatch
import style

THETA = np.deg2rad(22.0)      # the rotation drawn
ETA = np.deg2rad(14.0)        # the ellipticity drawn


def arrow(ax, start, end, color, lw=1.5, style_="-|>"):
    ax.add_patch(FancyArrowPatch(start, end, color=color, arrowstyle=style_,
                                 mutation_scale=10, lw=lw, shrinkA=0, shrinkB=0, zorder=4))


def circular(ax, x, y, r, color, sense):
    t = np.linspace(0.1, 1.9 * np.pi, 100)
    ax.plot(x + r * np.cos(t), y + r * np.sin(sense * t), color=color, lw=1.4)
    end = np.array([x + r * np.cos(t[-1]), y + r * np.sin(sense * t[-1])])
    before = np.array([x + r * np.cos(t[-4]), y + r * np.sin(sense * t[-4])])
    arrow(ax, before, end, color)


def incident(ax):
    arrow(ax, (0.0, -1.0), (0.0, 1.0), style.ink(), lw=1.8, style_="<|-|>")
    ax.text(0.0, 1.12, "linear light", ha="center", va="bottom", fontsize=9)
    ax.text(0.75, 0.0, "=", ha="center", va="center", fontsize=14)
    circular(ax, 1.75, 0.0, 0.5, style.color(0), +1)
    ax.text(2.82, 0.0, "+", ha="center", va="center", fontsize=14)
    circular(ax, 3.9, 0.0, 0.5, style.color(1), -1)
    ax.text(1.75, -0.72, r"one circular wave, $r_+$", ha="center", va="top", fontsize=8,
            color=style.color(0))
    ax.text(3.9, -0.72, r"the other one, $r_-$", ha="center", va="top", fontsize=8,
            color=style.color(1))
    ax.text(2.62, -1.25, r"a magnet along $z$ reflects the two" "\n"
            r"with different amplitudes, $r_+ \neq r_-$", ha="center", va="top", fontsize=9)
    ax.set_title("going in", fontsize=10)
    ax.set_xlim(-0.8, 4.9)
    ax.set_ylim(-2.0, 1.6)
    ax.set_aspect("equal")
    ax.axis("off")


def reflected(ax):
    a, b = 1.0, np.tan(ETA)
    t = np.linspace(0, 2 * np.pi, 200)
    # an ellipse with its long axis turned by THETA from the vertical
    x = -a * np.sin(THETA) * np.cos(t) + b * np.cos(THETA) * np.sin(t)
    y = a * np.cos(THETA) * np.cos(t) + b * np.sin(THETA) * np.sin(t)
    ax.plot(x, y, color=style.color(2), lw=1.8)
    ax.plot([0, 0], [-1.15, 1.15], color=style.ink2(), lw=1.0, ls="--")
    ax.plot([a * np.sin(THETA) * 1.15, -a * np.sin(THETA) * 1.15],
            [-a * np.cos(THETA) * 1.15, a * np.cos(THETA) * 1.15], color=style.color(2),
            lw=0.9)
    ax.add_patch(Arc((0, 0), 1.5, 1.5, angle=0, theta1=90, theta2=90 + np.rad2deg(THETA),
                     color=style.ink(), lw=1.0))
    ax.text(-0.19, 0.88, r"$\theta_K$", ha="center", va="bottom", fontsize=11)
    # the two half axes, for the ellipticity
    long_end = np.array([-a * np.sin(THETA), a * np.cos(THETA)])
    short_end = np.array([b * np.cos(THETA), b * np.sin(THETA)])
    ax.plot(*zip((0, 0), short_end), color=style.ink(), lw=1.0)
    ax.text(*(0.5 * short_end + np.array([0.02, -0.12])), r"$b$", ha="center", va="top",
            fontsize=10)
    ax.text(*(0.5 * long_end + np.array([-0.1, -0.02])), r"$a$", ha="right", va="center",
            fontsize=10)
    ax.text(0.55, 1.0, "direction of the\nlight going in", ha="left", va="center", fontsize=8,
            color=style.ink2())
    ax.annotate("", xy=(0.02, 1.0), xytext=(0.52, 1.0),
                arrowprops=dict(arrowstyle="-", color=style.ink2(), lw=0.7))
    ax.text(0.0, -1.3, r"rotation $\theta_K$, ellipticity $\tan\eta_K = b/a$",
            ha="center", va="top", fontsize=9)
    ax.set_title("coming back", fontsize=10)
    ax.set_xlim(-1.6, 1.9)
    ax.set_ylim(-2.0, 1.6)
    ax.set_aspect("equal")
    ax.axis("off")


def draw():
    fig, (a, b) = style.figure(2, gridspec_kw={"width_ratios": [1.3, 1.0]})
    incident(a)
    reflected(b)
    fig.tight_layout()
    return fig


style.main(draw)
