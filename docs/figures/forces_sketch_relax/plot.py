"""Sketch: two ways downhill in a valley that is stiff in one direction.

A schematic, with no data.npz. The energy is a quadratic valley of two
coordinates, E = (x^2 + KAPPA y^2) / 2. Both paths start at the same point and
both take the best step along their direction (an exact line search). Steepest
descent follows the force. BFGS builds the inverse of the curvature from the
change of the force between steps, and in two coordinates it arrives in two
steps.
"""
import numpy as np
import style

KAPPA = 12.0                             # stiff curvature over soft curvature
H = np.diag([1.0, KAPPA])
START = np.array([-2.6, 0.55])


def gradient(r):
    return H @ r


def line_search(r, p):
    """The step along p that minimises the quadratic energy."""
    return -(gradient(r) @ p) / (p @ H @ p)


def steepest_descent(nsteps):
    path = [START]
    for _ in range(nsteps):
        r = path[-1]
        p = -gradient(r)
        path.append(r + line_search(r, p) * p)
    return np.array(path)


def bfgs(nsteps):
    path, inverse = [START], np.eye(2)
    for _ in range(nsteps):
        r = path[-1]
        g = gradient(r)
        p = -inverse @ g
        s = line_search(r, p) * p
        y = gradient(r + s) - g
        rho = 1.0 / (y @ s)
        left = np.eye(2) - rho * np.outer(s, y)
        inverse = left @ inverse @ left.T + rho * np.outer(s, s)
        path.append(r + s)
    return np.array(path)


def draw():
    fig, ax = style.figure(1)
    x, y = np.meshgrid(np.linspace(-3.0, 1.2, 300), np.linspace(-1.05, 1.05, 300))
    energy = 0.5 * (x ** 2 + KAPPA * y ** 2)
    ax.contour(x, y, energy, levels=[0.05, 0.3, 0.8, 1.6, 2.7, 4.1, 5.8],
               colors=style.ink2(), linewidths=0.7)
    sd, qn = steepest_descent(14), bfgs(2)
    ax.plot(*sd.T, "-o", color=style.color(1), ms=3.5, lw=1.3,
            label="steepest descent, 14 steps shown")
    ax.plot(*qn.T, "-o", color=style.color(0), ms=5,
            label="BFGS, 2 steps")
    ax.plot(*START, "o", color=style.ink(), ms=6, zorder=5)
    ax.text(START[0] - 0.08, START[1] + 0.07, "start", ha="right", va="bottom", fontsize=9)
    ax.plot(0, 0, "x", color=style.ink(), ms=8, zorder=5)
    ax.text(0.1, -0.1, "minimum", ha="left", va="top", fontsize=9)
    ax.set_xlabel("soft coordinate, for example a bond angle")
    ax.set_ylabel("stiff coordinate,\nfor example a bond length")
    ax.set_xlim(-3.0, 1.2)
    ax.set_ylim(-1.05, 1.05)
    ax.legend(loc="lower left")
    fig.tight_layout()
    return fig


style.main(draw)
