"""Sketch: the Berry phase of a plaquette of k-points, and the two-level picture.

A schematic, with no data.npz. The model is two levels, H(k) = d(k) . sigma,
with d = (sin k1, sin k2, m + cos k1 + cos k2). The phase of the plaquette is
-arg of the product of the four overlaps, taken counter-clockwise, which is
the sign of defuqumat/topology/links.py. For the lower level it is half the
solid angle that the direction of d sweeps, and the script asserts this.
The right panel is the massive Dirac cone, d = (k1, k2, m).
"""
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Polygon
import style

M = -1.2                    # the mass of the lattice model
HALF = 0.5                  # half the side of the plaquette, in rad
ELEVATION = np.deg2rad(55)  # the sphere is seen from 55 degrees above its equator
CORNERS = [(-HALF, -HALF), (HALF, -HALF), (HALF, HALF), (-HALF, HALF)]   # counter-clockwise
MASSES = (0.5, 1.0)         # the masses of the Dirac cone of the right panel


def d_lattice(k1, k2):
    return np.array([np.sin(k1), np.sin(k2), M + np.cos(k1) + np.cos(k2)])


def lower_state(d):
    """The lower eigenvector of d . sigma."""
    h = np.array([[d[2], d[0] - 1j * d[1]], [d[0] + 1j * d[1], -d[2]]])
    return np.linalg.eigh(h)[1][:, 0]


def loop_phase(states):
    """-arg of the product of the overlaps around a closed loop of states."""
    product = 1.0
    for bra, ket in zip(states, states[1:] + states[:1]):
        product *= np.vdot(bra, ket)
    return -np.angle(product)


def solid_angle(vectors):
    """The solid angle of a geodesic polygon, positive when it is counter-clockwise from outside."""
    total = 0.0
    a = vectors[0]
    for b, c in zip(vectors[1:-1], vectors[2:]):
        total += 2 * np.arctan2(a @ np.cross(b, c), 1 + a @ b + b @ c + c @ a)
    return total


def project(v):
    """Orthographic view of a point of the sphere: screen x, screen y, depth."""
    s, c = np.sin(ELEVATION), np.cos(ELEVATION)
    return np.array([v[0], v[1] * s + v[2] * c]), -v[1] * c + v[2] * s


def arc(a, b, n=40):
    """Points of the great circle from a to b."""
    angle = np.arccos(np.clip(a @ b, -1, 1))
    t = np.linspace(0, 1, n)[:, None]
    return (np.sin((1 - t) * angle) * a + np.sin(t * angle) * b) / np.sin(angle)


def arrow(ax, start, end, color, lw=1.4, scale=10):
    ax.add_patch(FancyArrowPatch(start, end, color=color, arrowstyle="-|>",
                                 mutation_scale=scale, lw=lw, shrinkA=0, shrinkB=0, zorder=4))


def plaquette(ax, gamma):
    pts = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], dtype=float)
    names = [r"$\mathbf{k}$", r"$\mathbf{k}+\mathbf{b}_1$",
             r"$\mathbf{k}+\mathbf{b}_1+\mathbf{b}_2$", r"$\mathbf{k}+\mathbf{b}_2$"]
    overlaps = [r"$\langle u_{\mathbf{k}}|u_{\mathbf{k}+\mathbf{b}_1}\rangle$",
                r"$\langle u_{\mathbf{k}+\mathbf{b}_1}|u_{\mathbf{k}+\mathbf{b}_1+\mathbf{b}_2}\rangle$",
                r"$\langle u_{\mathbf{k}+\mathbf{b}_1+\mathbf{b}_2}|u_{\mathbf{k}+\mathbf{b}_2}\rangle$",
                r"$\langle u_{\mathbf{k}+\mathbf{b}_2}|u_{\mathbf{k}}\rangle$"]
    where = [(0, -1.22, 0, "top"), (1.22, 0, 90, "center"), (0, 1.22, 0, "bottom"),
             (-1.22, 0, 90, "center")]
    for n in range(4):
        start, end = pts[n], pts[(n + 1) % 4]
        step = end - start
        arrow(ax, start + 0.12 * step, end - 0.12 * step, style.ink())
        x, y, rotation, va = where[n]
        ax.text(x, y, overlaps[n], ha="center", va=va, rotation=rotation, fontsize=8,
                rotation_mode="anchor" if rotation else None)
    for n, (p, name) in enumerate(zip(pts, names)):
        ax.add_patch(Circle(p, 0.09, color=style.color(n), zorder=5))
        ax.text(p[0] + (0.0 if n in (0, 3) else 0.0), p[1] + (-0.62 if n < 2 else 0.62), name,
                ha="center", va="center", fontsize=9, color=style.color(n))
    ax.text(0, 0.28, r"$\gamma = -\arg\,\prod_{\rm loop}\langle u|u'\rangle$", ha="center",
            va="center", fontsize=9)
    ax.text(0, -0.25, r"$= \Omega(\mathbf{k})\,\delta k^2$", ha="center", va="center",
            fontsize=10)
    ax.text(0, -2.05, r"here $\gamma = %.3f$ rad" % gamma, ha="center", va="top", fontsize=9)
    ax.set_xlim(-2.3, 2.3)
    ax.set_ylim(-2.4, 2.1)
    ax.set_aspect("equal")
    ax.axis("off")


def sphere(ax, directions, omega):
    ax.add_patch(Circle((0, 0), 1.0, fill=False, ec=style.ink2(), lw=1.0))
    phi = np.linspace(0, 2 * np.pi, 200)
    equator = np.array([project(np.array([np.cos(p), np.sin(p), 0.0])) for p in phi],
                       dtype=object)
    xy = np.array([e[0] for e in equator])
    front = np.array([e[1] for e in equator]) >= 0
    ax.plot(*np.where(front[:, None], xy, np.nan).T, color=style.ink2(), lw=0.8)
    ax.plot(*np.where(~front[:, None], xy, np.nan).T, color=style.ink2(), lw=0.8, ls=":")
    outline = np.concatenate([arc(a, b) for a, b in
                              zip(directions, directions[1:] + directions[:1])])
    flat = np.array([project(v)[0] for v in outline])
    assert all(project(v)[1] > 0 for v in outline), "the loop must be on the visible side"
    ax.add_patch(Polygon(flat, closed=True, fc=style.color(2), ec="none", alpha=0.35, zorder=2))
    for n in range(4):
        side = np.array([project(v)[0] for v in arc(directions[n], directions[(n + 1) % 4])])
        ax.plot(*side.T, color=style.ink(), lw=1.2, zorder=3)
        arrow(ax, side[18], side[22], style.ink(), lw=1.2, scale=9)
    for n, v in enumerate(directions):
        tip = project(v)[0]
        ax.plot([0, tip[0]], [0, tip[1]], color=style.color(n), lw=1.0, zorder=3)
        ax.add_patch(Circle(tip, 0.045, color=style.color(n), zorder=5))
    pole = project(np.array([0.0, 0.0, 1.0]))[0]
    ax.plot([0, pole[0]], [0, pole[1]], color=style.ink2(), lw=0.8, ls="--", zorder=1)
    ax.text(pole[0], pole[1] + 0.50, r"$d_z$", ha="center", va="bottom", fontsize=9,
            color=style.ink2())
    ax.plot([pole[0], pole[0]], [pole[1], pole[1] + 0.48], color=style.ink2(), lw=0.8, ls="--")
    centre = project(np.mean(directions, axis=0) / np.linalg.norm(np.mean(directions, axis=0)))[0]
    ax.text(centre[0] + 0.02, centre[1] - 0.14, r"$\Omega_s$", ha="center", va="center",
            fontsize=10)
    ax.text(0, 1.62, r"the direction of $\mathbf{d}(\mathbf{k})$ at the four corners",
            ha="center", va="bottom", fontsize=9)
    ax.text(0, -1.12, r"solid angle $\Omega_s = %.3f$, so $\gamma = \Omega_s/2$" % omega,
            ha="center", va="top", fontsize=9)
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.45, 1.95)
    ax.set_aspect("equal")
    ax.axis("off")


def dirac(ax):
    k = np.linspace(-3, 3, 601)
    step = 1e-3
    for n, mass in enumerate(MASSES):
        exact = mass / (2 * (k**2 + mass**2) ** 1.5)
        ax.plot(k, exact, color=style.color(n), label=r"gap $2m = %g$" % (2 * mass))
        # the same curvature from the phase of a small plaquette, at a few points
        for k0 in (0.0, 0.7):
            corners = [(k0 - step, -step), (k0 + step, -step), (k0 + step, step), (k0 - step, step)]
            phase = loop_phase([lower_state(np.array([a, b, mass])) for a, b in corners])
            assert abs(phase / (2 * step) ** 2 - mass / (2 * (k0**2 + mass**2) ** 1.5)) < 1e-4
    ax.set_xlim(-3, 3)
    ax.set_ylim(0, None)
    ax.set_xlabel(r"$k_1$ (at $k_2 = 0$)")
    ax.set_ylabel(r"$\Omega(\mathbf{k})$ of the lower level")
    ax.legend(loc="upper right", title=r"$\mathbf{d} = (k_1, k_2, m)$")
    ax.text(0.03, 0.95, r"$\int\Omega\,d^2k = \pi$" + "\nfor every $m > 0$",
            transform=ax.transAxes, ha="left", va="top", fontsize=9)


# the numbers that the sketch quotes, computed once and checked
D = [d_lattice(*corner) for corner in CORNERS]
DIRECTIONS = [d / np.linalg.norm(d) for d in D]
GAMMA = loop_phase([lower_state(d) for d in D])
OMEGA_S = solid_angle(DIRECTIONS)
assert OMEGA_S > 0 and abs(GAMMA - 0.5 * OMEGA_S) < 1e-12, (GAMMA, OMEGA_S)


def draw():
    fig, (a, b, c) = style.figure(3, gridspec_kw={"width_ratios": [1.05, 0.9, 1.0]})
    plaquette(a, GAMMA)
    sphere(b, DIRECTIONS, OMEGA_S)
    dirac(c)
    fig.tight_layout()
    return fig


style.main(draw)
