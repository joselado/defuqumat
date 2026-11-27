"""Sketch: the Brillouin zone of the fcc lattice, the path L-Gamma-X-U|K-Gamma, and free electrons on it.

A schematic, with no data.npz. The points are those of the code
(HIGH_SYMMETRY_POINTS of defuqumat/system/kpoints.py), cartesian, in units
of 2 pi / a. The right panel is the empty lattice: E = |k + G|^2 in Rydberg
units, with G the reciprocal vectors of fcc, which are (h, k, l) with all
three even or all three odd.
"""
import itertools
import numpy as np
import style

POINTS = {"G": (0, 0, 0), "X": (1, 0, 0), "L": (0.5, 0.5, 0.5),
          "W": (1, 0.5, 0), "K": (0.75, 0.75, 0), "U": (1, 0.25, 0.25)}
NAMES = {"G": r"$\Gamma$"}
VIEW = np.array([0.62, 0.70, 0.35])           # from the origin to the reader


def screen():
    d = VIEW / np.linalg.norm(VIEW)
    right = np.cross([0.0, 0.0, 1.0], d)
    right /= np.linalg.norm(right)
    return d, np.array([right, np.cross(d, right)])


def zone():
    """The 24 corners, the 36 edges and the 14 face normals of the truncated octahedron."""
    corners = set()
    for perm in itertools.permutations((1.0, 0.5, 0.0)):
        for signs in itertools.product((1, -1), repeat=3):
            corners.add(tuple(s * p for s, p in zip(signs, perm)))
    corners = np.array(sorted(corners))
    edges = [(i, j) for i in range(24) for j in range(i + 1, 24)
             if abs(np.linalg.norm(corners[i] - corners[j]) - np.sqrt(0.5)) < 1e-9]
    assert len(corners) == 24 and len(edges) == 36
    squares = [np.array(v, float) for v in
               [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]]
    hexagons = [np.array(s, float) for s in itertools.product((1, -1), repeat=3)]
    faces = [(n, 1.0) for n in squares] + [(n, 1.5) for n in hexagons]
    return corners, edges, faces


def brillouin_zone(ax):
    d, basis = screen()
    corners, edges, faces = zone()
    for i, j in edges:
        mine = [n for n, h in faces
                if abs(corners[i] @ n - h) < 1e-9 and abs(corners[j] @ n - h) < 1e-9]
        assert len(mine) == 2
        front = any(n @ d > 0 for n in mine)
        p = corners[[i, j]] @ basis.T
        ax.plot(p[:, 0], p[:, 1], color=style.ink() if front else style.ink2(),
                lw=1.2 if front else 0.7, ls="-" if front else ":", zorder=2 if front else 1)
    for axis, name in zip(np.eye(3), ("$k_x$", "$k_y$", "$k_z$")):
        tip = 1.55 * axis @ basis.T
        ax.annotate("", xy=tip, xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=style.ink2(), lw=0.8,
                                    shrinkA=0, shrinkB=0))
        ax.text(*(1.66 * axis @ basis.T), name, ha="center", va="center", fontsize=9,
                color=style.ink2())
    for start, end in (("L", "G"), ("G", "X"), ("X", "U"), ("K", "G")):
        p = np.array([POINTS[start], POINTS[end]], float) @ basis.T
        ax.plot(p[:, 0], p[:, 1], color=style.color(1), lw=2.0, zorder=4)
    offsets = {"G": (0.11, 0.08), "X": (-0.04, -0.13), "L": (-0.10, 0.07), "W": (0.03, -0.13),
               "K": (0.12, -0.02), "U": (-0.11, 0.08)}
    for name, k in POINTS.items():
        p = np.array(k, float) @ basis.T
        ax.plot(*p, "o", color=style.color(1) if name != "W" else style.ink2(), ms=5,
                mec=style.ink(), mew=0.6, zorder=5)
        ax.text(p[0] + offsets[name][0], p[1] + offsets[name][1], NAMES.get(name, name),
                ha="center", va="center", fontsize=10, zorder=6)
    ax.set_xlim(-1.45, 1.75)
    ax.set_ylim(-1.45, 1.85)
    ax.set_aspect("equal")
    ax.axis("off")


def empty_lattice(ax):
    g = np.array([v for v in itertools.product(range(-3, 4), repeat=3)
                  if len({abs(x) % 2 for x in v}) == 1], float)
    legs = [("L", "G"), ("G", "X"), ("X", "U"), ("K", "G")]
    x0, ticks = 0.0, [0.0]
    for start, end in legs:
        a, b = np.array(POINTS[start], float), np.array(POINTS[end], float)
        t = np.linspace(0.0, 1.0, 120)
        k = a[None, :] + t[:, None] * (b - a)[None, :]
        e = ((k[:, None, :] + g[None, :, :]) ** 2).sum(axis=2)
        x = x0 + t * np.linalg.norm(b - a)
        ax.plot(x, np.sort(e, axis=1)[:, :14], color=style.color(0), lw=1.1)
        x0 = x[-1]
        ticks.append(x0)
    for tick in ticks:
        ax.axvline(tick, color=style.ink2(), lw=0.8)
    ax.set_xticks(ticks, ["L", r"$\Gamma$", "X", "U|K", r"$\Gamma$"])
    ax.set_xlim(0, x0)
    ax.set_ylim(0, 3.4)
    ax.set_ylabel(r"$|\mathbf{k}+\mathbf{G}|^2$ / $(2\pi/a)^2$")
    ax.set_title("free electrons on the fcc lattice", fontsize=9)


def draw():
    fig, (a, b) = style.figure(2, gridspec_kw={"width_ratios": [1.0, 1.15]})
    brillouin_zone(a)
    empty_lattice(b)
    fig.tight_layout()
    return fig


style.main(draw)
