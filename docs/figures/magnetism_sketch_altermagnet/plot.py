"""Sketch: an altermagnet, two sublattices related by a rotation.

A schematic, with no data.npz. The left panel is the rutile cell of the page
seen along z: site A at the corners with its two ligands along [110], site B
at the centre, half a cell higher, with its two ligands along [1-10]. The
other panels use the simplest bands with this symmetry,
E_up = k^2 + t kx ky and E_down = k^2 - t kx ky, with t > 0 as in the cell of
the page, where the up band is the higher one at k = (1/4, 1/8, 0).
"""
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
import style

U = 0.3                          # the ligand coordinate of the page
T = 0.9                          # the strength of the splitting, in the model
K = np.array([0.50, 0.25])       # along (1/4, 1/8), and its image under C4
CK = np.array([-K[1], K[0]])


def out_of_page(ax, x, y, r, color):
    ax.add_patch(Circle((x, y), r, fc="none", ec=color, lw=1.5, zorder=4))
    ax.add_patch(Circle((x, y), 0.3 * r, color=color, lw=0, zorder=4))


def into_page(ax, x, y, r, color):
    ax.add_patch(Circle((x, y), r, fc="none", ec=color, lw=1.5, zorder=4))
    s = 0.68 * r
    ax.plot([x - s, x + s], [y - s, y + s], color=color, lw=1.2, zorder=4)
    ax.plot([x - s, x + s], [y + s, y - s], color=color, lw=1.2, zorder=4)


def cell(ax):
    up, down = style.color(0), style.color(1)
    ax.add_patch(Rectangle((0, 0), 1, 1, fill=False, ec=style.ink2(), lw=1.0, ls="--"))
    for corner in ((0, 0), (1, 0), (0, 1), (1, 1)):         # site A and its ligands
        x, y = corner
        ax.plot([x - U, x + U], [y - U, y + U], color=up, lw=1.0, zorder=2)
        out_of_page(ax, x, y, 0.075, up)
        for s in (-1, 1):
            out_of_page(ax, x + s * U, y + s * U, 0.04, up)
    ax.plot([0.5 - U, 0.5 + U], [0.5 + U, 0.5 - U], color=down, lw=1.0, zorder=2)
    into_page(ax, 0.5, 0.5, 0.075, down)                    # site B and its ligands
    for s in (-1, 1):
        into_page(ax, 0.5 + s * U, 0.5 - s * U, 0.04, down)
    ax.text(-0.12, -0.02, "A", ha="right", va="top", fontsize=11, color=up)
    ax.text(0.5, 0.39, "B", ha="center", va="top", fontsize=11, color=down)
    ax.add_patch(FancyArrowPatch((0.10, 0.02), (0.44, 0.40), color=style.ink(),
                                 connectionstyle="arc3,rad=-0.35", arrowstyle="-|>",
                                 mutation_scale=10, lw=1.1, zorder=5))
    ax.text(0.5, -0.50, "a quarter turn about $z$ and half a cell\ncarry A onto B",
            ha="center", va="top", fontsize=9)
    ax.text(0.5, 1.50, "moment up, toward the reader", ha="center", color=up,
            fontsize=9)
    ax.text(0.5, 1.38, "moment down, into the page", ha="center", color=down,
            fontsize=9)
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(-0.80, 1.62)
    ax.set_aspect("equal")
    ax.axis("off")


def contours(ax):
    theta = np.linspace(0.0, 2 * np.pi, 400)
    for sign, color in ((+1, style.color(0)), (-1, style.color(1))):
        for level in (0.25, 0.55):
            k = np.sqrt(level / (1.0 + 0.5 * sign * T * np.sin(2 * theta)))
            ax.plot(k * np.cos(theta), k * np.sin(theta), color=color)
    for a, b in (((-1.05, 0), (1.05, 0)), ((0, -1.05), (0, 1.05))):
        ax.plot(*zip(a, b), color=style.ink2(), lw=0.8, ls=":")
    ax.add_patch(FancyArrowPatch(K, CK, color=style.ink(), arrowstyle="-|>",
                                 connectionstyle="arc3,rad=0.35", mutation_scale=9,
                                 lw=1.0, zorder=5))
    for point, name, ha in ((K, r"$\mathbf{k}$", "left"), (CK, r"$C\mathbf{k}$", "right")):
        ax.plot(*point, "o", color=style.ink(), ms=4.5, zorder=6)
        ax.text(point[0] + (0.06 if ha == "left" else -0.06), point[1] + 0.04, name,
                ha=ha, va="bottom", fontsize=10)
    ax.text(1.08, 0.0, r"$k_x$", ha="left", va="center", fontsize=10)
    ax.text(0.0, 1.08, r"$k_y$", ha="center", va="bottom", fontsize=10)
    ax.text(0.0, -1.22, "lines of constant energy: up (blue), down (orange)",
            ha="center", va="top", fontsize=9)
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.45, 1.25)
    ax.set_aspect("equal")
    ax.axis("off")


def bands(ax):
    k = np.linspace(0.0, 0.8, 100)
    for sign, color, name in ((+1, style.color(0), "up"), (-1, style.color(1), "down")):
        along_k = k**2 * (1.0 + sign * T * K[0] * K[1] / (K @ K))
        along_ck = k**2 * (1.0 + sign * T * CK[0] * CK[1] / (CK @ CK))
        ax.plot(np.concatenate([-k[::-1], k]), np.concatenate([along_ck[::-1], along_k]),
                color=color, label=name)
    ax.axvline(0.0, color=style.ink2(), lw=0.8)
    ax.set_xticks([-0.8, 0.0, 0.8], [r"$C\mathbf{k}$", r"$\Gamma$", r"$\mathbf{k}$"])
    ax.set_yticks([])
    ax.set_xlim(-0.8, 0.8)
    ax.set_ylabel("$E$")
    ax.legend(loc="upper center")


def draw():
    fig, (a, b, c) = style.figure(3, gridspec_kw={"width_ratios": [1.0, 1.0, 0.9]})
    cell(a)
    contours(b)
    bands(c)
    fig.tight_layout()
    return fig


style.main(draw)
