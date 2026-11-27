"""Sketch: the Peierls phases around one hexagon, and a ribbon in a field.

A schematic, with no data.npz. The model is the first-neighbour honeycomb
model on the hexagonal cell of the page, a1 = (1, 0), a2 = (-1/2, sqrt(3)/2),
with A at the origin and B at a1/3 + 2 a2/3. The gauge and the sign are those
of defuqumat/magnetic/conventions.py: a(r) = 2 pi (p/q) (b1 . r) b2, and a hop
from r_nu to r_mu has the phase -a(mid) . (r_mu - r_nu). The script asserts
that the six phases of a hexagon add up to -2 pi p/q, and that the state at
the Dirac energy sits at q (K2 - kappa2) / p cells from the first cell.

The ribbon is WIDTH cells along a1, open, and periodic along a2. Its Bloch
phase is exp(2 pi i kappa2 R2), with R2 the cell of the ket along a2.
"""
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch
import style

P, Q, WIDTH = 1, 150, 40
A1 = np.array([1.0, 0.0])
A2 = np.array([-0.5, np.sqrt(3) / 2])
B1 = np.array([1.0, 1 / np.sqrt(3)])          # a_i . b_j = delta_ij
B2 = np.array([0.0, 2 / np.sqrt(3)])
SITE = [np.zeros(2), A1 / 3 + 2 * A2 / 3]     # A and B
NEIGHBOURS = [(0, 0), (0, -1), (-1, -1)]      # the cells of the three B atoms around an A atom
K2 = (1 / 3, 2 / 3)                           # kappa2 of the two valleys
E1 = np.sqrt(2 * np.pi * np.sqrt(3) * P / Q)  # the first Dirac level, in units of t


def phase(r_nu, r_mu, flux=1.0):
    """The Peierls phase of a hop from r_nu to r_mu, at a flux per cell (in flux quanta)."""
    mid = 0.5 * (r_nu + r_mu)
    return -2 * np.pi * flux * (B1 @ mid) * (B2 @ (r_mu - r_nu))


def hexagon_phases():
    """The six sites of one hexagon, counter-clockwise from A, and the phase of each hop."""
    centre = (2 * A1 + A2) / 3
    angles = np.deg2rad(210 + 60 * np.arange(6))
    sites = centre + np.column_stack([np.cos(angles), np.sin(angles)]) / np.sqrt(3)
    assert np.allclose(sites[0], 0.0) and np.allclose(sites[5], SITE[1])
    phases = [phase(sites[n], sites[(n + 1) % 6]) for n in range(6)]
    assert abs(sum(phases) + 2 * np.pi) < 1e-12      # at one flux quantum: -2 pi
    return sites, np.array(phases) / (2 * np.pi)


def ribbon(kappa2):
    """The Hamiltonian of the ribbon in units of t (t = -1), and the cell of each row."""
    h = np.zeros((2 * WIDTH, 2 * WIDTH), dtype=complex)
    for j in range(WIDTH):
        r_mu = j * A1 + SITE[0]
        for d1, d2 in NEIGHBOURS:
            if not 0 <= j + d1 < WIDTH:
                continue
            r_nu = (j + d1) * A1 + d2 * A2 + SITE[1]
            value = -np.exp(1j * (phase(r_nu, r_mu, P / Q) + 2 * np.pi * kappa2 * d2))
            h[2 * j, 2 * (j + d1) + 1] += value
            h[2 * (j + d1) + 1, 2 * j] += np.conj(value)
    return h, np.repeat(np.arange(WIDTH), 2)


def solve():
    kappa = np.linspace(0.0, 1.0, 401)
    energy, position, edge = [], [], []
    for k in kappa:
        h, cells = ribbon(k)
        w, v = np.linalg.eigh(h)
        # Two states at E_D at different places are mixed by the solver. We separate them
        # by diagonalizing the position inside the states at E_D.
        zero = np.abs(w) < 0.4 * E1
        x = (v[:, zero].conj().T * cells) @ v[:, zero]
        v[:, zero] = v[:, zero] @ np.linalg.eigh(x)[1]
        weight = np.abs(v) ** 2
        energy.append(w)
        position.append(cells @ weight)
        edge.append(weight[(cells < 6) | (cells >= WIDTH - 6)].sum(axis=0))
    return kappa, np.array(energy), np.array(position), np.array(edge)


def hexagon(ax):
    sites, phases = hexagon_phases()
    centre = sites.mean(axis=0)
    for n in range(6):
        start, end = sites[n], sites[(n + 1) % 6]
        step = end - start
        ax.add_patch(FancyArrowPatch(start + 0.16 * step, end - 0.16 * step, color=style.ink(),
                                     arrowstyle="-|>", mutation_scale=9, lw=1.3,
                                     shrinkA=0, shrinkB=0))
        out = 0.5 * (start + end) - centre
        label = 0.5 * (start + end) + 0.34 * out / np.linalg.norm(out)
        ax.text(*label, "%+.2f" % phases[n], ha="center", va="center", fontsize=9)
    for n, site in enumerate(sites):
        ax.add_patch(Circle(site, 0.055, color=style.color(n % 2), zorder=5))
    ax.text(*centre, "sum $= -1$", ha="center", va="center", fontsize=10)
    ax.text(centre[0], centre[1] - 1.12, "phase of each hop,\nin units of $2\\pi p/q$",
            ha="center", va="top", fontsize=9)
    ax.set_xlim(centre[0] - 1.25, centre[0] + 1.25)
    ax.set_ylim(centre[1] - 1.75, centre[1] + 1.05)
    ax.set_aspect("equal")
    ax.axis("off")


def levels(ax, kappa, energy, edge):
    for band in range(energy.shape[1]):
        if np.abs(energy[:, band]).min() > 0.75:
            continue
        ax.plot(kappa, energy[:, band], color=style.ink2(), lw=0.6, zorder=3)
        ax.plot(kappa, np.where(edge[:, band] > 0.5, energy[:, band], np.nan),
                color=style.color(1), lw=1.6, zorder=2)
    for n in range(-3, 4):
        ax.axhline(np.sign(n) * np.sqrt(abs(n)) * E1, color=style.color(0), lw=0.8, ls="--",
                   zorder=0)
    ax.plot([], [], color=style.color(0), lw=0.8, ls="--", label=r"$\mathrm{sgn}(n)\sqrt{|n|}\,E_1$")
    ax.plot([], [], color=style.color(1), lw=1.6, label="at a wall")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.62, 0.62)
    ax.set_xticks([0, 1 / 3, 2 / 3, 1], ["0", "$K_2$", "$K_2'$", "1"])
    ax.set_xlabel(r"$\kappa_2$")
    ax.set_ylabel("energy (units of $|t|$)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8)


def centres(ax, kappa, energy, position):
    zero = np.abs(energy) < 0.4 * E1
    for band in range(energy.shape[1]):
        if zero[:, band].any():
            ax.plot(kappa, np.where(zero[:, band], position[:, band], np.nan), ".",
                    color=style.ink2(), ms=2.5)
    for k2 in K2:
        window = (kappa > k2 - WIDTH * P / Q) & (kappa < k2)
        ax.plot(kappa[window], Q * (k2 - kappa[window]) / P, **style.reference())
        # in the middle of the ribbon the state at E_D sits where the formula says
        k_mid = k2 - 0.5 * WIDTH * P / Q
        i = np.argmin(np.abs(kappa - k_mid))
        found = position[i][zero[i]]
        assert np.abs(found - Q * (k2 - kappa[i]) / P).min() < 1.0, (k2, found)
    ax.plot([], [], **style.reference(), label=r"$q\,(K_2 - \kappa_2)/p$")
    ax.set_xlim(0, 1)
    ax.set_ylim(-1, WIDTH)
    ax.set_xticks([0, 1 / 3, 2 / 3, 1], ["0", "$K_2$", "$K_2'$", "1"])
    ax.set_xlabel(r"$\kappa_2$")
    ax.set_ylabel(r"mean cell of the states at $E_D$")
    ax.legend(loc="upper right", fontsize=8)


def draw():
    fig, (a, b, c) = style.figure(3, gridspec_kw={"width_ratios": [0.8, 1.2, 1.0]})
    hexagon(a)
    kappa, energy, position, edge = DATA
    levels(b, kappa, energy, edge)
    centres(c, kappa, energy, position)
    fig.tight_layout()
    return fig


DATA = solve()
style.main(draw)
