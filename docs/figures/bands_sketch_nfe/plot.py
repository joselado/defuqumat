"""Sketch: the bands of a chain, from the free parabola to a gap at the zone boundary.

A schematic, with no data.npz. The model is one electron in the potential
V(x) = 2 V cos(2 pi x / a), with V < 0, so the atoms are at x = 0, a, 2a, ...
It is solved in 11 plane waves. Energies are in units of E_0 = (pi/a)^2 in
Rydberg units, the free-electron energy at the zone boundary.
"""
import numpy as np
import style

V = -0.35                # the Fourier component of the potential, in units of E_0
NG = 5                   # plane waves G = 2 pi n / a, n = -NG .. NG


def solve(k):
    """Energies and states at k (in units of pi/a). Rows of the states are plane waves."""
    n = np.arange(-NG, NG + 1)
    h = np.diag((k + 2.0 * n) ** 2) + V * (np.eye(2 * NG + 1, k=1) + np.eye(2 * NG + 1, k=-1))
    return np.linalg.eigh(h)


def bands(k):
    return np.array([solve(x)[0][:3] for x in k])


def extended(ax):
    k = np.linspace(-3.0, 3.0, 601)
    ax.plot(k, k**2, **style.reference(), label="free electron, $k^2$")
    e = bands(k)
    for n in range(3):
        inside = (abs(k) >= n) & (abs(k) <= n + 1)
        for sign in (-1, 1):
            part = inside & (sign * k >= 0)
            ax.plot(k[part], e[part, n], color=style.color(n),
                    label=f"band {n + 1}" if sign == 1 else None)
    for edge in (-2, -1, 1, 2):
        ax.axvline(edge, color=style.ink2(), lw=0.8, ls=":")
    ax.set_xlim(-3, 3)
    ax.set_ylim(-0.3, 9.3)
    ax.set_xticks([-2, -1, 0, 1, 2], [r"$-2\pi/a$", r"$-\pi/a$", "0", r"$\pi/a$", r"$2\pi/a$"])
    ax.set_xlabel(r"$k$")
    ax.set_ylabel(r"energy / $E_0$")
    ax.legend(loc="upper center", fontsize=8)


def reduced(ax):
    k = np.linspace(-1.0, 1.0, 401)
    for m in (-1, 0, 1):
        ax.plot(k, (k + 2 * m) ** 2, **style.reference())
    e = bands(k)
    for n in range(3):
        ax.plot(k, e[:, n], color=style.color(n))
    low, high = solve(1.0)[0][:2]
    assert abs((high - low) - 2 * abs(V)) < 0.02 * 2 * abs(V)     # the gap is 2|V| to 2%
    ax.annotate("", xy=(0.93, low), xytext=(0.93, high),
                arrowprops=dict(arrowstyle="<->", color=style.ink(), lw=0.9,
                                shrinkA=0, shrinkB=0))
    ax.annotate(r"gap $2|V_G|$", (0.93, 0.5 * (low + high)), (0.55, 3.7), fontsize=9,
                ha="center", va="center",
                arrowprops=dict(arrowstyle="-", color=style.ink2(), lw=0.8))
    ax.set_xlim(-1, 1)
    ax.set_ylim(-0.3, 9.3)
    ax.set_xticks([-1, 0, 1], [r"$-\pi/a$", "0", r"$\pi/a$"])
    ax.set_xlabel(r"$k$ in the first Brillouin zone")


def standing_waves(ax):
    x = np.linspace(-1.0, 1.0, 400)           # in units of a
    n = np.arange(-NG, NG + 1)
    energies, states = solve(1.0)
    for band in (0, 1):
        psi = (states[:, band][None, :] * np.exp(1j * np.pi * (1 + 2 * n)[None, :]
                                                 * x[:, None])).sum(axis=1)
        ax.plot(x, abs(psi) ** 2, color=style.color(band),
                label=f"band {band + 1} at $\\pi/a$")
    ax.plot(x, -0.65 + 0.35 * np.sign(V) * np.cos(2 * np.pi * x), color=style.ink2(), lw=1.0,
            ls="-.", label="the potential $V(x)$, below")
    for atom in (-1, 0, 1):
        ax.plot(atom, -1.15, "o", color=style.ink2(), ms=7, clip_on=False, zorder=5)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1.15, 3.3)
    ax.set_yticks([0, 1, 2])
    ax.set_xticks([-1, -0.5, 0, 0.5, 1], ["$-a$", "", "0", "", "$a$"])
    ax.set_xlabel(r"$x$ (the dots are the atoms)")
    ax.set_ylabel(r"$|\psi(x)|^2$")
    ax.legend(loc="upper center", fontsize=8, ncol=1)


def draw():
    fig, (a, b, c) = style.figure(3, gridspec_kw={"width_ratios": [1.3, 0.8, 1.0]})
    extended(a)
    reduced(b)
    standing_waves(c)
    fig.tight_layout()
    return fig


style.main(draw)
