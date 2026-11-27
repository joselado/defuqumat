"""Sketch: a pseudopotential and its wavefunction, against the all-electron ones.

A schematic, with no data.npz, in Hartree atomic units. The all-electron
state is the 2s state of the hydrogen atom, u(r) = r R(r), with one node,
in the potential -1/r, at the energy -1/8. The pseudo wavefunction is
Kerker's: u(r) = r exp(p(r)) inside r_c, with p = d + c2 r^2 + c3 r^3 + c4 r^4.
It has no node, it joins the all-electron one at r_c with two continuous
derivatives, and it has the same norm inside r_c. The pseudopotential is the
potential that has this state at the same energy,
V(r) = E + u''(r) / (2 u(r)). A real pseudopotential is made in the same way
from the screened atom, and then the screening of the valence electrons is
removed.
"""
import numpy as np
import style

E = -1.0 / 8.0           # the 2s level, Hartree
RC = 3.8                 # bohr, between the node (2) and the last maximum (5.24)


def all_electron(r):
    """u, u' and u'' of the 2s state, not normalized, positive at large r."""
    f, df, ddf = r**2 - 2 * r, 2 * r - 2, 2.0
    decay = np.exp(-r / 2)
    return f * decay, (df - f / 2) * decay, (ddf - df + f / 4) * decay


def coefficients(d):
    """c2, c3, c4 that match u, u' and u'' at r_c for a given d."""
    u, du, ddu = all_electron(RC)
    p0, p1 = np.log(u / RC), du / u - 1 / RC
    p2 = ddu / u - (du / u) ** 2 + 1 / RC**2
    matrix = [[RC**2, RC**3, RC**4], [2 * RC, 3 * RC**2, 4 * RC**3], [2, 6 * RC, 12 * RC**2]]
    return np.linalg.solve(matrix, [p0 - d, p1, p2])


def pseudo(r, d):
    """u and the potential inside r_c."""
    c2, c3, c4 = coefficients(d)
    p = d + c2 * r**2 + c3 * r**3 + c4 * r**4
    dp = 2 * c2 * r + 3 * c3 * r**2 + 4 * c4 * r**3
    ddp = 2 * c2 + 6 * c3 * r + 12 * c4 * r**2
    return r * np.exp(p), E + 0.5 * (ddp + dp**2 + 2 * dp / np.maximum(r, 1e-12))


def norm_mismatch(d, r):
    return np.trapezoid(pseudo(r, d)[0] ** 2, r) - np.trapezoid(all_electron(r)[0] ** 2, r)


def conserve_norm():
    """The d that gives the norm of the all-electron state inside r_c, by bisection."""
    r = np.linspace(0.0, RC, 20001)
    grid = np.linspace(-6.0, 6.0, 241)
    values = np.array([norm_mismatch(d, r) for d in grid])
    crossings = np.nonzero(np.sign(values[:-1]) != np.sign(values[1:]))[0]
    assert len(crossings) == 1, grid[crossings]            # one solution, so no choice
    low, high = grid[crossings[0]], grid[crossings[0] + 1]
    for _ in range(80):
        mid = 0.5 * (low + high)
        if np.sign(norm_mismatch(mid, r)) == np.sign(norm_mismatch(low, r)):
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def check(d):
    """The three properties: the norm, the match at r_c, and the level of the potential."""
    r = np.linspace(0.0, RC, 20001)
    assert abs(norm_mismatch(d, r)) < 1e-8 * np.trapezoid(all_electron(r)[0] ** 2, r)
    u, potential = pseudo(np.array([RC]), d)
    assert abs(u[0] - all_electron(RC)[0]) < 1e-10 and abs(potential[0] + 1 / RC) < 1e-10
    assert pseudo(r[1:], d)[0].min() > 0                     # no node
    # the lowest s level of the pseudopotential, by finite differences on [0, 80]
    x = np.linspace(0.0, 80.0, 3201)[1:-1]
    h = x[1] - x[0]
    v = np.where(x < RC, pseudo(np.minimum(x, RC), d)[1], -1.0 / x)
    lowest = np.linalg.eigvalsh(np.diag(1.0 / h**2 + v) - 0.5 / h**2
                                * (np.eye(len(x), k=1) + np.eye(len(x), k=-1)))[0]
    assert abs(lowest - E) < 2e-4, lowest


D = conserve_norm()
check(D)


def draw():
    fig, (a, b) = style.figure(2)
    r = np.linspace(1e-3, 14.0, 1400)
    inside = r <= RC
    wide = np.linspace(0.0, 80.0, 40001)
    scale = 1.0 / np.sqrt(np.trapezoid(all_electron(wide)[0] ** 2, wide))
    u_ae = all_electron(r)[0]
    u_ps = np.where(inside, pseudo(np.minimum(r, RC), D)[0], u_ae)
    a.plot(r, scale * u_ae, color=style.color(1), label="all-electron 2s, one node")
    a.plot(r, scale * u_ps, color=style.color(0), label="pseudo, no node")
    style.zero_line(a)
    a.set_xlabel(r"$r$ (bohr)")
    a.set_ylabel(r"$u(r) = r\,R(r)$")
    a.set_xlim(0, 14)
    a.legend(loc="upper right", fontsize=8)

    v_ps = np.where(inside, pseudo(np.minimum(r, RC), D)[1], -1.0 / r)
    b.plot(r, -1.0 / r, color=style.color(1), label=r"all-electron, $-1/r$")
    b.plot(r, v_ps, color=style.color(0), label="pseudopotential")
    b.axhline(E, **style.reference())
    b.text(13.8, E - 0.04, "the level, $-1/8$", ha="right", va="top", fontsize=8)
    b.set_ylim(-1.6, 0.3)
    b.set_xlim(0, 14)
    b.set_xlabel(r"$r$ (bohr)")
    b.set_ylabel("potential (Hartree)")
    b.legend(loc="lower right", fontsize=8)
    for ax in (a, b):
        ax.axvline(RC, color=style.ink2(), lw=0.8, ls=":")
        low, high = ax.get_ylim()
        ax.text(RC + 0.15, low + 0.04 * (high - low), r"$r_c$", ha="left", va="bottom",
                fontsize=9)
    fig.tight_layout()
    return fig


style.main(draw)
