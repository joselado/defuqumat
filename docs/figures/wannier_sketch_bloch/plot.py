"""Sketch: Bloch states of many k add up to one localized function.

A schematic, with no data.npz. The model is one electron in one dimension,
H = -d^2/dx^2 - 2 V0 cos(2 pi x), solved in plane waves, and we take its lowest
band on a mesh of NK k-points. The Wannier function at the cell R is

    w_R(x) = (1/sqrt NK) sum_k exp(-i k R) psi_k(x),

with each psi_k normalized to one over the NK cells.
Each psi_k has a free phase. With the phases chosen so that psi_k(0) > 0 the
sum is localized, and with random phases it is not. The hoppings
t(R) = <w_0|H|w_R> do not depend on the phases when there is one band, and
they are the Fourier coefficients of the band.
"""
import numpy as np
import style

V0 = 4.0
NK = 32                     # k-points, so the Wannier function repeats after NK cells
NG = 9                      # plane waves G = 2 pi n, |n| <= NG
X = np.linspace(-NK / 2, NK / 2, 64 * NK, endpoint=False)


def bloch():
    """The lowest band: k, E(k) and psi_k(x) with psi_k(0) > 0, normalized over the NK cells."""
    n = np.arange(-NG, NG + 1)
    kpoints = 2 * np.pi * (np.arange(NK) - NK // 2) / NK
    energy, states = [], []
    for k in kpoints:
        h = np.diag((k + 2 * np.pi * n) ** 2) - V0 * (np.eye(len(n), k=1) + np.eye(len(n), k=-1))
        w, v = np.linalg.eigh(h)
        c = v[:, 0] * np.sign(v[:, 0].sum())
        energy.append(w[0])
        states.append(np.exp(1j * k * X) * (np.exp(2j * np.pi * np.outer(X, n)) @ c))
    states = np.array(states)
    return kpoints, np.array(energy), states / np.sqrt(NK)


def wannier(states, phases):
    """The function at R = 0, normalized to one over the NK cells."""
    w = (np.exp(1j * phases)[:, None] * states).sum(axis=0) / np.sqrt(NK)
    return w


def spread(w):
    dx = X[1] - X[0]
    density = np.abs(w) ** 2 * dx
    assert abs(density.sum() - 1) < 1e-8
    return density @ X**2 - (density @ X) ** 2


K, E, PSI = bloch()
SMOOTH = wannier(PSI, np.zeros(NK))
RANDOM = wannier(PSI, np.random.default_rng(3).uniform(0, 2 * np.pi, NK))
# With w_R = (1/sqrt N) sum_k exp(-ikR) psi_k, <w_0|H|w_R> = (1/N) sum_k E(k) exp(-ikR), so
# E(k) = sum_R t(R) exp(ikR), the formula on the right panel. E is even here, so the sign of
# the exponent below does not change t(R).
HOPPING = np.array([(E * np.exp(1j * K * r)).mean() for r in range(7)])
assert spread(SMOOTH) < 0.1 and spread(RANDOM) > 10 * spread(SMOOTH)
assert np.abs(HOPPING.imag).max() < 1e-12


def cells(ax, lo, hi):
    for edge in np.arange(lo, hi + 1) - 0.5:
        ax.axvline(edge, color=style.ink2(), lw=0.4, alpha=0.5)


def bloch_states(ax):
    cells(ax, -4, 5)
    for row, index in enumerate((NK // 2, NK // 2 + 4, NK // 2 + 8)):
        scale = np.abs(PSI[index]).max()
        ax.plot(X, 3.0 * row + PSI[index].real / scale, color=style.color(row))
        ax.text(-4.4, 3.0 * row + 1.12, r"$k = %s$" % ("0", r"\pi/4", r"\pi/2")[row],
                ha="left", va="bottom", fontsize=9, color=style.color(row))
    ax.set_xlim(-4.5, 4.5)
    ax.set_ylim(-1.4, 8.9)
    ax.set_yticks([])
    ax.set_xlabel("$x$ (cells)")
    ax.set_title(r"Bloch states, $\mathrm{Re}\,\psi_k(x)$", fontsize=10)


def functions(ax):
    cells(ax, -4, 5)
    scale = np.abs(SMOOTH).max()
    ax.plot(X, np.abs(RANDOM) / scale, color=style.color(1),
            label=r"random phases, $|w_0|$, spread %.1f" % spread(RANDOM))
    ax.plot(X, SMOOTH.real / scale, color=style.color(0),
            label=r"$\psi_k(0) > 0$, $\mathrm{Re}\,w_0$, spread %.3f" % spread(SMOOTH))
    ax.set_xlim(-4.5, 4.5)
    ax.set_ylim(-0.25, 1.75)
    ax.set_yticks([])
    ax.set_xlabel("$x$ (cells)")
    ax.set_title(r"their sum over $k$, $w_0(x)$ (spread in cells$^2$)", fontsize=10)
    ax.legend(loc="upper center", fontsize=8)


def hoppings(ax):
    r = np.arange(1, len(HOPPING))
    ax.semilogy(r, np.abs(HOPPING[1:].real), "o-", color=style.color(0))
    ax.set_xlabel(r"$R$ (cells)")
    ax.set_ylabel(r"$|t(R)|$")
    ax.set_title(r"hoppings, $t(R) = \langle w_0|H|w_R\rangle$", fontsize=10)
    ax.text(0.95, 0.92, r"$E(k) = \sum_R t(R)\,e^{ikR}$", transform=ax.transAxes, ha="right",
            va="top", fontsize=10)


def draw():
    fig, (a, b, c) = style.figure(3)
    bloch_states(a)
    functions(b)
    hoppings(c)
    fig.tight_layout()
    return fig


style.main(draw)
