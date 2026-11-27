"""Sketch: the two spin excitations of a ferromagnet, in the simplest model.

A schematic, with no data.npz. The model is a chain with one band per spin,
e(k) = -2 t cos k, split by the exchange splitting Delta. The majority band is
filled up to k_F and the minority band is empty. In mean field Delta = U m,
with m the moment per atom, so the interaction is U = Delta / m. The
transverse response is

    chi0(q, w) = (1/N) sum_k f(k) / (Delta + e(k+q) - e(k) - w - i eta),
    chi(q, w)  = chi0 / (1 - U chi0),

the equation of the page with U in the place of the kernel B_xc/m. At q = 0
it gives U chi0(0, 0) = U m / Delta = 1, so the magnon starts at zero energy.
"""
import numpy as np
from matplotlib.colors import PowerNorm
from matplotlib.patches import FancyArrowPatch
import style

NK = 480                       # k-points of the chain
KF = 0.4 * np.pi               # Fermi wavevector of the majority band
DELTA = 3.0                    # exchange splitting, in units of t
ETA = 0.08                     # broadening, in units of t
QCUT = 0.5 * np.pi             # the wavevector of the right panel

K = 2 * np.pi * (np.arange(NK) - NK // 2) / NK
EPS = -2.0 * np.cos(K)
OCC = (np.abs(K) < KF).astype(float)
M = OCC.mean()                 # the moment per atom, in Bohr magnetons
U = DELTA / M
W = np.linspace(0.0, 7.5, 601)


def flip_energies(iq):
    """The energy of each single spin flip, from k (occupied) to k + q."""
    return (DELTA + np.roll(EPS, -iq) - EPS)[OCC > 0]


def response(iq, eta=ETA):
    flips = flip_energies(iq)
    chi0 = np.sum(1.0 / (flips[:, None] - W[None, :] - 1j * eta), axis=0) / NK
    return chi0, chi0 / (1.0 - U * chi0)


def bands(ax):
    up, down = EPS - 0.5 * DELTA, EPS + 0.5 * DELTA
    ef = -2.0 * np.cos(KF) - 0.5 * DELTA
    ax.plot(K, up, color=style.color(0), lw=1.0)
    ax.plot(K[OCC > 0], up[OCC > 0], color=style.color(0), lw=3.0, label="majority")
    ax.plot(K, down, color=style.color(1), lw=1.0, label="minority")
    ax.axhline(ef, color=style.ink2(), lw=0.8, ls="--")
    ax.text(np.pi, ef + 0.08, r"$E_F$", ha="right", va="bottom", fontsize=9)
    k0 = -0.2 * np.pi
    start = (k0, -2 * np.cos(k0) - 0.5 * DELTA)
    end = (k0 + QCUT, -2 * np.cos(k0 + QCUT) + 0.5 * DELTA)
    ax.add_patch(FancyArrowPatch(start, end, color=style.ink(), arrowstyle="-|>",
                                 mutation_scale=10, lw=1.2, shrinkA=2, shrinkB=2, zorder=4))
    ax.text(0.5 * (start[0] + end[0]) - 0.12, 0.5 * (start[1] + end[1]) + 0.1,
            "one spin flip,\n$k \\to k + q$", ha="right", va="bottom", fontsize=9)
    ax.annotate("", xy=(-np.pi + 0.25, 2 - 0.5 * DELTA), xytext=(-np.pi + 0.25, 2 + 0.5 * DELTA),
                arrowprops=dict(arrowstyle="<->", color=style.ink2(), lw=0.8))
    ax.text(-np.pi + 0.38, 2.0, r"$\Delta$", ha="left", va="center", fontsize=10)
    ax.set_xticks([-np.pi, 0, np.pi], [r"$-\pi$", "0", r"$\pi$"])
    ax.set_xlim(-np.pi, np.pi)
    ax.set_xlabel(r"$k$")
    ax.set_ylabel(r"band energy, in units of $t$")
    ax.legend(loc="upper center", ncol=2)
    ax.set_ylim(-3.4, 4.3)


def spectrum(ax):
    iqs = np.arange(0, NK // 2 + 1, 4)
    q = 2 * np.pi * iqs / NK
    weight = np.array([response(iq)[1].imag / np.pi for iq in iqs])
    image = ax.pcolormesh(q, W, weight.T, cmap=style.CMAP, shading="auto",
                          norm=PowerNorm(0.4, vmin=0.0, vmax=3.0), rasterized=True)
    low = np.array([flip_energies(iq).min() for iq in iqs])
    high = np.array([flip_energies(iq).max() for iq in iqs])
    ax.plot(q, low, **style.heatmap_line())
    ax.plot(q, high, **style.heatmap_line())
    ax.text(0.62 * np.pi, 4.3, "Stoner continuum", color="white", ha="center", fontsize=9)
    ax.text(0.80 * np.pi, 0.75, "magnon", color="white", ha="center", fontsize=9)
    ax.axvline(QCUT, color="white", lw=0.6, ls=":")
    ax.set_xticks([0, np.pi / 2, np.pi], ["0", r"$\pi/2$", r"$\pi$"])
    ax.set_xlabel(r"$q$")
    ax.set_ylabel(r"energy $\omega$, in units of $t$")
    return image


def cut(ax):
    chi0, chi = response(int(round(QCUT / (2 * np.pi) * NK)))
    ax.fill_between(W, chi0.imag / np.pi, color=style.ink2(), alpha=0.25, lw=0,
                    label="independent spin flips")
    ax.plot(W, chi.imag / np.pi, color=style.color(1), label="with the interaction $U$")
    ax.set_xlim(0, W[-1])
    ax.set_ylim(0, 1.05 * chi.imag.max() / np.pi)
    ax.set_xlabel(r"energy $\omega$, in units of $t$")
    ax.set_ylabel(r"spectral weight at $q = \pi/2$")
    ax.legend(loc="upper right")


def draw():
    fig, (a, b, c) = style.figure(3)
    bands(a)
    spectrum(b)
    cut(c)
    fig.tight_layout()
    return fig


style.main(draw)
