"""Sketch: the enhancement U chi0(q, 0), and what a missed Goldstone condition does.

A schematic, with no data.npz. The model is the chain of magnons_sketch_stoner:
one band per spin, e(k) = -2 t cos k, the majority band filled up to k_F, the
minority band empty, and U = Delta / m. The enhancement is U chi0(q, 0). It is
exactly 1 at q = 0. The magnon is the root of 1 - s U chi0(q, w) = 0 below the
Stoner continuum, with s = 1 for the exact kernel and s < 1 for a kernel that
is too weak.
"""
import numpy as np
import style

NK = 480
KF = 0.4 * np.pi
K = 2 * np.pi * (np.arange(NK) - NK // 2) / NK
EPS = -2.0 * np.cos(K)
OCC = np.abs(K) < KF
M = OCC.mean()
IQ = np.arange(0, NK // 2 + 1, 4)
Q = 2 * np.pi * IQ / NK
STABLE, UNSTABLE = 3.0, 1.6      # two exchange splittings, in units of t
MISS = 0.05                      # the kernel is 5 per cent too weak


def flips(iq, delta):
    return (delta + np.roll(EPS, -iq) - EPS)[OCC]


def chi0(iq, delta, w=0.0):
    return np.sum(1.0 / (flips(iq, delta) - w)) / NK


def magnon(iq, delta, scale=1.0):
    """The root of 1 - scale U chi0(q, w) below the continuum, by bisection."""
    u = scale * delta / M
    low, high = 0.0, flips(iq, delta).min() - 1e-9
    # At q = 0 with the exact kernel u chi0(0, 0) is 1 up to round-off (it
    # comes out as 1 + 2e-16), so the test takes a tolerance: the root is then
    # w = 0, the Goldstone mode, and not a missing point.
    if 1.0 - u * chi0(iq, delta, low) < -1e-12:
        return np.nan
    for _ in range(60):
        mid = 0.5 * (low + high)
        if 1.0 - u * chi0(iq, delta, mid) > 0.0:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def enhancement(ax):
    for k, (delta, name) in enumerate(((STABLE, "stable"), (UNSTABLE, "not stable"))):
        lam = np.array([delta / M * chi0(iq, delta) for iq in IQ])
        ax.plot(Q, lam, color=style.color(k), label=r"$\Delta = %.1f\,t$, %s" % (delta, name))
    ax.axhline(1.0, color=style.ink2(), lw=0.8, ls="--")
    ax.plot(0, 1, "o", color=style.ink(), ms=5, zorder=4, clip_on=False)
    ax.annotate("exactly 1 at $q = 0$", (0, 1), xytext=(14, -22), textcoords="offset points",
                fontsize=9)
    ax.set_xticks([0, np.pi / 2, np.pi], ["0", r"$\pi/2$", r"$\pi$"])
    ax.set_xlim(0, np.pi)
    ax.set_xlabel(r"$q$")
    ax.set_ylabel(r"enhancement $U\chi_0(q, 0)$")
    ax.legend(loc="lower left")


def goldstone(ax):
    exact = np.array([magnon(iq, STABLE) for iq in IQ])
    weak = np.array([magnon(iq, STABLE, 1.0 - MISS) for iq in IQ])
    edge = np.array([flips(iq, STABLE).min() for iq in IQ])
    ax.fill_between(Q, edge, 10.0, color=style.ink2(), alpha=0.25, lw=0)
    ax.text(0.5 * np.pi, 2.2, "Stoner continuum", ha="center", fontsize=9)
    ax.plot(Q, exact, color=style.color(0), label="exact kernel")
    ax.plot(Q, weak, color=style.color(1), ls="--",
            label="kernel %d%% too weak" % round(100 * MISS))
    ax.annotate(r"a gap of $%.2f\,\Delta$ at $q = 0$" % MISS, (0.0, weak[0]),
                xytext=(12, 62), textcoords="offset points", fontsize=9,
                arrowprops=dict(arrowstyle="-", color=style.ink2(), lw=0.7))
    ax.set_xticks([0, np.pi / 2, np.pi], ["0", r"$\pi/2$", r"$\pi$"])
    ax.set_xlim(0, np.pi)
    ax.set_ylim(0, 2.8)
    ax.set_xlabel(r"$q$")
    ax.set_ylabel(r"magnon energy, in units of $t$")
    ax.legend(loc="lower right")


def draw():
    fig, (a, b) = style.figure(2)
    enhancement(a)
    goldstone(b)
    fig.tight_layout()
    return fig


style.main(draw)
