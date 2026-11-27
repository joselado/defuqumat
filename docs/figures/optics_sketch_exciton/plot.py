"""Sketch: an exciton below the gap, and the kernel that can bind it.

A schematic, with no data.npz. The middle panel is the Elliott formula for
two parabolic bands in three dimensions, with D = (hw - E_g) / R and R the
binding energy of the pair. Without attraction the absorption is sqrt(D)
above the gap. With the attraction -e^2 / (eps r) it is a series of lines at
D = -1/n^2 with the weights 4 pi / n^3, and above the gap it is
pi exp(pi/sqrt(D)) / sinh(pi/sqrt(D)), which starts at 2 pi and not at zero.
Both are broadened with a Lorentzian of half width GAMMA. The right panel is
the size of the kernel in units of the Coulomb interaction v = 4 pi / q^2,
|f_xc(q)| / v(q): a constant alpha / (4 pi) for the long-range kernel
f_xc = -alpha / q^2, and a term in q^2 for a kernel that is finite at q = 0.
"""
import numpy as np
import style

GAMMA = 0.10        # the broadening, in units of the binding energy R
NMAX = 60


def lorentz(x, gamma):
    return gamma / np.pi / (x ** 2 + gamma ** 2)


def elliott(delta):
    """(free pairs, pairs with attraction), both broadened."""
    grid = np.linspace(1e-4, 40.0, 8000)
    step = grid[1] - grid[0]
    free = np.sqrt(grid)
    x = np.pi / np.sqrt(grid)
    bound_free = 2.0 * np.pi / (1.0 - np.exp(-2.0 * x))     # pi e^x / sinh x
    kernel = lorentz(delta[:, None] - grid[None, :], GAMMA) * step
    without = kernel @ free
    with_pair = kernel @ bound_free
    for n in range(1, NMAX + 1):
        with_pair = with_pair + 4.0 * np.pi / n ** 3 * lorentz(delta + 1.0 / n ** 2, GAMMA)
    return without, with_pair


def levels(ax):
    ax.fill_between([0, 1], 0.0, 0.9, color=style.color(1), alpha=0.2, lw=0)
    ax.plot([0, 1], [0, 0], color=style.color(1))
    ax.text(0.5, 0.45, "free electron\nand free hole", ha="center", va="center", fontsize=9)
    for n in (1, 2, 3, 4, 5):
        ax.plot([0.15, 0.85], [-1.0 / n ** 2] * 2, color=style.color(0),
                lw=1.6 if n == 1 else 1.0)
    ax.text(0.88, -1.0, r"$n = 1$", ha="left", va="center", fontsize=9)
    ax.text(0.88, -0.25, r"$n = 2$", ha="left", va="center", fontsize=9)
    ax.annotate("", xy=(0.06, 0.0), xytext=(0.06, -1.0),
                arrowprops=dict(arrowstyle="<->", color=style.ink(), lw=0.9))
    ax.text(0.10, -0.55, r"$R$", ha="left", va="center", fontsize=10)
    ax.text(0.5, -1.12, r"bound pairs, $E_g - R/n^2$", ha="center", va="top", fontsize=9,
            color=style.color(0))
    ax.text(1.02, 0.0, r"$E_g$", ha="left", va="center", fontsize=10, color=style.color(1))
    ax.set_xlim(-0.02, 1.2)
    ax.set_ylim(-1.45, 0.95)
    ax.set_title("the energy of an electron-hole pair", fontsize=10)
    ax.axis("off")


def spectrum(ax):
    delta = np.linspace(-1.6, 3.0, 1500)
    without, with_pair = elliott(delta)
    ax.plot(delta, with_pair, color=style.color(0), label="with the attraction")
    ax.plot(delta, without, **style.reference(), label="without it")
    ax.axvline(0.0, color=style.color(1), lw=0.9, ls=":")
    ax.text(-1.0, 1.02 * with_pair.max(), r"$n = 1$", ha="center", va="bottom", fontsize=9)
    ax.set_xlabel(r"$(\hbar\omega - E_g)/R$")
    ax.set_ylabel("absorption")
    ax.set_yticks([])
    ax.set_xlim(-1.6, 3.0)
    ax.set_ylim(0, 1.12 * with_pair.max())
    ax.legend(loc="upper right")


def kernel_head(ax):
    q = np.linspace(0.0, 1.0, 100)
    ax.plot(q, np.ones_like(q), color=style.ink(), label=r"the Coulomb interaction itself, $v = 4\pi/q^2$")
    ax.plot(q, np.full_like(q, 0.3), color=style.color(0),
            label=r"long range, $f_{xc} = -\alpha/q^2$")
    ax.plot(q, 0.9 * q ** 2, color=style.color(1), label=r"local, $f_{xc}$ finite at $q = 0$")
    ax.plot([0], [0.3], "o", color=style.color(0), ms=6, clip_on=False, zorder=5)
    ax.plot([0], [0.0], "o", color=style.color(1), ms=6, clip_on=False, zorder=5)
    ax.text(0.04, 0.36, r"$\alpha/4\pi$", ha="left", va="bottom", fontsize=9,
            color=style.color(0))
    ax.text(0.04, 0.05, r"$\alpha = 0$", ha="left", va="bottom", fontsize=9,
            color=style.color(1))
    ax.set_xlabel(r"$q$ (light is at $q \to 0$)")
    ax.set_ylabel(r"$|f_{xc}(q)|\,/\,v(q)$")
    ax.set_xticks([0])
    ax.set_yticks([0, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.05, 1.75)
    ax.legend(loc="upper left", fontsize=8)


def draw():
    fig, (a, b, c) = style.figure(3, gridspec_kw={"width_ratios": [0.8, 1.2, 1.0]})
    levels(a)
    spectrum(b)
    kernel_head(c)
    fig.tight_layout()
    return fig


style.main(draw)
