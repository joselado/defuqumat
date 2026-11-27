"""Sketch: charge sloshing, and why a long metallic cell needs a small mixing step.

A schematic, with no data.npz. An error of the density of wavevector q comes
back from one SCF step multiplied by 1 - eps(q), so with a linear mixing beta
it is multiplied by 1 - beta eps(q) at each iteration. The metal is the
Thomas-Fermi form eps = 1 + k_TF^2 / q^2 at the electron density of aluminium
(k_F = 0.927 1/bohr). The insulator is a model curve that goes to eps_0 = 12
at q = 0 and to 1 at large q.
"""
import numpy as np
import style

KF = 0.927                              # 1/bohr, aluminium
KTF = np.sqrt(4.0 * KF / np.pi)         # 1/bohr, Thomas-Fermi: k_TF^2 = 4 k_F / (pi a_0)
EPS0 = 12.0                             # the model insulator at q = 0
KAPPA = 0.6                             # 1/bohr, where the model insulator falls off
CELLS = (10.0, 60.0)                    # bohr, a short and a long cell
BETA = 0.025                            # the step of the right panel


def metal(q):
    return 1.0 + KTF**2 / q**2


def insulator(q):
    return 1.0 + (EPS0 - 1.0) / (1.0 + q**2 / KAPPA**2) ** 2


def screening(ax):
    q = np.logspace(-1.3, 0.6, 300)
    ax.loglog(q, metal(q), color=style.color(1), label="metal, $1 + k_{TF}^2/q^2$")
    ax.loglog(q, insulator(q), color=style.color(0), label="insulator (model)")
    for length, name in zip(CELLS, ("short", "long")):
        qmin = 2 * np.pi / length
        ax.axvline(qmin, color=style.ink2(), lw=0.8, ls=":")
        ax.plot(qmin, metal(qmin), "o", color=style.color(1), ms=6, mec=style.ink(),
                mew=0.8, zorder=4)
        ax.text(qmin * 1.08, 290.0, f"{name} cell\n$L$ = {length:g} bohr", fontsize=8,
                ha="left", va="top")
    ax.set_xlim(q[0], q[-1])
    ax.set_ylim(0.8, 400)
    ax.set_xlabel(r"$q$ (1/bohr), smallest one is $2\pi/L$")
    ax.set_ylabel(r"$\varepsilon(q)$")
    ax.legend(loc="lower left", fontsize=8)


def step(ax):
    length = np.linspace(5.0, 80.0, 300)
    qmin = 2 * np.pi / length
    ax.semilogy(length, 2.0 / metal(qmin), color=style.color(1), label="metal")
    ax.semilogy(length, 2.0 / insulator(qmin), color=style.color(0),
                label="insulator (model)")
    for cell in CELLS:
        ax.plot(cell, 2.0 / metal(2 * np.pi / cell), "o", color=style.color(1), ms=6,
                mec=style.ink(), mew=0.8, zorder=4)
    ax.set_xlabel(r"length $L$ of the cell (bohr)")
    ax.set_ylabel(r"largest stable step, $2/\varepsilon(2\pi/L)$")
    ax.set_xlim(5, 80)
    ax.set_ylim(0.008, 2.5)
    ax.legend(loc="upper right", fontsize=8)


def sloshing(ax):
    z = np.linspace(0.0, 1.0, 200)
    factor = 1.0 - BETA * metal(2 * np.pi / CELLS[1])
    for n in range(4):
        ax.plot(z, factor**n * np.cos(2 * np.pi * z), color=style.color(n),
                label=f"iteration {n}")
    style.zero_line(ax)
    ax.set_xlim(0, 1)
    ax.set_ylim(-5.6, 9.0)
    ax.set_xlabel(r"position $z/L$ in the long cell")
    ax.set_ylabel(r"error of the density, $\delta n(z)$")
    ax.set_title(r"$\beta$ = %g:  $1 - \beta\varepsilon$ = %.2f" % (BETA, factor),
                 fontsize=9)
    ax.legend(loc="upper center", fontsize=8, ncol=2)


def draw():
    fig, (a, b, c) = style.figure(3)
    screening(a)
    step(b)
    sloshing(c)
    fig.tight_layout()
    return fig


style.main(draw)
