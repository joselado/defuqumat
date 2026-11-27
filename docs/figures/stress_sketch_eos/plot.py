"""Sketch: the equation of state, and the enthalpy at an applied pressure.

A schematic, with no data.npz. The curve is the Birch-Murnaghan equation of
state with B0' = 4, in units of the equilibrium volume V0 and of B0 V0:

    E(V) = (9/8) (x - 1)^2,    x = (V0/V)^(2/3),

so that P = -dE/dV = (3/2) (x^(7/2) - x^(5/2)) in units of B0. Left: the
minimum, the curvature and the slope. Right: the enthalpy H = E + P V at
P = 0.1 B0, measured from P V0, with its minimum at the volume where
-dE/dV = P.
"""
import numpy as np
import style

P_APPLIED = 0.1                          # in units of B0


def energy(v):
    x = v ** (-2.0 / 3.0)
    return 9.0 / 8.0 * (x - 1.0) ** 2


def pressure(v):
    x = v ** (-2.0 / 3.0)
    return 1.5 * (x ** 3.5 - x ** 2.5)


def left(ax):
    v = np.linspace(0.8, 1.25, 400)
    ax.plot(v, energy(v), color=style.color(0), label="$E(V)$")
    ax.plot(v, 0.5 * (v - 1.0) ** 2, **style.reference(),
            label=r"$\frac{1}{2}B_0\,(V - V_0)^2/V_0$")
    ax.plot([1.0], [0.0], "o", color=style.ink(), zorder=4)
    ax.text(1.0, -0.002, "minimum: the equilibrium\nvolume $V_0$, where $P = 0$",
            ha="center", va="top", fontsize=9)
    v0 = 0.88
    t = np.array([v0 - 0.05, v0 + 0.06])
    ax.plot(t, energy(v0) - pressure(v0) * (t - v0), color=style.color(1), lw=1.2)
    ax.plot([v0], [energy(v0)], "o", color=style.color(1), zorder=4)
    ax.text(0.925, 0.019, "slope $= -P$:\n$P > 0$, the crystal\nwants to expand",
            ha="left", va="top", fontsize=9, color=style.color(1))
    ax.text(1.19, -0.002, "curvature:\n$B = V\\,d^2E/dV^2$", ha="center", va="top",
            fontsize=9)
    ax.set_xlim(0.8, 1.25)
    ax.set_ylim(-0.012, 0.03)
    ax.set_xlabel("volume $V/V_0$")
    ax.set_ylabel("energy, in $B_0V_0$")
    ax.legend(loc="upper center")


def right(ax):
    v = np.linspace(0.8, 1.25, 2000)
    enthalpy = energy(v) + P_APPLIED * (v - 1.0)
    v_min = v[np.argmin(enthalpy)]
    ax.plot(v, energy(v), color=style.color(0), label="$P = 0$:  $E(V)$")
    ax.plot(v, enthalpy, color=style.color(1),
            label="$P = 0.1\\,B_0$:  $E(V) + P\\,(V - V_0)$")
    for vm, hm, color in ((1.0, 0.0, style.color(0)),
                          (v_min, enthalpy.min(), style.color(1))):
        ax.plot([vm], [hm], "o", color=color, zorder=4)
        ax.plot([vm, vm], [-0.012, hm], color=color, lw=0.8, ls=":")
    ax.annotate("", xy=(v_min, -0.0095), xytext=(1.0, -0.0095),
                arrowprops=dict(arrowstyle="-|>", color=style.ink(), lw=1.0,
                                mutation_scale=9, shrinkA=0, shrinkB=0))
    ax.text(0.5 * (v_min + 1.0), -0.0088, "%.0f%%" % (100 * (1.0 - v_min)),
            ha="center", va="bottom", fontsize=9)
    ax.text(v_min - 0.012, enthalpy.min() - 0.0025, "here $-dE/dV = P$", ha="right",
            va="top", fontsize=9, color=style.color(1))
    ax.set_xlim(0.8, 1.25)
    ax.set_ylim(-0.012, 0.03)
    ax.set_xlabel("volume $V/V_0$")
    ax.set_ylabel("enthalpy, in $B_0V_0$")
    ax.legend(loc="upper center")


def draw():
    fig, (a, b) = style.figure(2)
    left(a)
    right(b)
    fig.tight_layout()
    return fig


style.main(draw)
