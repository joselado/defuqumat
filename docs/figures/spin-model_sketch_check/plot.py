"""Sketch: the spin waves of a Heisenberg chain against its frozen spirals.

A schematic, with no data.npz. The chain is H = -sum_n (J1 e_n.e_(n+1) +
J2 e_n.e_(n+2)) with unit vectors e_n and a moment M per atom, in Bohr
magnetons. The line is 4 [E(q) - E(0)] / M, from the energy of the frozen
spiral. The points are the precession frequencies of a chain of 24 moments,
from the equation of motion (M/2) de_n/dt = e_n x dE/de_n, integrated in
time from a small spin wave.
"""
import numpy as np
import style

J = (1.0, -0.15)             # first and second neighbours, in units of J1
M = 0.6                      # moment per atom, in Bohr magnetons
N = 24                       # atoms of the simulated chain


def spiral_energy(q):
    """E(q) - E(0) of the flat spiral, per atom."""
    return sum(Jn * (1 - np.cos((n + 1) * q)) for n, Jn in enumerate(J))


def gradient(e):
    """dE/de_n of the chain."""
    return -sum(Jn * (np.roll(e, n + 1, 0) + np.roll(e, -(n + 1), 0))
                for n, Jn in enumerate(J))


def frequency(index, amplitude=1e-3, dt=0.004, steps=3000):
    """The precession frequency of the spin wave with q = 2 pi index / N."""
    q = 2 * np.pi * index / N
    n = np.arange(N)
    e = np.stack([amplitude * np.cos(q * n), amplitude * np.sin(q * n), np.ones(N)], axis=1)
    e /= np.linalg.norm(e, axis=1)[:, None]

    def rate(e):
        return np.cross(e, gradient(e)) / (0.5 * M)

    phase = []
    for _ in range(steps):                       # fourth-order Runge-Kutta
        k1 = rate(e)
        k2 = rate(e + 0.5 * dt * k1)
        k3 = rate(e + 0.5 * dt * k2)
        k4 = rate(e + dt * k3)
        e = e + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        phase.append(np.angle(e[0, 0] + 1j * e[0, 1]))
    phase = np.unwrap(phase)
    return abs(phase[-1] - phase[0]) / (dt * (steps - 1))


INDEX = np.arange(0, N // 2 + 1)
FREQUENCIES = [frequency(i) for i in INDEX]      # computed once, drawn in both themes


def draw():
    fig, ax = style.figure()
    q = np.linspace(0.0, np.pi, 300)
    ax.plot(q, 4 * spiral_energy(q) / M, color=style.color(0),
            label=r"$4\,[E(q) - E(0)]/M$, from the frozen spirals")
    ax.plot(2 * np.pi * INDEX / N, FREQUENCIES, "o", color=style.color(1),
            mec=style.ink(), mew=0.5, label="precession frequency of the moments", zorder=4,
            clip_on=False)
    ax.set_xticks([0, np.pi / 2, np.pi], ["0", r"$\pi/2$", r"$\pi$"])
    ax.set_xlim(0, np.pi)
    ax.set_ylim(bottom=0)
    ax.set_xlabel(r"$q$ (angle between neighbours)")
    ax.set_ylabel(r"$\hbar\omega(q)$, in units of $J_1$")
    ax.legend(loc="upper left")
    return fig


style.main(draw)
