"""Sketch: the flow of the Wannier charge centres of a trivial and of a Z2 insulator.

A schematic, with no data.npz. The model is the Bernevig-Hughes-Zhang model on
a square lattice, four bands, with a constant term that mixes the two spins
and breaks inversion:

    H(k) = [[h(k), C], [C^dagger, h*(-k)]],   C = DELTA [[0, -1], [1, 0]],
    h(k) = A (sin k1 sigma_x + sin k2 sigma_y) + (M - 2 B (2 - cos k1 - cos k2)) sigma_z.

The centres are the phases of the eigenvalues of the Wilson loop along k1, as
on the page. The script checks time reversal and the gap, follows the two
centres from k2 = 0 to 1/2, and counts how many times they cross a line.
"""
import numpy as np
import style

A, B, DELTA = 1.0, 0.5, 0.3
MASSES = (-1.0, 1.0)
TITLES = (r"trivial, $\nu = 0$", r"quantum spin Hall, $\nu = 1$")
NLOOP, NPUMP = 80, 81
REFERENCE = 0.25                 # the line that the crossings are counted against


def block(k1, k2, mass):
    m = mass - 2 * B * (2 - np.cos(k1) - np.cos(k2))
    return np.array([[m, A * (np.sin(k1) - 1j * np.sin(k2))],
                     [A * (np.sin(k1) + 1j * np.sin(k2)), -m]])


def hamiltonian(k1, k2, mass):
    c = DELTA * np.array([[0.0, -1.0], [1.0, 0.0]])
    return np.block([[block(k1, k2, mass), c], [c.conj().T, block(-k1, -k2, mass).conj()]])


def check_time_reversal(mass):
    """T = i s_y K: U H(k)^* U^dagger = H(-k), at a general k."""
    u = np.kron(np.array([[0.0, 1.0], [-1.0, 0.0]]), np.eye(2))
    k1, k2 = 0.37, -1.21
    assert np.allclose(u @ hamiltonian(k1, k2, mass).conj() @ u.T, hamiltonian(-k1, -k2, mass))
    inversion = np.kron(np.eye(2), np.diag([1.0, -1.0]))
    broken = inversion @ hamiltonian(k1, k2, mass) @ inversion - hamiltonian(-k1, -k2, mass)
    assert abs(broken).max() > 0.1, "the model should have no inversion centre"


def occupied(k1, k2, mass):
    w, v = np.linalg.eigh(hamiltonian(k1, k2, mass))
    assert w[2] - w[1] > 0.2, "the gap must stay open"
    return v[:, :2]


def centres(k2, mass):
    """The Wannier charge centres of the loop along k1 at fixed k2, in units of a1."""
    k1 = 2 * np.pi * np.arange(NLOOP) / NLOOP
    states = [occupied(k, k2, mass) for k in k1]
    loop = np.eye(2)
    for bra, ket in zip(states, states[1:] + states[:1]):
        u, _, vh = np.linalg.svd(bra.conj().T @ ket)
        loop = loop @ (u @ vh)
    return np.sort(np.angle(np.linalg.eigvals(loop))) / (2 * np.pi)


def follow(flow):
    """Follow each centre by continuity, without the jumps of the branch cut."""
    out = [flow[0]]
    for row in flow[1:]:
        last = out[-1]
        best = min((row, row[::-1]),
                   key=lambda r: np.abs(r - last - np.round(r - last)).sum())
        out.append(best - np.round(best - last))
    return np.array(out)


def crossings(branches):
    """How many times the branches cross the line REFERENCE, or one of its images."""
    start, end = branches[0], branches[-1]
    return int(np.abs(np.floor(end - REFERENCE) - np.floor(start - REFERENCE)).sum())


def panel(ax, mass, title, expected):
    check_time_reversal(mass)
    pump = np.linspace(0.0, 0.5, NPUMP)
    flow = np.array([centres(2 * np.pi * t, mass) for t in pump])
    branches = follow(flow)
    # Kramers pairs at the two time-reversal-invariant lines
    for end in (branches[0], branches[-1]):
        assert abs((end[0] - end[1]) - np.round(end[0] - end[1])) < 1e-6
    count = crossings(branches)
    assert count % 2 == expected, (mass, count)
    for n in range(2):
        shown = branches[:, n] - np.round(np.median(branches[:, n]))
        ax.plot(pump, shown, color=style.color(n), lw=2.0, clip_on=False)
    ax.axhline(REFERENCE, **style.reference())
    ax.text(0.49, REFERENCE + 0.02,
            "crossed %d time%s" % (count, "" if count == 1 else "s"),
            ha="right", va="bottom", fontsize=9)
    ax.set_xlim(0.0, 0.5)
    ax.set_ylim(-0.5, 0.5)
    ax.set_xticks([0.0, 0.25, 0.5], ["0", "1/4", "1/2"])
    ax.set_yticks([-0.5, 0.0, 0.5], ["$-1/2$", "0", "1/2"])
    ax.set_xlabel(r"$k_2$ (units of $\mathbf{b}_2$)")
    ax.set_title(title, fontsize=10)


def draw():
    fig, axs = style.figure(2, sharey=True)
    for ax, mass, title, expected in zip(axs, MASSES, TITLES, (0, 1)):
        panel(ax, mass, title, expected)
    axs[0].set_ylabel(r"centre along $\mathbf{a}_1$ (units of $a_1$)")
    axs[0].text(0.012, -0.44, "a Kramers pair\nat each end", ha="left", va="bottom", fontsize=9)
    fig.tight_layout()
    return fig


style.main(draw)
