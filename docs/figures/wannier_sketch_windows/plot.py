"""Sketch: entangled bands, the two energy windows, and the projectability.

A schematic, with no data.npz. The model is a chain with three orbitals per
cell: an s and a p orbital, which we want as Wannier functions, and a third
orbital with a wide band that crosses the p band and mixes with it. The
projectability of a state is its weight on the s and p orbitals. The left
panel shows the two energy windows of a run with given projections. The right
panel sorts the same states by projectability, with the thresholds of the
automatic run of the page, 0.95 and 0.01. The rule is the one of
defuqumat/wannier/pao.py, select_states: a multiplet with p >= proj_max is
frozen, one with p >= proj_min is kept for the disentanglement, the rest is
left out. Its energy part (every state up to froz_above_edge = 2 eV above the
edge is also frozen, whatever its p) is not drawn here.
"""
import numpy as np
import style

MIX = 0.22                      # the coupling of the wide band to the p band
OUTER, FROZEN = 4.6, 0.0        # the upper edges of the outer and of the frozen window
P_MAX, P_MIN = 0.95, 0.01


def hamiltonian(k):
    s = -1.5 - 1.0 * np.cos(k)
    p = 2.0 + 0.8 * np.cos(k)
    wide = 0.4 + 4.5 * (1 - np.cos(k))
    return np.array([[s, 0.25 * np.sin(k), 0.0],
                     [0.25 * np.sin(k), p, MIX],
                     [0.0, MIX, wide]])


def solve():
    k = np.linspace(-np.pi, np.pi, 601)
    energy, weight = [], []
    for kk in k:
        w, v = np.linalg.eigh(hamiltonian(kk))
        energy.append(w)
        weight.append((np.abs(v[:2]) ** 2).sum(axis=0))
    return k, np.array(energy), np.array(weight)


K, ENERGY, WEIGHT = solve()
assert ENERGY[:, 0].max() < FROZEN < ENERGY[:, 1].min(), "the frozen window holds the lowest band"
assert (WEIGHT < P_MIN).any() and (WEIGHT[:, 0] > P_MAX).all()


def axes(ax):
    ax.set_xlim(-np.pi, np.pi)
    ax.set_ylim(-3.0, 10.2)
    ax.set_xticks([-np.pi, 0, np.pi], [r"$-\pi$", "0", r"$\pi$"])
    ax.set_xlabel("$k$")


def windows(ax):
    ax.axhspan(-3.0, OUTER, color=style.color(0), alpha=0.10, lw=0)
    ax.axhspan(-3.0, FROZEN, color=style.color(0), alpha=0.22, lw=0)
    for band in range(3):
        ax.plot(K, ENERGY[:, band], color=style.ink())
    for level, name in ((OUTER, "outer window"), (FROZEN, "frozen window")):
        ax.axhline(level, color=style.color(0), lw=1.0)
        ax.text(0.0, level - 0.15, name, ha="center", va="top", fontsize=9, color=style.color(0))
    ax.text(0.0, 8.6, "left out", ha="center", va="center", fontsize=9, color=style.ink2())
    axes(ax)
    ax.set_ylabel("energy")
    ax.set_title("windows: 3 bands, 2 functions", fontsize=10)


def projectability(ax):
    groups = ((WEIGHT >= P_MAX, style.color(0), r"$p \geq %.2f$: kept exactly" % P_MAX),
              ((WEIGHT < P_MAX) & (WEIGHT >= P_MIN), style.color(3), "between: disentangled"),
              (WEIGHT < P_MIN, style.ink2(), r"$p < %.2f$: left out" % P_MIN))
    for mask, color, label in groups:
        for band in range(3):
            ax.plot(K, np.where(mask[:, band], ENERGY[:, band], np.nan), color=color, lw=2.2,
                    label=label if band == 0 else None)
    handles, labels = ax.get_legend_handles_labels()
    seen = dict(zip(labels, handles))
    for mask, color, label in groups:
        if label not in seen:
            seen[label] = ax.plot([], [], color=color, lw=2.2)[0]
    ax.legend([seen[g[2]] for g in groups], [g[2] for g in groups], loc="upper center",
              fontsize=8)
    axes(ax)
    ax.set_title("projectability $p$ of each state", fontsize=10)


def draw():
    fig, (a, b) = style.figure(2, sharey=True)
    windows(a)
    projectability(b)
    fig.tight_layout()
    return fig


style.main(draw)
