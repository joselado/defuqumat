"""Sketch: the tunnelling junction, the decay into the vacuum, and the tip of Tersoff and Hamann.

A schematic, with no data.npz. Left: the energies of a junction with a
positive sample bias V, so the Fermi level of the tip is eV above the one of
the sample and the electrons go from the tip into the empty states of the
sample. Middle: |psi|^2 = exp(-2 kappa z) with kappa^2 = kappa_0^2 +
k_par^2, for kappa_0 = 0.5269 1/bohr (the value of graphene on the page) and
for k_par = 0 and k_par = |K| = 4 pi / (3 a), a = 4.6511 bohr. Right: the
density of states of two plane waves above a row of atoms,
|exp(-kappa_0 z) + c cos(G x) exp(-kappa_G z)|^2 with G = 2 pi / a.
"""
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
import style

KAPPA0 = 0.5269                         # 1/bohr
A = 4.6511                              # bohr
K = 4 * np.pi / (3 * A)                 # the K point of graphene, 1/bohr
PHI, BIAS, GAP = 4.5, 1.5, 5.0          # work function and eV (in eV), tip distance (drawing)


def arrow(ax, start, end, color, lw=1.4, scale=10):
    ax.add_patch(FancyArrowPatch(start, end, color=color, arrowstyle="-|>",
                                 mutation_scale=scale, lw=lw, shrinkA=0, shrinkB=0,
                                 zorder=5))


def junction(ax):
    bottom = -3.2
    ax.add_patch(Rectangle((-3.0, bottom), 3.0, -bottom, color=style.ink2(), alpha=0.30, lw=0))
    ax.add_patch(Rectangle((GAP, bottom), 3.0, BIAS - bottom, color=style.ink2(), alpha=0.30,
                           lw=0))
    ax.plot([-3.0, 0.0], [0.0, 0.0], color=style.ink(), lw=1.2)
    ax.plot([GAP, GAP + 3.0], [BIAS, BIAS], color=style.ink(), lw=1.2)
    # the barrier: the vacuum level of the sample and of the tip
    ax.plot([0.0, 0.0, GAP, GAP], [bottom, PHI, PHI + BIAS, bottom], color=style.ink(), lw=1.2)
    # the window that the bias opens
    ax.add_patch(Rectangle((-3.0, 0.0), GAP + 3.0, BIAS, color=style.color(1), alpha=0.30,
                           lw=0))
    arrow(ax, (GAP - 0.2, BIAS + 0.45), (0.2, BIAS + 0.45), style.color(1))
    ax.text(0.5 * GAP, BIAS + 0.6, "electrons", color=style.color(1), ha="center",
            va="bottom", fontsize=9)
    # an empty state of the sample inside the window, with its tail in the vacuum
    level = 0.5 * BIAS
    kappa = 0.75
    z_in, z_out = np.linspace(-3.0, 0.0, 200), np.linspace(0.0, GAP, 200)
    wave_k = 4.2
    phase = np.arctan2(kappa, wave_k)       # cos(k z + phase) matches exp(-kappa z) at z = 0
    inside = np.cos(wave_k * z_in + phase) / np.cos(phase)
    ax.plot(z_in, level + 0.6 * inside, color=style.color(0))
    ax.plot(z_out, level + 0.6 * np.exp(-kappa * z_out), color=style.color(0))
    ax.plot([-3.0, GAP], [level, level], color=style.ink2(), lw=0.6, ls=":")
    ax.text(0.5 * GAP, -0.3, r"tail $e^{-\kappa z}$" "\n" r"$\kappa^2 = V_{\rm vac} - E$",
            color=style.color(0), ha="center", va="top", fontsize=9)
    ax.text(-1.5, PHI + 1.9, "sample", ha="center", va="bottom", fontsize=10)
    ax.text(0.5 * GAP, PHI + 1.9, "vacuum", ha="center", va="bottom", fontsize=10)
    ax.text(GAP + 1.5, PHI + 1.9, "tip", ha="center", va="bottom", fontsize=10)
    ax.text(-2.9, -0.12, r"$E_F$", ha="left", va="top", fontsize=9)
    ax.text(GAP + 2.9, BIAS + 0.08, r"$E_F + eV$", ha="right", va="bottom", fontsize=9)
    ax.text(0.5 * GAP, PHI + 1.0, r"$V_{\rm vac}$", ha="center", va="bottom", fontsize=9)
    ax.annotate("", xy=(0.0, bottom - 0.45), xytext=(GAP, bottom - 0.45),
                arrowprops=dict(arrowstyle="<-", color=style.ink(), lw=0.9))
    ax.text(0.5 * GAP, bottom - 0.6, r"$z$", ha="center", va="top", fontsize=9)
    ax.set_xlim(-3.2, GAP + 3.2)
    ax.set_ylim(bottom - 1.3, PHI + 2.8)
    ax.axis("off")


def decay(ax):
    z = np.linspace(0.0, 8.0, 200)
    for k_par, name, color in ((0.0, r"$k_\parallel = 0$", 0),
                               (K, r"$k_\parallel = |K|$ of graphene", 1)):
        kappa = np.sqrt(KAPPA0 ** 2 + k_par ** 2)
        ax.semilogy(z, np.exp(-2 * kappa * z), color=style.color(color), label=name)
        ax.text(7.9, np.exp(-2 * kappa * 6.3) * 9, "ten times less\nevery %.1f bohr"
                % (np.log(10) / (2 * kappa)), color=style.color(color), ha="right",
                va="bottom", fontsize=8)
    ax.set_xlim(0, 8)
    ax.set_ylim(1e-8, 2)
    ax.set_xlabel(r"$z$ (bohr)")
    ax.set_ylabel(r"$|\psi|^2$ in the vacuum")
    ax.legend(loc="lower left", title=r"$\kappa = \sqrt{\kappa_0^2 + k_\parallel^2}$")


def tersoff_hamann(ax):
    g = 2 * np.pi / A
    kappa_g = np.sqrt(KAPPA0 ** 2 + g ** 2)
    x = np.linspace(-1.5 * A, 1.5 * A, 300)
    z = np.linspace(1.2, 4.6, 200)
    xx, zz = np.meshgrid(x, z)
    rho = (np.exp(-KAPPA0 * zz) + 1.6 * np.cos(g * xx) * np.exp(-kappa_g * zz)) ** 2
    levels = 10.0 ** np.array([-1.0, -0.5])
    ax.contour(xx, zz, rho, levels=levels, colors=style.ink2(), linewidths=0.6)
    current = 10.0 ** -1.5
    ax.contour(xx, zz, rho, levels=[current], colors=style.color(1), linewidths=1.8)
    height = 5.6
    ax.plot([x[0], x[-1]], [height, height], color=style.color(0), ls="--", lw=1.4)
    for atom in (-A, 0.0, A):
        ax.add_patch(Circle((atom, 0.0), 0.45, color=style.ink2(), zorder=3))
    # the tip, on the contour of constant current above an atom
    column = rho[:, np.argmin(np.abs(x))]
    z_tip = z[np.argmin(np.abs(column - current))]
    ax.add_patch(Circle((0.0, z_tip + 0.55), 0.55, fill=False, ec=style.ink(), lw=1.4, zorder=5))
    ax.text(0.8, z_tip + 0.75, "tip, an s orbital", ha="left", va="center", fontsize=9)
    ax.text(x[0], z_tip + 0.3, "constant current", color=style.color(1), ha="left",
            va="bottom", fontsize=9)
    ax.text(x[0], height + 0.12, "constant height", color=style.color(0), ha="left",
            va="bottom", fontsize=9)
    ax.text(0.0, -0.75, "atoms of the surface", ha="center", va="top", fontsize=9)
    ax.text(0.0, 6.75, r"$I \propto \rho(\mathbf{r}_{\rm tip}, E)$", ha="center",
            va="bottom", fontsize=10)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(-1.6, 7.6)
    ax.set_aspect("equal")
    ax.axis("off")


def draw():
    fig, (a, b, c) = style.figure(3, gridspec_kw={"width_ratios": [1.1, 0.9, 1.15]})
    junction(a)
    decay(b)
    tersoff_hamann(c)
    fig.tight_layout()
    return fig


style.main(draw)
