"""Sketch: the Stoner picture of a band magnet.

A schematic, with no data.npz. One band with a semicircular density of states
N(e) per spin, of half-width 1, holds n electrons per atom. The two spin
channels are shifted rigidly by -D/2 and +D/2, and the splitting is D = I m
with m = n_up - n_down. The energy is the band energy minus I m^2 / 4. For a
small moment it is (m^2 / 4 N(E_F)) (1 - I N(E_F)), the Stoner criterion.
"""
import numpy as np
import style

N_EL = 1.7                       # electrons per atom, in a band that holds 2
E = np.linspace(-1.0, 1.0, 4001)
DOS = 2.0 / np.pi * np.sqrt(1.0 - E**2)             # states per spin
FILLED = np.concatenate([[0.0], np.cumsum(0.5 * (DOS[1:] + DOS[:-1]) * np.diff(E))])
BAND = np.concatenate([[0.0], np.cumsum(0.5 * ((E * DOS)[1:] + (E * DOS)[:-1])
                                        * np.diff(E))])


def level(count):
    """The energy up to which one spin channel holds `count` electrons."""
    return np.interp(count, FILLED, E)


def energy(m, stoner):
    """The energy of the moment m, with the nonmagnetic state as zero."""
    up, down = level(0.5 * (N_EL + m)), level(0.5 * (N_EL - m))
    band = np.interp(up, E, BAND) + np.interp(down, E, BAND)
    return band - 2.0 * np.interp(level(0.5 * N_EL), E, BAND) - 0.25 * stoner * m**2


E_F0 = level(0.5 * N_EL)
N_F = np.interp(E_F0, E, DOS)                       # N(E_F) per spin
M = np.linspace(0.0, 2.0 - N_EL, 301)
WEAK, STRONG = 0.7 / N_F, 1.3 / N_F                 # I N(E_F) = 0.7 and 1.3


def fermi_level(split):
    """The common Fermi level of two channels shifted by -split/2 and +split/2."""
    trial = np.linspace(-2.0, 2.0, 8001)
    count = (np.interp(trial + 0.5 * split, E, FILLED)
             + np.interp(trial - 0.5 * split, E, FILLED))
    return np.interp(N_EL, count, trial)


def dos_panel(ax, split, title):
    fermi = fermi_level(split) - E_F0               # energies from the old Fermi level
    for sign, shift, color in ((+1, -0.5 * split, style.color(0)),
                               (-1, +0.5 * split, style.color(1))):
        e = E + shift - E_F0
        ax.plot(sign * DOS, e, color=color)
        ax.fill_betweenx(e, 0.0, sign * DOS, where=e <= fermi, color=color, alpha=0.35,
                         lw=0)
    ax.axhline(fermi, **style.reference())
    ax.text(0.72, fermi + 0.04, r"$E_F$", ha="right", va="bottom", fontsize=10)
    style.zero_line(ax, vertical=True)
    ax.text(0.97, 0.03, "majority", transform=ax.transAxes, ha="right",
            color=style.color(0), fontsize=9)
    ax.text(0.03, 0.03, "minority", transform=ax.transAxes, color=style.color(1),
            fontsize=9)
    ax.set_title(title, fontsize=10)
    ax.set_xlim(-0.75, 0.75)
    ax.set_ylim(-2.1, 1.3)
    ax.set_xticks([])
    ax.set_xlabel("density of states")


def draw():
    fig, (a, b, c) = style.figure(3, gridspec_kw={"width_ratios": [1.0, 1.0, 1.25]})
    dos_panel(a, 0.0, r"$I\,N(E_F) < 1$: no moment")
    a.set_ylabel(r"$E$ (half band widths)")
    m_star = M[np.argmin(energy(M, STRONG))]
    split = STRONG * m_star                         # the splitting, D = I m
    dos_panel(b, split, r"$I\,N(E_F) > 1$: the bands split")
    top = 0.5 * split + 1.0 - E_F0                  # the top of the minority band
    for edge in (top, top - split):                 # the tops of the two bands
        b.plot([0.0, 0.45], [edge, edge], color=style.ink2(), lw=0.7, ls=":")
    b.annotate("", xy=(0.40, top), xytext=(0.40, top - split),
               arrowprops=dict(arrowstyle="<->", color=style.ink(), lw=0.9,
                               shrinkA=0, shrinkB=0))
    b.text(0.44, top - 0.3 * split, r"$\Delta = I\,m$", ha="left", va="center",
           fontsize=10)
    b.set_yticklabels([])

    for k, (stoner, label) in enumerate(((WEAK, "0.7"), (STRONG, "1.3"))):
        curve = energy(M, stoner)
        c.plot(M, curve, color=style.color(k + 2), label=r"$I\,N(E_F) = %s$" % label)
        best = np.argmin(curve)
        c.plot(M[best], curve[best], "o", color=style.color(k + 2), ms=7,
               mec=style.ink(), mew=0.8, zorder=4, clip_on=False)
    style.zero_line(c)
    c.axvline(2.0 - N_EL, color=style.ink2(), lw=0.8, ls=":")
    c.text(2.0 - N_EL - 0.006, 0.8 * energy(M, WEAK).max(), "majority band full",
           rotation=90, ha="right", va="top", fontsize=8, color=style.ink2())
    c.set_xlim(0.0, 2.0 - N_EL + 0.012)
    c.set_xlabel(r"$m = n_\uparrow - n_\downarrow$ ($\mu_B$ per atom)")
    c.set_ylabel(r"$E(m) - E(0)$ (half band widths)")
    c.legend(loc="upper left")
    fig.tight_layout()
    return fig


style.main(draw)
