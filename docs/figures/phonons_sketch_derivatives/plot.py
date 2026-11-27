"""Sketch: the second derivatives of the energy, as a table.

A schematic, with no data.npz. The three perturbations of an insulator are a
uniform electric field, a displacement of the atoms and a strain. Each first
derivative of the energy is a quantity one can measure, and each pair of
perturbations gives one second derivative. The table is symmetric, so only
six cells are filled. Each cell names the quantity, the page of the guide and
the call.
"""
from matplotlib.patches import Rectangle
import style

AXES = ((r"electric field $\mathcal{E}$", r"polarization $P = -\frac{1}{\Omega}\,\partial E/\partial\mathcal{E}$"),
        (r"displacement $u$", r"force $F = -\partial E/\partial u$"),
        (r"strain $\epsilon$", r"stress $\sigma = -\frac{1}{\Omega}\,\partial E/\partial\epsilon$"))

# (row, column): name, symbol, page, call, color index
CELLS = {
    (0, 0): ("dielectric constant", r"$\epsilon^\infty$", "this page",
             "get_dielectric_tensor()", 0),
    (0, 1): ("Born effective charges", r"$Z^*$", "this page", "get_born_charges()", 0),
    (1, 1): ("force constants, phonons", r"$C_{I\alpha,J\beta}$", "this page",
             "get_phonons()", 0),
    (0, 2): ("piezoelectric tensor", r"$e_{k,ij}$", "Strain and polarization couplings",
             "get_piezoelectric_tensor()", 1),
    (1, 2): ("internal strain", "", "not computed: the strain\nresponses are clamped-ion",
             "", None),
    (2, 2): ("elastic constants", r"$C_{ijkl}$", "Stress and the cell",
             "get_elastic_constants()", 2),
}
W, H = 3.0, 1.5                          # the size of one cell


def draw():
    fig, ax = style.figure(1)
    fig.set_size_inches(10.4, 5.4)
    for k, (name, first) in enumerate(AXES):
        ax.text((k + 0.5) * W, 3 * H + 0.62, name, ha="center", va="bottom", fontsize=11,
                fontweight="bold")
        ax.text((k + 0.5) * W, 3 * H + 0.15, first, ha="center", va="bottom", fontsize=9)
        ax.text(-0.15, (2.5 - k) * H, name, ha="right", va="center", fontsize=11,
                fontweight="bold")
    for row in range(3):
        for col in range(3):
            x, y = col * W, (2 - row) * H
            if col < row:
                ax.add_patch(Rectangle((x, y), W, H, fill=False, ec=style.ink2(), lw=0.6,
                                       ls=":"))
                ax.text(x + 0.5 * W, y + 0.5 * H, "the same as\nacross the diagonal",
                        ha="center", va="center", fontsize=8, color=style.ink2())
                continue
            name, symbol, page, call, index = CELLS[(row, col)]
            color = style.ink2() if index is None else style.color(index)
            ax.add_patch(Rectangle((x, y), W, H, fc=color, alpha=0.13, lw=0))
            ax.add_patch(Rectangle((x, y), W, H, fill=False, ec=color, lw=1.2))
            title = name + ("  " + symbol if symbol else "")
            ax.text(x + 0.5 * W, y + H - 0.2, title, ha="center", va="top", fontsize=10)
            ax.text(x + 0.5 * W, y + 0.5 * H - 0.08, page, ha="center", va="center",
                    fontsize=9, color=color if index is not None else style.ink2())
            if call:
                ax.text(x + 0.5 * W, y + 0.17, call, ha="center", va="bottom", fontsize=8,
                        family="DejaVu Sans Mono")
    ax.text(1.5 * W, -0.28,
            r"one more derivative:  $\mathcal{E}\mathcal{E}u$ is the Raman tensor (Raman and infrared),"
            "\n"
            r"$\mathcal{E}\mathcal{E}\epsilon$ is the elasto-optic tensor (Strain and polarization couplings)",
            ha="center", va="top", fontsize=9)
    ax.set_xlim(-2.6, 3 * W + 0.1)
    ax.set_ylim(-1.1, 3 * H + 1.15)
    ax.axis("off")
    fig.tight_layout()
    return fig


style.main(draw)
