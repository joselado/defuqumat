"""P203 harness: the identities of the spiral PDOS that need a ground state.

Usage: identities.py <worktree> wedge <zigzag|zigzag60|fcc-si|helix>
       identities.py <worktree> supercell <h2|o2-us|o2-paw|o2-usrel|nii>
       identities.py <worktree> grid

``wedge`` (V4, V4g): one diagonalisation at the starting density on the wedge of
the spin space group and one on the whole grid (``nosym``), then the new code on
both: the occupation-weighted ``(n, s_x, s_y, s_z)`` per orbital, the PDOS along
``z`` and ``local`` (Gaussian and optimised tetrahedra) in the window, the Löwdin
charges and ``<S>``. The wrong rules go through ``atomic_projections``'
``_wrong_rule`` and ``symmetrize = False``, and the axial ``<S>`` rule by hand.

``supercell`` (V5, V5p, V6, V7, V11): the spiral's SCF, its states re-solved at
its density, the supercell diagonalised once at the unfolded density (with the
turned ``becsum`` for PAW), and the PDOS of both along ``z`` and ``local``, per
atom of the supercell against the spiral, in the window; the site angular
momenta, turned onto each cell, with the arm of the exchanged spheres.

``grid`` (V10): ``run_pdos(grid=(1, 1, 8))`` on the hydrogen spiral at its SCF
density against a system read with ``K_POINTS 1 1 8`` diagonalised there.

Every comparison prints its number and the size it is measured against. The
cells are chosen for cost (identities hold at any cutoff and mesh).
"""
import copy
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
import defuqumat  # noqa: E402

print("defuqumat from", defuqumat.__file__, flush=True)
import jax.numpy as jnp  # noqa: E402

from defuqumat.io.pwin import parse_pw_input  # noqa: E402
from defuqumat.projwfc.angular_momentum import angular_momenta  # noqa: E402
from defuqumat.projwfc.projections import (  # noqa: E402
    atomic_projections, calculation_channels, spin_columns,
)
from defuqumat.pseudo import read_upf  # noqa: E402
from defuqumat.scf.driver import Calculation, run_scf  # noqa: E402
from defuqumat.system.builder import build_system  # noqa: E402
from defuqumat.workflows.nscf import fixed_density_states  # noqa: E402
from defuqumat.workflows.pdos import project_states, site_moments  # noqa: E402
from defuqumat.workflows.spiral import unfold_spiral_density  # noqa: E402

PSEUDO = root / "tests" / "data" / "pseudo"
QE = root / "tests" / "data" / "qe"
SOLVE = 1.0e-10
T0 = time.time()


def stamp():
    return f"t={time.time() - T0:.0f}s"


def build(text):
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    return system, pseudos


def weights_of(calc, eig):
    w, levels = calc.occupations(jnp.asarray(eig))
    return np.asarray(w), levels


def window_top(eigs, degauss):
    """Below the lowest top band of every run, minus six widths (rule D4)."""
    return min(float(np.asarray(e)[..., -1].min()) for e in eigs) - 6.0 * degauss


# --------------------------------------------------------------------------
# wedge
# --------------------------------------------------------------------------

ZIGZAG = root / "tests" / "unit" / "test_spiral_symmetry.py"


def zigzag_text(angle1="90.0"):
    text = ZIGZAG.read_text()
    start = text.index('ZIGZAG = """\\\n') + len('ZIGZAG = """\\\n')
    body = text[start:text.index('"""', start)]
    return body.replace("angle1(1) = 90.0", f"angle1(1) = {angle1}")


def fcc_si_text():
    return ((QE / "h-fcc-spiral-scan.in").read_text()
            .replace("nosym = .true., noinv = .true.", "noinv = .true.")
            .replace("spiral_q(3) = 0.0", "spiral_q(3) = 0.125")
            .replace("angle1(1) = 90.0", "angle1(1) = 60.0")
            .replace(" H  1.008  H.pz-vbc.UPF", " Si 28.086 Si.pz-vbc.UPF")
            .replace("\n H ", "\n Si ").replace("ecutwfc = 25.0", "ecutwfc = 12.0")
            .replace("degauss = 0.01,", "degauss = 0.05,").replace("nbnd = 8", "nbnd = 12"))


def helix_text(x=0.2):
    """Cell (d): three silicon atoms on a 3_1 helix, the one cell with m mixing,
    a nonzero q . f and an operation that is not its own inverse."""
    return f""" &control
    calculation = 'scf'
 /
 &system
    ibrav = 4, celldm(1) = 8.0, celldm(3) = 1.2,
    nat = 3, ntyp = 1, ecutwfc = 12.0,
    occupations = 'smearing', smearing = 'gaussian', degauss = 0.05
    noncolin = .true.
    starting_magnetization(1) = 0.6
    angle1(1) = 60.0, angle2(1) = 0.0
    spiral_q(1) = 0.0, spiral_q(2) = 0.0, spiral_q(3) = 0.25
    nbnd = 24
 /
 &electrons
    conv_thr = 1.0d-10
 /
ATOMIC_SPECIES
 Si 28.086 Si.pz-vbc.UPF
ATOMIC_POSITIONS (crystal)
 Si {x:.6f} 0.000000 0.000000
 Si 0.000000 {x:.6f} 0.333333333333
 Si {-x:.6f} {-x:.6f} 0.666666666667
K_POINTS {{automatic}}
 3 3 4 0 0 0
"""


def nosym(text):
    if "noinv = .true." in text:
        return text.replace("noinv = .true.", "noinv = .true., nosym = .true.")
    return text.replace("    noncolin = .true.", "    noncolin = .true.\n    nosym = .true.")


def solve_at_start(text):
    system, pseudos = build(text)
    calc = Calculation(system, pseudos)
    rho = calc.starting_density()
    t = time.time()
    calc, _, eig, psi = fixed_density_states(system, pseudos, rho, conv_thr=SOLVE,
                                             calculation=calc)
    print(f"  solved {system.kpoints.nk} k in {time.time() - t:.1f} s, nsym "
          f"{calc.symmetries.nsym if calc.symmetries is not None else 1}, "
          f"use_symmetry {calc.use_symmetry}", flush=True)
    w, levels = weights_of(calc, eig)
    return calc, np.asarray(eig), jnp.asarray(psi), w, levels


def summed(calc, psi, w, **kw):
    comp = atomic_projections(calc, psi, components="spin", **kw)
    return np.einsum("xkpb,kb->xp", comp, w[0])  # (4, nproj)


def wedge(case):
    text = {"zigzag": zigzag_text(), "zigzag60": zigzag_text("60.0"),
            "fcc-si": fcc_si_text(), "helix": helix_text()}[case]
    print(f"[wedge {case}] wedge:", flush=True)
    cw, ew, pw, ww, lw = solve_at_start(text)
    print(f"[wedge {case}] whole grid:", flush=True)
    cf, ef, pf, wf, lf = solve_at_start(nosym(text))
    nkw, nkf = cw.system.kpoints.nk, cf.system.kpoints.nk
    print(f"[wedge {case}] nk wedge {nkw} whole {nkf}; operations "
          f"{cw.symmetries.nsym}; weights {ww.sum():.12f} {wf.sum():.12f}", flush=True)
    assert nkw < nkf and cw.use_symmetry and not cf.use_symmetry
    ref = summed(cf, pf, wf)
    size = np.abs(ref).max(axis=1)
    print(f"[wedge {case}] whole grid sizes |n| {size[0]:.4f} |s_x| {size[1]:.4f} "
          f"|s_y| {size[2]:.4f} |s_z| {size[3]:.4f}", flush=True)
    rules = [("the rule", {}), ("(o) none", {"symmetrize": False}),
             ("(i) no-turn", {"_wrong_rule": "no-turn"}),
             ("(ii) minus", {"_wrong_rule": "minus"}),
             ("(iii) rotate", {"_wrong_rule": "rotate"}),
             ("(iv) unit-D", {"_wrong_rule": "unit-D"})]
    for name, kw in rules:
        got = summed(cw, pw, ww, **kw)
        d = np.abs(got - ref).max(axis=1)
        print(f"[wedge {case}] {name:14s} max|d n| {d[0]:.2e}  |d s_x| {d[1]:.2e}  "
              f"|d s_y| {d[2]:.2e}  |d s_z| {d[3]:.2e}", flush=True)
    degauss = float(cw.system.degauss) if getattr(cw.system, "degauss", None) else 0.05
    top = window_top([ew, ef], degauss)
    emin = min(ew.min(), ef.min()) - 0.1
    for axis in ("z", "local"):
        for scheme, width in (("gaussian", 0.01), ("tetrahedra_opt", None)):
            opts = dict(scheme=scheme, degauss=width, emin=emin, emax=top + 0.05,
                        delta_e=0.002, spin_axis=axis)
            try:
                a = project_states(cw, pw, ew, ww, **opts)
                b = project_states(cf, pf, ef, wf, **opts)
            except Exception as error:  # noqa: BLE001
                print(f"[wedge {case}] {axis} {scheme}: {type(error).__name__}: {error}",
                      flush=True)
                continue
            inside = a.energies < top
            d = np.abs(a.pdos_by_spin[..., inside] - b.pdos_by_spin[..., inside]).max()
            big = np.abs(b.pdos_by_spin[..., inside]).max()
            dq = np.abs(a.charges.charges_by_spin - b.charges.charges_by_spin).max()
            print(f"[wedge {case}] PDOS {axis:5s} {scheme:14s}: max|wedge - whole| "
                  f"{d:.2e} of {big:.3e} states/Ry in the window (top {top:.4f} Ry); "
                  f"Loewdin charges {dq:.2e}", flush=True)
            if axis == "local" and scheme == "gaussian":
                print(f"[wedge {case}] local axes wedge {np.round(a.spin_axes, 6).tolist()} "
                      f"whole {np.round(b.spin_axes, 6).tolist()} kept_z {a.kept_z}",
                      flush=True)
    sw = angular_momenta(cw, types.SimpleNamespace(wavefunctions=pw, occupations=ww))
    sf = angular_momenta(cf, types.SimpleNamespace(wavefunctions=pf, occupations=wf))
    print(f"[wedge {case}] <S> wedge - whole {np.abs(sw.spin - sf.spin).max():.2e} of "
          f"{np.abs(sf.spin).max():.3e}; <L> {np.abs(sw.orbital - sf.orbital).max():.2e} "
          f"of {np.abs(sf.orbital).max():.3e}", flush=True)
    # The axial rule of an ordinary magnetic run on the wedge sum, as the arm.
    from defuqumat.system.symmetry import atom_mapping, symmetrize_atom_cartesian_tensor

    raw = angular_momenta(copy.copy(cw), types.SimpleNamespace(
        wavefunctions=pw, occupations=ww))
    calc_raw = copy.copy(cw)
    calc_raw.use_symmetry = False
    unsym = angular_momenta(calc_raw, types.SimpleNamespace(wavefunctions=pw,
                                                            occupations=ww))
    mapping = atom_mapping(cw.system.cell, cw.system.structure, cw.symmetries)
    axial = symmetrize_atom_cartesian_tensor(unsym.spin, cw.system.cell, cw.symmetries,
                                             mapping, axial=True)
    print(f"[wedge {case}] <S> arms: unsymmetrised wedge {np.abs(unsym.spin - sf.spin).max():.2e}, "
          f"axial det(S) S {np.abs(axial - sf.spin).max():.2e}; rule "
          f"{np.abs(raw.spin - sf.spin).max():.2e}", flush=True)
    print(f"[wedge {case}] done {stamp()}", flush=True)


# --------------------------------------------------------------------------
# supercell
# --------------------------------------------------------------------------

CHAINS = {
    "h2": ("h2-chain-spiral.in", "h2-chain-4cell.in", ()),
    "o2-us": ("o2-chain-spiral-us.in", "o2-chain-4cell-us.in", ()),
    "o2-paw": ("o2-chain-spiral-us.in", "o2-chain-4cell-us.in",
               (("O.pz-rrkjus.UPF", "O.pz-kjpaw.UPF"),)),
    "o2-usrel": ("o2-chain-spiral-us.in", "o2-chain-4cell-us.in",
                 (("O.pz-rrkjus.UPF", "O.rel-pbe-n-rrkjus_psl.1.0.0.UPF"),
                  ("    noncolin = .true.\n",
                   "    noncolin = .true., lspinorb = .true., soc_scale = 0.0\n"))),
    "nii": ("nii-chain-spiral.in", "nii-chain-4cell.in", ()),
}


def text_of(name, swaps):
    text = (QE / name).read_text()
    for old, new in swaps:
        assert old in text, old
        text = text.replace(old, new)
    return text


def turned_becsum(blocks, cells, nat, q, sense=-1):
    out = []
    for block in blocks:
        if block is None:
            out.append(None)
            continue
        block = np.asarray(block)
        big = np.empty((4, cells * nat) + block.shape[2:], dtype=block.dtype)
        for j in range(cells):
            angle = sense * 2.0 * np.pi * q * j
            c, s = np.cos(angle), np.sin(angle)
            for a in range(nat):
                big[0, nat * j + a] = block[0, a]
                big[3, nat * j + a] = block[3, a]
                big[1, nat * j + a] = c * block[1, a] - s * block[2, a]
                big[2, nat * j + a] = s * block[1, a] + c * block[2, a]
        out.append(jnp.asarray(big))
    return tuple(out)


def about_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def supercell(name):
    spiral_in, supercell_in, swaps = CHAINS[name]
    stext, ctext = text_of(spiral_in, swaps), text_of(supercell_in, swaps)
    system, pseudos = build(stext)
    calc = Calculation(system, pseudos)
    if calc.qq_so is not None:
        qq = np.asarray(calc.qq_so)
        print(f"[{name}] max |qq_so| spin off-diagonal {max(np.abs(qq[0, 1]).max(), np.abs(qq[1, 0]).max()):.3e} "
              f"of diagonal {np.abs(qq[0, 0]).max():.3e}", flush=True)
    result = run_scf(system, pseudos, calculation=calc, conv_thr=1e-10 if name != "nii" else 1e-9,
                     mixing_beta=0.3, max_iterations=200)
    rho = np.asarray(result.density)
    print(f"[{name}] spiral SCF converged={result.converged} iterations={result.iterations} "
          f"max|m_perp| {np.abs(rho[1:3]).max():.3e} max|m_z| {np.abs(rho[3]).max():.3e} {stamp()}", flush=True)
    extra = {"becsum": result.becsum} if calc.is_paw else {}
    unit, _, eig_u, psi_u = fixed_density_states(system, pseudos, result.density,
                                                 conv_thr=SOLVE, **extra)
    w_u, lev_u = weights_of(unit, eig_u)
    sys_c, pse_c = build(ctext)
    if name in ("nii", "o2-usrel"):
        sys_c = sys_c.with_soc_scale(0.0) if hasattr(sys_c, "with_soc_scale") else sys_c
    scalc = Calculation(sys_c, pse_c)
    grid_u, grid_s = unit.basis.dense.grid, scalc.basis.dense.grid
    cells = sys_c.structure.nat // system.structure.nat
    assert grid_s == (grid_u[0], grid_u[1], cells * grid_u[2]), (grid_u, grid_s)
    q = float(system.spiral_q[2])
    lab = unfold_spiral_density(rho, system.spiral_q, (1, 1, cells), grid_s)
    sextra = ({"becsum": turned_becsum(result.becsum, cells, system.structure.nat, q)}
              if scalc.is_paw else {})
    scalc, _, eig_s, psi_s = fixed_density_states(sys_c, pse_c, lab, conv_thr=SOLVE,
                                                  calculation=scalc, **sextra)
    w_s, lev_s = weights_of(scalc, eig_s)
    print(f"[{name}] Fermi levels spiral {lev_u.get('fermi_energy'):.10f} supercell "
          f"{lev_s.get('fermi_energy'):.10f}; top-band occupations "
          f"{(w_u[0][:, -1]).max():.2e} {(w_s[0][:, -1]).max():.2e} {stamp()}", flush=True)
    degauss = 0.01
    top = window_top([eig_u, eig_s], degauss)
    emin = float(min(np.min(eig_u), np.min(eig_s))) - 0.05
    nat = system.structure.nat
    for axis in ("z", "local"):
        opts = dict(scheme="gaussian", degauss=degauss, emin=emin, emax=top + 0.05,
                    delta_e=0.002, spin_axis=axis,
                    fermi_energy=lev_u.get("fermi_energy"))
        if name in ("nii", "o2-usrel") and axis == "local":
            # The supercell side of a relativistic pair is a plain lspinorb run,
            # whose columns are |l j m_j>: it is projected on the j-averaged
            # up/down set by hand, as the spiral is.
            pass
        a = project_states(unit, psi_u, eig_u, w_u, **opts)
        try:
            b = project_states(scalc, psi_s, eig_s, w_s, **opts)
        except ValueError as error:
            print(f"[{name}] supercell {axis}: {error}", flush=True)
            continue
        inside = a.energies < top
        worst, big = 0.0, 0.0
        for d in b.channels:
            cell, atom = divmod(d.atom, nat)
            c = next(c for c in a.channels if c.atom == atom and
                     (c.wfc, c.l, c.m) == (d.wfc, d.l, d.m))
            x = a.pdos_by_spin[:, c.index, inside]
            y = b.pdos_by_spin[:, d.index, inside]
            worst = max(worst, np.abs(x - y).max())
            big = max(big, np.abs(x).max())
        total = np.abs(cells * a.total.total_dos[inside] - b.total.total_dos[inside]).max()
        print(f"[{name}] PDOS {axis:5s}: per orbital max|supercell - spiral| {worst:.2e} "
              f"of {big:.3e} states/Ry, relative {worst / big:.2e}; total N x spiral "
              f"against supercell {total:.2e} of {np.abs(b.total.total_dos[inside]).max():.3e}; "
              f"window top {top:.4f} Ry", flush=True)
        up_down = np.abs(a.pdos_by_spin[0][:, inside] - a.pdos_by_spin[1][:, inside]).max()
        print(f"[{name}] {axis}: max|up - down| of the spiral {up_down:.2e}; axes "
              f"{np.round(a.spin_axes, 6).tolist()} kept_z {a.kept_z}", flush=True)
        if axis == "local":
            mom = site_moments(atomic_projections(unit, psi_u, components="spin"), w_u[0],
                               [c for c in a.channels], nat)
            print(f"[{name}] |M_a| (turned frame) {np.linalg.norm(mom, axis=1).tolist()}",
                  flush=True)
    # site angular momenta, the supercell's atom in cell j against the spiral turned
    try:
        su = angular_momenta(unit, types.SimpleNamespace(wavefunctions=psi_u, occupations=w_u))
        ss = angular_momenta(scalc, types.SimpleNamespace(wavefunctions=psi_s, occupations=w_s))
    except NotImplementedError as error:
        print(f"[{name}] angular momenta: {error}", flush=True)
        su = ss = None
    if su is not None:
        worst = worst_arm = worst_charge = 0.0
        swapped = None
        try:
            from defuqumat.projwfc.angular_momentum import (
                _atomic_projectors, _contract, _site_density_matrix,
            )
            from defuqumat.projwfc.channels import projection_channels

            built = np.asarray(_atomic_projectors(unit, "ortho-atomic"))
            nk = unit.system.kpoints.nk
            built = np.concatenate([built[nk:], built[:nk]])  # the spheres exchanged
            channels = projection_channels(unit.pseudos, unit.system.structure,
                                           lspinorb=bool(unit.system.lspinorb))
            density = _site_density_matrix(unit, types.SimpleNamespace(
                wavefunctions=psi_u, occupations=w_u), jnp.asarray(built), channels)
            swapped = _contract(density, channels, unit.system, unit.nspin, "ortho-atomic",
                                unit)
        except Exception as error:  # noqa: BLE001
            print(f"[{name}] exchanged-sphere arm not built: {error}", flush=True)
        for j in range(cells):
            turn = about_z(-2.0 * np.pi * q * j)
            for atom in range(nat):
                here, there = ss.atoms[nat * j + atom], su.atoms[atom]
                worst = max(worst, np.abs(here.s - turn @ there.s).max())
                worst_charge = max(worst_charge, abs(float(here.charge) - float(there.charge)))
                if swapped is not None:
                    worst_arm = max(worst_arm, np.abs(here.s - turn @ swapped.atoms[atom].s).max())
        print(f"[{name}] <S>: max|supercell - spiral turned| {worst:.2e} of "
              f"{np.abs(su.spin).max():.3e}; charge {worst_charge:.2e}; arm exchanged "
              f"spheres {worst_arm:.2e}; <L> spiral {np.abs(su.orbital).max():.2e}",
              flush=True)
        spin = atomic_projections(unit, psi_u, components="spin")
        labels = [c for c in calculation_channels(unit) if c.s_z > 0]
        from defuqumat.workflows.pdos import turned_to_laboratory

        lab_m = turned_to_laboratory(site_moments(spin, w_u[0], labels, nat), unit)
        print(f"[{name}] V11 at SCF: max|moment - 2<S>| {np.abs(lab_m - 2 * su.spin).max():.2e}",
              flush=True)
    print(f"[{name}] done {stamp()}", flush=True)


def grid():
    from defuqumat.workflows.pdos import run_pdos

    text = (QE / "h-chain-spiral.in").read_text()
    system, pseudos = build(text)
    calc = Calculation(system, pseudos)
    result = run_scf(system, pseudos, calculation=calc, conv_thr=1e-10)
    print(f"[grid] SCF converged={result.converged} {stamp()}", flush=True)
    a, _ = run_pdos(system, pseudos, result, grid=(1, 1, 8), conv_thr=SOLVE,
                    scheme="gaussian", degauss=0.01, emin=-1.0, emax=0.5, delta_e=0.002)
    dense = text.replace(" 1 1 4 0 0 0", " 1 1 8 0 0 0")
    assert dense != text
    sys8, pse8 = build(dense)
    c8, _, e8, p8 = fixed_density_states(sys8, pse8, result.density, conv_thr=SOLVE)
    w8, lev8 = weights_of(c8, e8)
    b = project_states(c8, p8, e8, w8, scheme="gaussian", degauss=0.01, emin=-1.0,
                       emax=0.5, delta_e=0.002)
    top = window_top([e8], 0.01)
    inside = a.energies < top
    print(f"[grid] nk {sys8.kpoints.nk}; max|run_pdos(grid) - K_POINTS 1 1 8| "
          f"{np.abs(a.pdos_by_spin[..., inside] - b.pdos_by_spin[..., inside]).max():.2e} "
          f"of {np.abs(b.pdos_by_spin).max():.3e}; axes {np.round(a.spin_axes, 6).tolist()} "
          f"{stamp()}", flush=True)


def nii(name="nii"):
    """V6: the NiI chain on fully relativistic datasets at ``soc_scale = 0``.

    The spiral is projected on the j-averaged up/down set. The supercell is a plain
    ``lspinorb`` run, which ``projwfc`` projects on ``|l j m_j>``, so its up/down
    set is built here by hand with the same builder and its own datasets, and its
    weights along ``z`` and its turned cross block are compared with the spiral's.
    Then the ``|l j m_j>`` PDOS of the supercell as it is, and how much it differs
    from one nickel to the next, per ``m_j`` column and per ``j`` shell.
    """
    from defuqumat.hubbard.projectors import build_atomic_projectors
    from defuqumat.projwfc.channels import averaged_spinor_channels
    from defuqumat.workflows.pdos import compute_pdos, turned_to_laboratory

    spiral_in, supercell_in, swaps = CHAINS[name]
    system, pseudos = build(text_of(spiral_in, swaps))
    calc = Calculation(system, pseudos)
    result = run_scf(system, pseudos, calculation=calc,
                     conv_thr=1e-9 if name == "nii" else 1e-10, mixing_beta=0.3,
                     max_iterations=200)
    print(f"[{name}] max|m_z| {np.abs(np.asarray(result.density)[3]).max():.3e}", flush=True)
    print(f"[{name}] spiral SCF converged={result.converged} iterations={result.iterations} {stamp()}",
          flush=True)
    unit, _, eig_u, psi_u = fixed_density_states(system, pseudos, result.density,
                                                 conv_thr=SOLVE)
    w_u, lev_u = weights_of(unit, eig_u)
    sys_c, pse_c = build(text_of(supercell_in, swaps))
    sys_c = sys_c.with_soc_scale(0.0)
    scalc = Calculation(sys_c, pse_c)
    cells, nat = sys_c.structure.nat // system.structure.nat, system.structure.nat
    q = float(system.spiral_q[2])
    lab = unfold_spiral_density(np.asarray(result.density), system.spiral_q, (1, 1, cells),
                                scalc.basis.dense.grid)
    scalc, _, eig_s, psi_s = fixed_density_states(sys_c, pse_c, lab, conv_thr=SOLVE,
                                                  calculation=scalc)
    w_s, lev_s = weights_of(scalc, eig_s)
    print(f"[{name}] Fermi levels {lev_u.get('fermi_energy'):.10f} {lev_s.get('fermi_energy'):.10f}; "
          f"top-band occupations {np.abs(w_u[0][:, -1]).max():.2e} {np.abs(w_s[0][:, -1]).max():.2e} "
          f"{stamp()}", flush=True)
    # the spiral, through the public route
    spin_u = atomic_projections(unit, psi_u, components="spin")
    labels_u = [c for c in calculation_channels(unit) if c.s_z > 0]
    # the supercell's up/down set, by hand
    phi = np.asarray(build_atomic_projectors(
        scalc.pseudos, sys_c.structure, sys_c.cell, scalc.basis.smooth,
        scalc.basis.planewaves, scalc.basis_kpoints, scalc._spinor_overlap,
        kind="ortho-atomic", noncolin=True, spinor_basis="updown"))
    ch_s = averaged_spinor_channels(scalc.pseudos, sys_c.structure)
    assert phi.shape[-1] == len(ch_s)
    c_s = np.einsum("kgi,kbg->kib", phi.conj(), np.asarray(psi_s)[0])
    up_s, dn_s = spin_columns(ch_s)
    u, d = c_s[:, up_s], c_s[:, dn_s]
    spin_s = np.stack([np.abs(u) ** 2 + np.abs(d) ** 2, 2 * np.real(np.conj(u) * d),
                       2 * np.imag(np.conj(u) * d), np.abs(u) ** 2 - np.abs(d) ** 2])
    labels_s = [c for c in ch_s if c.s_z > 0]
    tau_s = np.asarray(system.cell.to_crystal(sys_c.structure.positions))
    # occupation-weighted per orbital, then supercell orbital against spiral orbital
    sum_u = np.einsum("xkpb,kb->xp", spin_u, w_u[0])
    sum_s = np.einsum("xkpb,kb->xp", spin_s, w_s[0])
    worst = {"n": 0.0, "s_z": 0.0, "turned cross": 0.0, "unturned cross": 0.0}
    for i_s, c in enumerate(labels_s):
        cell, atom = divmod(c.atom, nat)
        i_u = next(i for i, e in enumerate(labels_u) if e.atom == atom and
                   (e.wfc, e.l, e.m) == (c.wfc, c.l, c.m))
        turn = np.exp(2j * np.pi * float(np.asarray(system.spiral_q) @ tau_s[c.atom]))
        cross_s = (sum_s[1, i_s] + 1j * sum_s[2, i_s])
        cross_u = (sum_u[1, i_u] + 1j * sum_u[2, i_u])
        worst["n"] = max(worst["n"], abs(sum_s[0, i_s] - sum_u[0, i_u]))
        worst["s_z"] = max(worst["s_z"], abs(sum_s[3, i_s] - sum_u[3, i_u]))
        worst["turned cross"] = max(worst["turned cross"], abs(cross_s * turn - cross_u))
        worst["unturned cross"] = max(worst["unturned cross"], abs(cross_s - cross_u))
    print(f"[{name}] V6 per orbital, occupation-weighted, supercell - spiral: "
          + ", ".join(f"{k} {v:.2e}" for k, v in worst.items())
          + f"; sizes n {np.abs(sum_u[0]).max():.3e} |cross| "
          f"{np.abs(sum_u[1] + 1j * sum_u[2]).max():.3e}", flush=True)
    moments = site_moments(spin_u, w_u[0], labels_u, nat)
    print(f"[{name}] |M_a| turned frame (Ni, I): {np.linalg.norm(moments, axis=1).tolist()}; "
          f"laboratory {np.round(turned_to_laboratory(moments, unit), 6).tolist()}", flush=True)
    # curves along z: the spiral through project_states, the supercell from its weights
    degauss = 0.01
    top = window_top([eig_u, eig_s], degauss)
    emin = float(min(np.min(eig_u), np.min(eig_s))) - 0.05
    a = project_states(unit, psi_u, eig_u, w_u, scheme="gaussian", degauss=degauss,
                       emin=emin, emax=top + 0.05, delta_e=0.002, spin_axis="z")
    weights_s = np.stack([np.abs(u) ** 2, np.abs(d) ** 2])  # (2, nk, nproj, nbnd)
    bands = np.concatenate([np.asarray(eig_s), np.asarray(eig_s)])
    from dataclasses import replace

    plain = tuple(replace(c, index=i, s_z=None) for i, c in enumerate(labels_s))
    b = compute_pdos(bands, sys_c.kpoints.weights, weights_s, a.energies, "gaussian", plain,
                     degauss=degauss, total_eigenvalues=eig_s)
    inside = a.energies < top
    worst_curve, big = 0.0, 0.0
    for c in plain:
        cell, atom = divmod(c.atom, nat)
        e = next(e for e in a.channels if e.atom == atom and (e.wfc, e.l, e.m) == (c.wfc, c.l, c.m))
        worst_curve = max(worst_curve, np.abs(a.pdos_by_spin[:, e.index, inside]
                                              - b.pdos_by_spin[:, c.index, inside]).max())
        big = max(big, np.abs(a.pdos_by_spin[:, e.index, inside]).max())
    print(f"[{name}] V6 curves along z, per orbital: max|supercell - spiral| {worst_curve:.2e} of "
          f"{big:.3e}, relative {worst_curve / big:.2e}; window top {top:.4f} Ry", flush=True)
    # the |l j m_j> PDOS of the supercell, nickel by nickel
    j = project_states(scalc, psi_s, eig_s, w_s, scheme="gaussian", degauss=degauss,
                       emin=emin, emax=top + 0.05, delta_e=0.002)
    nickel = [a for a in range(sys_c.structure.nat) if a % nat == 0]
    spread_m, spread_j, size = 0.0, 0.0, 0.0
    per_atom = {}
    for c in j.channels:
        if c.atom in nickel:
            per_atom.setdefault((c.wfc, c.l, c.j, c.m), {})[c.atom] = j.pdos[c.index, inside]
    shells = {}
    for (wfc, l, jj, m), curves in per_atom.items():
        stack = np.stack(list(curves.values()))
        spread_m = max(spread_m, np.abs(stack - stack[0]).max())
        size = max(size, np.abs(stack).max())
        shells.setdefault((wfc, l, jj), []).append(stack)
    for key, stacks in shells.items():
        total = np.sum(stacks, axis=0)
        spread_j = max(spread_j, np.abs(total - total[0]).max())
    print(f"[{name}] V6 |l j m_j> PDOS of the supercell, spread over the {len(nickel)} nickel atoms: "
          f"per m_j column {spread_m:.2e}, per j shell {spread_j:.2e}, of {size:.3e} states/Ry "
          f"{stamp()}", flush=True)


if __name__ == "__main__":
    what = sys.argv[2]
    if what == "wedge":
        wedge(sys.argv[3])
    elif what == "supercell":
        supercell(sys.argv[3])
    elif what == "grid":
        grid()
    elif what == "nii":
        nii(sys.argv[3] if len(sys.argv) > 3 else "nii")
