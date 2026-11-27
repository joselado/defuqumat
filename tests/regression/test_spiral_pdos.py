"""The projected density of states of a spin spiral, against two identities (P203).

``pw.x`` has no spin spiral, so the checks are identities that share no machinery
with the new route, each taken at **one density** so that two SCF stops do not
enter, and each with arms that must miss:

* **the wedge of the spin space group against the whole grid** (V4, V4g), both
  diagonalised at the starting density, which carries the moments and is
  invariant under the group. Four cells, because the planar zigzag chain is
  completed by hidden antiunitary operations with no table at all: its conical
  form (``angle1 = 60``), an fcc cell with a silicon ``p`` shell (``C3`` mixes
  the three ``p``), and a ``3_1`` helix of three silicon atoms, the one cell with
  ``m`` mixing, a nonzero ``q . f`` and an operation that is not its own inverse.
* **the spiral against its four-cell supercell** (V5, V5p, V7), the supercell
  diagonalised once at the spiral's density unfolded onto it (and, for PAW, its
  ``becsum`` turned cell by cell), on the ultrasoft and the PAW oxygen chain.

The numbers and the harness that measured them are
``notes/incompat/pdos-spiral-soc.md`` and ``notes/incompat/pdos-spiral-soc-harness/``.
Each bound is stated beside its measurement, at 10 to 55 times it; the
measurement is the eigensolver's floor at ``conv_thr = 1e-10``. Curves are drawn
with a Gaussian of 0.01 Ry and compared below the lowest top band minus six
widths (rule D4: ``nbnd`` states of the spiral and ``N nbnd`` of the supercell
are not the same set near the top), where the width of the window is the
system's own ``degauss`` for the wedge (0.05 Ry for the helix and fcc, 0.10 for
the zigzag chain, the harness's ``window_top``) and 0.01 for the supercell. At
six times 0.01 on the wedge the helix's curves read 1.4e-8 (``z``) and 1.9e-8
(``local``) apart, states near the top that the two solves do not share. The tetrahedra are not compared
per orbital on the wedge: on a mesh whose tetrahedra the group does not map onto
each other, and within a degenerate multiplet, the linear interpolation of
star-averaged band weights is not the whole grid's, in a nonmagnetic collinear
run as much as in a spiral (the record).
"""

import copy
import functools
import types
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from defuqumat.io.pwin import parse_pw_input
from defuqumat.projwfc.angular_momentum import angular_momenta
from defuqumat.projwfc.projections import atomic_projections
from defuqumat.pseudo import read_upf
from defuqumat.scf.driver import Calculation, run_scf
from defuqumat.system.builder import build_system
from defuqumat.system.symmetry import atom_mapping, symmetrize_atom_cartesian_tensor
from defuqumat.workflows.nscf import fixed_density_states
from defuqumat.workflows.pdos import project_states
from defuqumat.workflows.spiral import unfold_spiral_density

pytestmark = [pytest.mark.regression, pytest.mark.slow]

ROOT = Path(__file__).resolve().parents[1]
PSEUDO = ROOT / "data" / "pseudo"
QE = ROOT / "data" / "qe"
SOLVE = 1.0e-10

#: The wedge against the whole grid, the occupation-weighted (n, s) per orbital
#: and the Gaussian curves. Measured 1.5e-11 to 4.7e-10 (bound 11 times) and
#: 4.6e-10 to 4.4e-9 (11 times), the curves in the harness's window.
WEDGE_IDENTITY = 5.0e-9
CURVE_IDENTITY = 5.0e-8
#: The spiral against its supercell, per orbital and relative to the largest
#: curve. Measured 1.6e-10 to 1.8e-10 relative (55 times).
SUPERCELL_IDENTITY = 1.0e-8
#: <S> turned onto each cell. Measured 4.8e-11 (21 times).
SITE_IDENTITY = 1.0e-9


@pytest.fixture(autouse=True)
def _drop_compiled_code():
    yield
    jax.clear_caches()


def _build(text):
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    return system, pseudos


def _zigzag(angle1="90.0"):
    text = (ROOT / "unit" / "test_spiral_symmetry.py").read_text()
    start = text.index('ZIGZAG = """\\\n') + len('ZIGZAG = """\\\n')
    return text[start:text.index('"""', start)].replace(
        "angle1(1) = 90.0", f"angle1(1) = {angle1}")


def _fcc_si():
    return ((QE / "h-fcc-spiral-scan.in").read_text()
            .replace("nosym = .true., noinv = .true.", "noinv = .true.")
            .replace("spiral_q(3) = 0.0", "spiral_q(3) = 0.125")
            .replace("angle1(1) = 90.0", "angle1(1) = 60.0")
            .replace(" H  1.008  H.pz-vbc.UPF", " Si 28.086 Si.pz-vbc.UPF")
            .replace("\n H ", "\n Si ").replace("ecutwfc = 25.0", "ecutwfc = 12.0")
            .replace("degauss = 0.01,", "degauss = 0.05,").replace("nbnd = 8", "nbnd = 12"))


#: Cell (d): three silicon atoms on a ``3_1`` helix in a hexagonal cell. Its group
#: for the spiral is the identity and the two screws (3 operations), the wedge
#: is 20 of 36 points, and no completion misses by 0.11 in ``n`` (measured), so
#: hidden operations do not close the wedge here. Chosen for cost (12 Ry).
HELIX = """ &control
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
 Si 0.200000 0.000000 0.000000
 Si 0.000000 0.200000 0.333333333333
 Si -0.200000 -0.200000 0.666666666667
K_POINTS {automatic}
 3 3 4 0 0 0
"""

CELLS = {"zigzag": _zigzag, "zigzag60": lambda: _zigzag("60.0"), "fcc-si": _fcc_si,
         "helix": lambda: HELIX}

#: The wrong rules that must miss on each cell, by at least this much in some
#: component of the occupation-weighted (n, s_x, s_y, s_z) (measured, then
#: halved). A rule the cell cannot see is not listed: the planar zigzag chain is
#: closed with no table, and the fcc cell has no ``q . tau``.
ARMS = {
    "zigzag": {"no-turn": 0.1, "minus": 0.1, "rotate": 0.2},
    "zigzag60": {"no-turn": 0.08, "minus": 0.1, "rotate": 0.2},
    "fcc-si": {"none": 0.1, "rotate": 0.1, "unit-D": 0.1},
    "helix": {"none": 0.05, "no-turn": 0.05, "minus": 0.08, "rotate": 0.1, "unit-D": 0.05},
}


def _nosym(text):
    if "noinv = .true." in text:
        return text.replace("noinv = .true.", "noinv = .true., nosym = .true.")
    return text.replace("    noncolin = .true.", "    noncolin = .true.\n    nosym = .true.")


@functools.lru_cache(maxsize=2)
def _at_start(text):
    system, pseudos = _build(text)
    calc = Calculation(system, pseudos)
    rho = calc.starting_density()
    calc, _, eig, psi = fixed_density_states(system, pseudos, rho, conv_thr=SOLVE,
                                             calculation=calc)
    w, _ = calc.occupations(jnp.asarray(eig))
    return calc, np.asarray(eig), jnp.asarray(psi), np.asarray(w)


def _summed(calc, psi, w, **kw):
    comp = atomic_projections(calc, psi, components="spin", **kw)
    return np.einsum("xkpb,kb->xp", comp, w[0])


@pytest.mark.parametrize("case", list(CELLS))
def test_the_wedge_of_the_spin_space_group_is_the_whole_grid(case):
    """``(n, s)`` per orbital, the curves along ``z`` and ``local``, and ``<S>``."""
    text = CELLS[case]()
    cw, ew, pw, ww = _at_start(text)
    cf, ef, pf, wf = _at_start(_nosym(text))
    assert cw.use_symmetry and not cf.use_symmetry
    assert cw.system.kpoints.nk < cf.system.kpoints.nk
    reference = _summed(cf, pf, wf)
    assert np.abs(_summed(cw, pw, ww) - reference).max() < WEDGE_IDENTITY
    for rule, size in ARMS[case].items():
        kw = {"symmetrize": False} if rule == "none" else {"_wrong_rule": rule}
        assert np.abs(_summed(cw, pw, ww, **kw) - reference).max() > size, rule
    # the harness's window: six of the system's own widths below the top band
    width = float(cw.system.degauss) if getattr(cw.system, "degauss", None) else 0.05
    top = min(ew[..., -1].min(), ef[..., -1].min()) - 6 * width
    emin = min(ew.min(), ef.min()) - 0.1
    for axis in ("z", "local"):
        opts = dict(scheme="gaussian", degauss=0.01, emin=emin, emax=top + 0.05,
                    delta_e=0.002, spin_axis=axis)
        a = project_states(cw, pw, ew, ww, **opts)
        b = project_states(cf, pf, ef, wf, **opts)
        inside = a.energies < top
        assert np.abs(a.pdos_by_spin[..., inside]
                      - b.pdos_by_spin[..., inside]).max() < CURVE_IDENTITY
        np.testing.assert_allclose(a.spin_axes, b.spin_axes, atol=1e-8)
    sw = angular_momenta(cw, types.SimpleNamespace(wavefunctions=pw, occupations=ww))
    sf = angular_momenta(cf, types.SimpleNamespace(wavefunctions=pf, occupations=wf))
    assert np.abs(sw.spin - sf.spin).max() < WEDGE_IDENTITY
    # the axial rule of an ordinary magnetic run, on the raw wedge sum, misses
    raw = copy.copy(cw)
    raw.use_symmetry = False
    unsym = angular_momenta(raw, types.SimpleNamespace(wavefunctions=pw, occupations=ww))
    mapping = atom_mapping(cw.system.cell, cw.system.structure, cw.symmetries)
    axial = symmetrize_atom_cartesian_tensor(unsym.spin, cw.system.cell, cw.symmetries,
                                             mapping, axial=True)
    assert np.abs(axial - sf.spin).max() > 0.1


CHAINS = {
    "o2-us": (),
    "o2-paw": (("O.pz-rrkjus.UPF", "O.pz-kjpaw.UPF"),),
}


def _turned_becsum(blocks, cells, nat, q):
    out = []
    for block in blocks:
        if block is None:
            out.append(None)
            continue
        block = np.asarray(block)
        big = np.empty((4, cells * nat) + block.shape[2:], dtype=block.dtype)
        for j in range(cells):
            c, s = np.cos(-2 * np.pi * q * j), np.sin(-2 * np.pi * q * j)
            for a in range(nat):
                big[0, nat * j + a], big[3, nat * j + a] = block[0, a], block[3, a]
                big[1, nat * j + a] = c * block[1, a] - s * block[2, a]
                big[2, nat * j + a] = s * block[1, a] + c * block[2, a]
        out.append(jnp.asarray(big))
    return tuple(out)


@functools.lru_cache(maxsize=1)
def _pair(name):
    swaps = CHAINS[name]

    def text(file):
        t = (QE / file).read_text()
        for old, new in swaps:
            t = t.replace(old, new)
        return t

    system, pseudos = _build(text("o2-chain-spiral-us.in"))
    calc = Calculation(system, pseudos)
    result = run_scf(system, pseudos, calculation=calc, conv_thr=1e-10, mixing_beta=0.3,
                     max_iterations=200)
    assert result.converged
    extra = {"becsum": result.becsum} if calc.is_paw else {}
    unit, _, eig_u, psi_u = fixed_density_states(system, pseudos, result.density,
                                                 conv_thr=SOLVE, **extra)
    sys_c, pse_c = _build(text("o2-chain-4cell-us.in"))
    scalc = Calculation(sys_c, pse_c)
    cells, nat = sys_c.structure.nat // system.structure.nat, system.structure.nat
    q = float(system.spiral_q[2])
    lab = unfold_spiral_density(np.asarray(result.density), system.spiral_q,
                                (1, 1, cells), scalc.basis.dense.grid)
    sextra = ({"becsum": _turned_becsum(result.becsum, cells, nat, q)}
              if scalc.is_paw else {})
    scalc, _, eig_s, psi_s = fixed_density_states(sys_c, pse_c, lab, conv_thr=SOLVE,
                                                  calculation=scalc, **sextra)
    w_u, _ = unit.occupations(jnp.asarray(eig_u))
    w_s, _ = scalc.occupations(jnp.asarray(eig_s))
    return (unit, np.asarray(eig_u), psi_u, np.asarray(w_u),
            scalc, np.asarray(eig_s), psi_s, np.asarray(w_s), cells, nat, q)


@pytest.mark.parametrize("name", list(CHAINS))
def test_the_pdos_of_a_spiral_is_its_supercell(name):
    """Per atom of the supercell, along ``z`` and along the local moment; and ``<S>``."""
    unit, eu, pu, wu, scalc, es, ps, ws, cells, nat, q = _pair(name)
    top = min(eu[..., -1].min(), es[..., -1].min()) - 6 * 0.01
    emin = min(eu.min(), es.min()) - 0.05
    for axis in ("z", "local"):
        opts = dict(scheme="gaussian", degauss=0.01, emin=emin, emax=top + 0.05,
                    delta_e=0.002, spin_axis=axis)
        a = project_states(unit, pu, eu, wu, **opts)
        b = project_states(scalc, ps, es, ws, **opts)
        inside = a.energies < top
        big = np.abs(a.pdos_by_spin[..., inside]).max()
        for d in b.channels:
            atom = d.atom % nat
            c = next(c for c in a.channels
                     if c.atom == atom and (c.wfc, c.l, c.m) == (d.wfc, d.l, d.m))
            assert np.abs(a.pdos_by_spin[:, c.index, inside]
                          - b.pdos_by_spin[:, d.index, inside]).max() < SUPERCELL_IDENTITY * big
        assert np.abs(cells * a.total.total_dos[inside]
                      - b.total.total_dos[inside]).max() < SUPERCELL_IDENTITY * big * cells
        if axis == "local":
            # the planar oxygen chain splits along its moment by the whole curve
            split = np.abs(a.pdos_by_spin[0][:, inside] - a.pdos_by_spin[1][:, inside]).max()
            assert split > 0.3 * big and not a.kept_z
    su = angular_momenta(unit, types.SimpleNamespace(wavefunctions=pu, occupations=wu))
    ss = angular_momenta(scalc, types.SimpleNamespace(wavefunctions=ps, occupations=ws))
    for j in range(cells):
        c, s = np.cos(-2 * np.pi * q * j), np.sin(-2 * np.pi * q * j)
        turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        for atom in range(nat):
            assert np.abs(ss.atoms[nat * j + atom].s - turn @ su.atoms[atom].s).max() \
                < SITE_IDENTITY


#: The fat bands of the symmetrised conical zigzag chain against the same input
#: under ``nosym``, at one density: the path is solved under ``nosym`` either way,
#: so only the local axes differ, the wedge's group-averaged moment against the
#: whole grid's. Measured 5.6e-11 in the weights and 5.2e-10 in the axes
#: (``conv_thr = 1e-10``, 10 Ry, ``3 1 2``, the wedge 4 of 6 points).
FAT_WEIGHTS = 1.0e-9
FAT_AXES = 1.0e-8


def test_the_fat_bands_of_a_symmetrised_spiral_are_the_whole_grid_s():
    """``run_band_projections`` on a spiral run with symmetry, against ``nosym``.

    The fast ``test_spiral_projections.py`` holds the same path along ``z``; this
    is the default ``local`` axis, which needs the states of each side's own
    k-set. ``run_bands`` on the same path gives the fat bands' eigenvalues.
    """
    from defuqumat.system.kpoints import KPoints
    from defuqumat.workflows.bands import run_bands
    from defuqumat.workflows.pdos import run_band_projections

    text = (_zigzag("60.0").replace("ecutwfc = 25.0", "ecutwfc = 10.0")
            .replace(" 3 3 4 0 0 0", " 3 1 2 0 0 0"))
    out = []
    density = None
    for case in (text, _nosym(text)):
        system, pseudos = _build(case)
        calc = Calculation(system, pseudos)
        density = calc.starting_density() if density is None else density
        calc, _, eig, psi = fixed_density_states(system, pseudos, density,
                                                 conv_thr=SOLVE, calculation=calc)
        w, levels = calc.occupations(jnp.asarray(eig))
        ground = types.SimpleNamespace(density=density, wavefunctions=psi,
                                       occupations=np.asarray(w)[0],
                                       fermi_energy=levels.get("fermi_energy"))
        path = KPoints.from_crystal([[0, 0, 0], [0.1, 0.0, 0.125], [0.2, 0.3, 0.375]],
                                    [1.0, 1.0, 1.0], system.cell)
        fat = run_band_projections(system, pseudos, ground, path, conv_thr=SOLVE,
                                   calculation=calc)
        bands = run_bands(system, pseudos, density, path, conv_thr=SOLVE,
                          calculation=calc)
        np.testing.assert_allclose(bands.eigenvalues, fat.eigenvalues, atol=1e-12)
        out.append((calc, fat))
    (cw, a), (cf, b) = out
    assert cw.use_symmetry and not cf.use_symmetry
    assert cw.system.kpoints.nk < cf.system.kpoints.nk
    assert a.spin_axis == "local" == b.spin_axis
    np.testing.assert_allclose(a.eigenvalues, b.eigenvalues, atol=1e-12)
    assert np.abs(a.spin_axes - b.spin_axes).max() < FAT_AXES
    assert np.abs(a.weights - b.weights).max() < FAT_WEIGHTS
