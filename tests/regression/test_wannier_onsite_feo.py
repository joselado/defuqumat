"""The onsite d block of FeO's Wannier functions keeps the site group (Stage 4).

FeO of the guide in its a1g state (seed (b) of
``notes/spin-orbital/stage1/FEO-MEASUREMENT.md``, the ground state), U = 4.3 eV, 4x4x4,
the SCF under the seed's group (12 operations, D3d on each Fe). The recipe of
``notes/spin-orbital/stage4/RECORD.md``: Fe s and d and O p trial orbitals at the images
of the atoms nearest the origin, projection only (``num_iter = dis_num_iter = 0``), the
outer window above the O 2s bands, the frozen window up to E_F + 2 eV. The measured
numbers are ``run_onsite.py b sym --fes --froz 2.0`` (``onsite_b_sym_k4_f2_fes.json``),
which makes the same calls.

Slow: one SCF, one band solve and five Wannier runs at 64 k-points, about 4 minutes on
one D22 core.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

import defuqumat  # noqa: F401
from defuqumat.units import RY_TO_EV

pytestmark = [pytest.mark.slow, pytest.mark.regression]

ROOT = Path(__file__).resolve().parents[2]
STAGE1 = ROOT / "notes" / "spin-orbital" / "stage1"
#: Fe1, Fe2 at the origin and its nearest image of (1/2, 1/2, 1/2); O at the nearest
#: images of (1/4, 1/4, 1/4) and (3/4, 3/4, 3/4).
PROJECTIONS = ["f=0,0,0:s;d", "f=-0.5,-0.5,0.5:s;d", "f=-0.75,0.25,0.25:p",
               "f=-0.25,-0.25,0.75:p"]


@pytest.fixture(scope="module")
def feo_a1g():
    sys.path.insert(0, str(STAGE1))
    from feo_common import feo, load_orbitals, seed_ns

    base = feo(kmesh=(4, 4, 4), nosym=False)
    seed = seed_ns(base, load_orbitals()["a1g"])
    calc = base.with_seed_group(seed, 1e-6)
    result = calc.get_scf(starting_ns=seed, max_iterations=100)
    assert result.converged
    return calc, result, load_orbitals()


def _site_rotations(calc, atom):
    from defuqumat.system.symmetry import atom_mapping, cartesian_rotations

    system = calc.system
    group = system.symmetry_group(parent=True)
    rot = np.asarray(cartesian_rotations(system.cell, group))
    mapping = np.asarray(atom_mapping(system.cell, system.structure, group))
    return [r * np.sign(np.linalg.det(r)) for s, r in enumerate(rot) if mapping[s, atom] == atom]


@pytest.mark.parametrize("symmetry", [True, False])
def test_the_projected_d_block_is_a1g_plus_two_eg(feo_a1g, symmetry):
    """Both channels, both Fe. The residual of the d block under the 12 site operations
    (``max_g |D_g h D_g^T - h|``, through ``rotated``) and the splitting inside each
    doublet are measured at 3e-10 eV or below, with or without the group imposed; the
    bound is 1e-6 eV. The levels read 1 + 2 + 2 (minority, the a1g electron below) or
    2 + 2 + 1 (majority). The a1g vector of Stage 1 is the singlet: its block with the
    other four functions, in the code's harmonics, is below the same bound. Fe1 in one
    channel equals Fe2 in the other to 1.9e-5 eV (bound 2e-4), and the band distance
    off the mesh is 0.0135 eV (bound 0.03)."""
    calc, result, orbitals = feo_a1g
    ef = float(result.fermi_energy) * RY_TO_EV
    a1g = orbitals["a1g"]
    blocks = {}
    for spin in (0, 1):
        w = calc.get_wannier(18, PROJECTIONS, spin=spin, num_bands=24,
                             dis_win=(ef - 15.0, None), dis_froz=(ef - 15.0, ef + 2.0),
                             symmetry=symmetry,
                             engine_options=dict(num_iter=0, dis_num_iter=0))
        assert w.nsym == (12 if symmetry else 1) and w.symmetry_fallback is None
        assert max(w.spreads_angstrom2) < 3.0   # Fe s 1.97 and 2.06 A^2, the rest below 0.8
        for atom in (2, 3):
            block = _d_part(w.onsite(atom))
            blocks[(spin, atom)] = block.matrix_ev
            h = block.matrix_ev
            residual = max(np.abs(block.rotated(r).matrix_ev - h).max()
                           for r in _site_rotations(calc, atom))
            assert residual < 1e-6, (spin, atom, residual)
            levels = block.eigenvalues_ev
            minority = (spin == 0) == (atom == 3)
            pairs = [(1, 2), (3, 4)] if minority else [(0, 1), (2, 3)]
            for i, j in pairs:
                assert levels[j] - levels[i] < 1e-6
            assert min(np.diff(levels)) < 1e-6 and sorted(np.diff(levels))[2] > 0.1
            c = block.angular[:, 4:9]
            hc = c.T @ h @ c
            others = hc @ a1g - (a1g @ hc @ a1g) * a1g
            assert np.linalg.norm(others) < 1e-6
    assert np.abs(blocks[(0, 2)] - blocks[(1, 3)]).max() < 2e-4
    assert np.abs(blocks[(1, 2)] - blocks[(0, 3)]).max() < 2e-4


def test_the_band_distance_of_the_recipe(feo_a1g):
    """eta_2 against a fixed-density solve at 12 random points, bands 3 to 20."""
    from defuqumat.system.kpoints import KPoints
    from defuqumat.wannier.interpolation import band_distance

    calc, result, _ = feo_a1g
    ef = float(result.fermi_energy) * RY_TO_EV
    points = np.random.default_rng(7).random((12, 3))
    bands = calc.get_bands(KPoints.from_crystal(points, np.full(12, 1 / 12), calc.system.cell,
                                                precision=calc.system.kpoints.precision),
                           nbnd=24, conv_thr=1e-10)
    direct = np.asarray(bands.eigenvalues_by_spin) * RY_TO_EV
    w = calc.get_wannier(18, PROJECTIONS, spin=0, num_bands=24, dis_win=(ef - 15.0, None),
                         dis_froz=(ef - 15.0, ef + 2.0),
                         engine_options=dict(num_iter=0, dis_num_iter=0))
    eta, _ = band_distance(direct[0][:, 2:20], w.bands_ev(points), ef, nu=2.0)
    assert eta < 0.03


def _d_part(block):
    import dataclasses
    keep = [i for i, name in enumerate(block.labels) if name.startswith("d")]
    return dataclasses.replace(block, indices=tuple(block.indices[i] for i in keep),
                               labels=tuple(block.labels[i] for i in keep),
                               matrix=block.matrix[np.ix_(keep, keep)],
                               angular=block.angular[keep],
                               radial=tuple(block.radial[i] for i in keep))
