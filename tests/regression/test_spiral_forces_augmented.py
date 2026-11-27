"""The force and the stress of an ultrasoft, PAW or DFT+U spin spiral, against its supercell.

The companion of ``test_spiral_supercell.py``, which holds the norm-conserving
spiral's force and stress against the NiI supercell (I20, I21). ``pw.x`` has no
spin spiral, so the check is the same identity: at a commensurate ``q`` the
spiral *is* its supercell with the moments turned by ``-q.R`` from cell to
cell. Both sides are diagonalised at one input -- the spiral's SCF density
unfolded onto the supercell, and for PAW its ``becsum`` and for DFT+U its
occupation matrix turned onto each cell -- so they agree to the eigensolver's
floor and not to the SCF's.

The cells are two atoms per chain period, the second off the axis
(``o2-chain-spiral-us.in``, ``h2-chain-spiral.in`` and their four-cell
supercells), at ``q = b3/4``. Each comparison is atom by atom for the force and
whole for the stress. What each regime adds over the norm-conserving one:

* ultrasoft and PAW: the transverse augmentation charge is the displaced table
  ``Q_ij(G - q) e^{-i (G - q).tau}``, which has to follow the atoms
  (``at_positions``) and be rebuilt at the strained ``G - q`` (``at_strain``).
  Frozen under the move instead, the force misses by 2.9e-3 (ultrasoft) and
  2.0e-3 Ry/bohr (PAW) and the stress by 1.6e-4 and 8.8e-5 Ry/bohr^3, with the
  energy at the reference geometry unchanged to the last bit;
* DFT+U: the Hubbard projectors are built on both spheres and move with the
  atoms and the strain. Frozen, the force misses by 1.1e-3 (hydrogen,
  ``atomic``) to 7.7e-3 Ry/bohr (ultrasoft oxygen, ``atomic``).

The two PBE cases run the same oxygen cell on ``O.pbe-rrkjus.UPF`` and
``O.pbe-kjpaw.UPF`` under the default ``noncollinear_gga = 'grad_m'``.

Measured on this workstation, 2026-11-26 (``notes/incompat/spiral-forces.md``):
forces 6e-9 to 2.2e-8 Ry/bohr on forces of 6e-3 to 1e-1, stresses 5e-10 to
1.1e-9 Ry/bohr^3 on 1.4e-4 to 1.4e-3. Every case takes three to five minutes.
The last three cases (PAW with U and J, ultrasoft ``ortho-atomic`` with U and J,
the fully-relativistic dataset with U) were added in the fix round, 2026-11-27,
and measured on this cell with ``spiral-forces-harness/identity.py``: forces
1.5e-8 to 2.6e-8, stresses 9.4e-10 to 1.0e-9, the smallest force component
3.3e-4 and the smallest ``sigma_xz`` 1.8e-6.
"""

from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from defuqumat.forces import compute_forces
from defuqumat.forces.energy import FrozenState
from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.scf import Calculation, run_scf
from defuqumat.stress import compute_stress
from defuqumat.system import build_system
from defuqumat.workflows.nscf import fixed_density_states
from defuqumat.workflows.spiral import unfold_spiral_density
from tests.conftest import GENERATED

pytestmark = [pytest.mark.regression, pytest.mark.slow]

#: Spiral against supercell, Ry/bohr and Ry/bohr^3, both diagonalised at
#: ``conv_thr = 1e-10``. Measured at most 2.2e-8 and 1.1e-9, and 5.4e-8 for the
#: force on the fully-relativistic dataset, whose bound is its own.
FORCE_IDENTITY = 1.0e-7
STRESS_IDENTITY = 1.0e-8
FORCE_IDENTITY_BY_DATASET = {"us-rel": 3.0e-7}
Q = 0.25
CELLS = 4
NAT = 2

#: ``dataset`` -> (spiral input, supercell input, pseudopotential swap, U label).
DATASETS = {
    "us": ("o2-chain-spiral-us.in", "o2-chain-4cell-us.in", None, "O-2p"),
    "paw": ("o2-chain-spiral-us.in", "o2-chain-4cell-us.in",
            ("O.pz-rrkjus.UPF", "O.pz-kjpaw.UPF"), "O-2p"),
    "nc": ("h2-chain-spiral.in", "h2-chain-4cell.in", None, "H-1s"),
    "us-pbe": ("o2-chain-spiral-us.in", "o2-chain-4cell-us.in",
               ("O.pz-rrkjus.UPF", "O.pbe-rrkjus.UPF"), "O-2p"),
    "paw-pbe": ("o2-chain-spiral-us.in", "o2-chain-4cell-us.in",
                ("O.pz-rrkjus.UPF", "O.pbe-kjpaw.UPF"), "O-2p"),
    # A fully-relativistic dataset at ``soc_scale = 0``, the one form a spiral
    # admits: ``becsum`` and ``qq_so`` go through the spin-traced reduction.
    "us-rel": ("o2-chain-spiral-us.in", "o2-chain-4cell-us.in",
               ("O.pz-rrkjus.UPF", "O.rel-pbe-n-rrkjus_psl.1.0.0.UPF"), "O-2p"),
}

#: Extra ``&system`` text a dataset needs.
SYSTEM_EXTRA = {"us-rel": "    lspinorb = .true., soc_scale = 0.0\n"}

#: The mixing each spiral SCF takes. The ultrasoft PBE spiral does not converge
#: at 0.3 (300 iterations, 7.5e-4 Ry) and does at 0.1 (115 iterations).
MIXING_BETA = {"us-pbe": 0.1}


@pytest.fixture(autouse=True)
def _drop_compiled_code():
    yield
    jax.clear_caches()


def _text(name, dataset, kind):
    _, _, swap, label = DATASETS[dataset]
    text = (GENERATED / name).read_text()
    if swap is not None:
        text = text.replace(*swap)
    if dataset in SYSTEM_EXTRA:
        text = text.replace("    noncolin = .true.\n",
                            "    noncolin = .true.\n" + SYSTEM_EXTRA[dataset], 1)
    if kind != "none":
        # ``atomic+J`` is ``atomic`` with ``J = 1`` eV, ``lda_plus_u_kind = 1``.
        projectors, _, extra = kind.partition("+")
        text += f"HUBBARD {{{projectors}}}\nU {label} 4.0\n"
        if extra == "J":
            text += f"J {label} 1.0\n"
    return text


def _build(text, pseudo_dir):
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(pseudo_dir / s.pseudo_file) for s in system.structure.species)
    return system, pseudos


def _frozen(calculation, eigenvalues, states) -> FrozenState:
    eigenvalues = jnp.asarray(eigenvalues)
    weights, levels = calculation.occupations(eigenvalues)
    return FrozenState(wavefunctions=jnp.asarray(states), weights=jnp.asarray(weights),
                       eigenvalues=eigenvalues, entropy=float(levels.get("smearing", 0.0)))


def _turned_becsum(becsum_):
    """Each species' ``(4, NAT, nh, nh)`` onto the cells, ``(m_x, m_y)`` turned by ``-q.R``."""
    out = []
    for block in becsum_:
        block = np.asarray(block)
        big = np.empty((4, CELLS * NAT) + block.shape[2:], dtype=block.dtype)
        for j in range(CELLS):
            c, s = np.cos(-2 * np.pi * Q * j), np.sin(-2 * np.pi * Q * j)
            for a in range(NAT):
                big[0, NAT * j + a], big[3, NAT * j + a] = block[0, a], block[3, a]
                big[1, NAT * j + a] = c * block[1, a] - s * block[2, a]
                big[2, NAT * j + a] = s * block[1, a] + c * block[2, a]
        out.append(jnp.asarray(big))
    return tuple(out)


def _turned_ns(ns):
    """``(uu, ud, du, dd)`` blocks onto the cells, ``ud`` times ``e^{-i q.R}``."""
    ns = np.asarray(ns)
    out = np.empty((4, CELLS * NAT) + ns.shape[2:], dtype=complex)
    for j in range(CELLS):
        phase = np.exp(-2j * np.pi * Q * j)
        for a in range(NAT):
            out[0, NAT * j + a], out[3, NAT * j + a] = ns[0, a], ns[3, a]
            out[1, NAT * j + a] = phase * ns[1, a]
            out[2, NAT * j + a] = np.conj(phase) * ns[2, a]
    return jnp.asarray(out)


@lru_cache(maxsize=1)
def _pair(dataset, kind, pseudo_dir):
    spiral_name, super_name, _, _ = DATASETS[dataset]
    system, pseudos = _build(_text(spiral_name, dataset, kind), pseudo_dir)
    result = run_scf(system, pseudos, conv_thr=1e-10, mixing_beta=MIXING_BETA.get(dataset, 0.3),
                     max_iterations=300)
    assert result.converged
    # Not a null: the transverse moment is what the displaced table and the
    # turned ``ns`` act on.
    assert np.abs(np.asarray(result.density)[1:3]).max() > 0.1
    extra = {}
    if any(p.is_paw for p in pseudos):
        extra["becsum"] = result.becsum
    if kind != "none":
        extra["ns"] = result.ns
    unit, _, eigenvalues, states = fixed_density_states(
        system, pseudos, result.density, conv_thr=1e-10, **extra)
    spiral = (system, pseudos, unit, _frozen(unit, eigenvalues, states))

    ssystem, spseudos = _build(_text(super_name, dataset, kind), pseudo_dir)
    calculation = Calculation(ssystem, spseudos)
    grid = unit.basis.dense.grid
    assert calculation.basis.dense.grid == (grid[0], grid[1], CELLS * grid[2])
    lab = unfold_spiral_density(np.asarray(result.density), system.spiral_q,
                                (1, 1, CELLS), calculation.basis.dense.grid)
    sextra = {}
    if "becsum" in extra:
        sextra["becsum"] = _turned_becsum(result.becsum)
    if "ns" in extra:
        sextra["ns"] = _turned_ns(result.ns)
    calculation, _, eigenvalues, states = fixed_density_states(
        ssystem, spseudos, lab, conv_thr=1e-10, calculation=calculation, **sextra)
    return spiral, (calculation, _frozen(calculation, eigenvalues, states))


CASES = [("us", "none"), ("paw", "none"), ("nc", "atomic"), ("nc", "ortho-atomic"),
         ("us", "atomic"), ("us", "ortho-atomic"), ("paw", "atomic"), ("paw", "ortho-atomic"),
         ("us-pbe", "none"), ("paw-pbe", "none"), ("us-rel", "none"), ("us", "atomic+J"),
         # The fix round's (2026-11-27), measured on this cell with the harness
         # ``spiral-forces-harness/identity.py``: force 1.6e-8, 1.5e-8 and 2.6e-8.
         ("paw", "atomic+J"), ("us", "ortho-atomic+J"), ("us-rel", "atomic")]


@pytest.mark.parametrize("dataset, kind", CASES)
def test_the_spiral_force_and_stress_are_the_supercell_ones(dataset, kind, pseudo_dir):
    """One test per case, so that its SCF and its supercell solve are paid for once."""
    (system, pseudos, unit, state), (supercell, sstate) = _pair(dataset, kind, pseudo_dir)
    spiral = np.asarray(compute_forces(Calculation(system, pseudos), state).forces)
    assert np.abs(spiral).min() > 1.0e-4  # every component of both atoms, not a residue
    unfolded = np.tile(spiral, (CELLS, 1))
    assert np.abs(np.asarray(compute_forces(supercell, sstate).forces) - unfolded).max() \
        < FORCE_IDENTITY_BY_DATASET.get(dataset, FORCE_IDENTITY)

    spiral = np.asarray(compute_stress(unit, state).tensor)
    assert np.abs(spiral[0, 2]) > 1.0e-6  # a shear entry, which the geometry allows
    assert np.abs(np.asarray(compute_stress(supercell, sstate).tensor) - spiral).max() \
        < STRESS_IDENTITY
