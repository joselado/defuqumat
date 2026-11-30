"""One energy mapping for spins and orbitals (``workflows/mapping.py``).

Stage 3 of ``plans/spin-orbital-model.md``. Each check below could fail, and
each says what it shares with the code it checks:

* the energies of the recovery tests come from a brute-force sum over the pairs of
  a large periodic cluster of classical vectors, found by their distance, and
  never from the design matrix. The orbital model of the cluster is the
  quadrupole of each site's actual orbital along the bond, from a quadrature of
  the real harmonics, so it shares no ``O_g``, no ``D`` matrix and no star with
  the code;
* the same ``J`` as ``sublattice_exchange`` on its own inputs, and as
  ``heisenberg_exchange`` times ``m^2`` with ``m != 1``;
* the number of invariants against a character count over the bond stabiliser,
  with the characters of ``E_g`` typed by hand, on three bonds whose counts differ;
* the guards: a biquadratic first shell against a bilinear shell at twice the
  distance on flat spirals, and the published four-state Ising form with its
  single-ion term.
"""

from __future__ import annotations

import itertools
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from defuqumat.hubbard.orbitals import OrbitalBasis
from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo.harmonics import real_spherical_harmonics
from defuqumat.system.builder import build_system
from defuqumat.workflows import mapping
from defuqumat.workflows.mapping import (
    BondTerm,
    MappingModel,
    MappingRankError,
    SiteTerm,
    SpiralState,
    SupercellState,
    energy_mapping,
    hermite_supercells,
    suggest_states,
    supercell_cells,
)
from defuqumat.workflows.spiral import heisenberg_exchange, sublattice_exchange

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
FEO = (ROOT / "docs" / "figures" / "dft-plus-u_feo" / "feo.in").read_text()
CUBIC = np.diag([1.0, 0.0, 0.0, 1.0, 0.0])     # the projector on (z2, x2-y2)

_DIAMOND = """&control
/
&system
  ibrav = 2, celldm(1) = 6.0, nat = 2, ntyp = 1, ecutwfc = 10.0
/
&electrons
/
ATOMIC_SPECIES
 H 1.0 H.pz-vbc.UPF
ATOMIC_POSITIONS alat
 H 0.00 0.00 0.00
 H 0.25 0.25 0.25
K_POINTS gamma
"""

_ONE_ATOM = """&control
/
&system
  ibrav = {ibrav}, celldm(1) = 6.0, nat = 1, ntyp = 1, ecutwfc = 10.0
/
&electrons
/
ATOMIC_SPECIES
 H 1.0 H.pz-vbc.UPF
ATOMIC_POSITIONS alat
 H 0.00 0.00 0.00
K_POINTS gamma
"""

# Two like atoms at +-(u, u, u) in the rhombohedral cell of FeO: the sites are
# related by inversion, each has C3v (the cell "pair" of CONVENTIONS.md).
PAIR = """&control
 calculation = 'scf'
/
&system
 ibrav = 0, celldm(1) = 8.19, nat = 2, ntyp = 1, ecutwfc = 20,
 occupations = 'smearing', degauss = 0.02
/
&electrons
/
CELL_PARAMETERS {alat}
0.50 0.50 1.00
0.50 1.00 0.50
1.00 0.50 0.50
ATOMIC_SPECIES
 Fe 55.8 Fe.upf
ATOMIC_POSITIONS {crystal}
 Fe  0.21  0.21  0.21
 Fe -0.21 -0.21 -0.21
K_POINTS automatic
 2 2 2 0 0 0
"""


def _system(text):
    return build_system(parse_pw_input(text))


# ----------------------------------------------------------------------------
# the brute-force cluster: pairs by distance, no group


class Cluster:
    """An ``L x L x L`` torus of primitive cells, its magnetic sites and their pairs.

    The pairs are found by Cartesian distance (rounded to 1e-6 alat) and species,
    with the shortest image on the torus; ``L`` is large enough that no pair is
    met twice. A shell is a ``(length, species_i, species_j)`` key.
    """

    def __init__(self, system, magnetic, size, cutoff):
        cell, structure = system.cell, system.structure
        self.at = np.asarray(cell.at) / cell.alat
        self.tau = np.asarray(structure.positions_crystal(cell))
        self.types = np.asarray(structure.types)
        self.magnetic = list(magnetic)
        self.size = size
        self.sites = [(t, a) for t in itertools.product(range(size), repeat=3)
                      for a in self.magnetic]
        self.index = {s: n for n, s in enumerate(self.sites)}
        self.pairs = []        # (n1, n2, shell, unit vector), each pair from both ends
        self.bonds = {}        # shell -> one bond (i, j, R) of it
        reach = range(-2, 3)
        for n1, (t, a) in enumerate(self.sites):
            for b in self.magnetic:
                for r in itertools.product(reach, repeat=3):
                    x = np.array(r) + self.tau[b] - self.tau[a]
                    v = x @ self.at
                    length = float(np.linalg.norm(v))
                    if length < 1e-8 or length > cutoff:
                        continue
                    other = tuple((np.array(t) + np.array(r)) % size)
                    n2 = self.index[(other, b)]
                    key = (round(length, 6),) + tuple(sorted((int(self.types[a]),
                                                              int(self.types[b]))))
                    self.pairs.append((n1, n2, key, v / length))
                    self.bonds.setdefault(key, (a, b, r))

    def shells(self):
        return sorted({key for _, _, key, _ in self.pairs})

    def energy(self, moments, model, single=None):
        """The energy per primitive cell: ``model(n1, n2, shell, u)`` over the pairs, plus ``single(n)``."""
        total = 0.0
        for n1, n2, key, u in self.pairs:
            total += model(n1, n2, key, u)
        total *= 0.5                                # each pair met from both ends
        if single is not None:
            total += sum(single(n) for n in range(len(self.sites)))
        return total / self.size**3

    def tile(self, state):
        """The moments and labels of a supercell state on the torus sites (own reduction)."""
        m = np.asarray(state.supercell)
        inverse = np.linalg.inv(m)
        cells = {tuple(c): n for n, c in enumerate(state.cells)}
        moments, labels = [], []
        for t, a in self.sites:
            t = np.array(t)
            assert np.allclose((self.size * np.eye(3)) @ inverse,
                               np.rint((self.size * np.eye(3)) @ inverse)), \
                "the torus is not a multiple of the supercell"
            reduced = t - np.floor(t @ inverse + 1e-9).astype(int) @ m
            c = cells[tuple(reduced)]
            k = self.magnetic.index(a)
            moments.append(state.moments[c, k])
            labels.append(np.nan if state.orbitals is None else state.orbitals[c, k])
        return np.array(moments), np.array(labels)

    def spiral(self, state):
        """The moments of a flat spiral on the torus sites (``q`` commensurate with ``L``)."""
        assert np.allclose(state.q * self.size, np.rint(state.q * self.size))
        moments, labels = [], []
        for t, a in self.sites:
            k = self.magnetic.index(a)
            angle = state.phases[k] - 2 * np.pi * state.q @ (np.array(t) + self.tau[a])
            moments.append([np.cos(angle), np.sin(angle), 0.0])
            labels.append(np.nan if state.orbitals is None else state.orbitals[k])
        return np.array(moments), np.array(labels)


def _random_unit(rng, shape):
    v = rng.normal(size=shape + (3,))
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


# ----------------------------------------------------------------------------
# spin only: the cluster, sublattice_exchange, heisenberg_exchange


def _diamond_cluster():
    system = _system(_DIAMOND)
    return system, Cluster(system, [0, 1], size=4, cutoff=0.85)


def _spin_model(truth):
    """``E = -sum_pairs [J (e.e) + B (e.e)^2]`` per shell."""
    def model(moments):
        def pair(n1, n2, key, u):
            x = moments[n1] @ moments[n2]
            j, b = truth.get(key, (0.0, 0.0))
            return -j * x - b * x * x
        return pair
    return model


def test_the_design_row_is_the_cluster_sum_and_the_fit_recovers_the_couplings():
    """Spin terms on diamond: three shells with a biquadratic first shell.

    The design row times the known couplings equals the brute-force cluster sum
    on every state, supercells and spirals alike, and the fit recovers the
    couplings from the cluster energies.
    """
    system, cluster = _diamond_cluster()
    shells = cluster.shells()
    assert len(shells) == 3
    truth = {shells[0]: (0.0031, 0.0007), shells[1]: (-0.0012, 0.0), shells[2]: (0.0004, 0.0)}
    representatives = [(0, 1, (0, 0, 0)), (0, 0, (1, 0, 0)), (0, 1, (-1, 0, 0))]
    terms = [BondTerm(representatives[0], 1), BondTerm(representatives[0], 2),
             BondTerm(representatives[1], 1), BondTerm(representatives[2], 1)]
    model = MappingModel(system.cell, system.structure, [0, 1], terms)
    assert [len(inv.bonds) for inv in model.invariants] == [4, 4, 12, 12]
    assert not model.vanishing and not model.dependent

    rng = np.random.default_rng(3)
    states = []
    for supercell in ([[2, 0, 0], [0, 1, 0], [0, 0, 1]], [[1, 0, 0], [1, 2, 0], [0, 0, 2]],
                      np.diag([2, 2, 1]), np.diag([2, 2, 2])):
        for _ in range(4):
            ncell = len(supercell_cells(supercell))
            states.append(SupercellState(supercell, _random_unit(rng, (ncell, 2))))
    for _ in range(8):
        q = rng.integers(0, 4, size=3) / 4.0
        states.append(SpiralState(q, rng.uniform(0, 2 * np.pi, size=2)))

    c = np.array([-1.7, truth[shells[0]][0], truth[shells[0]][1], truth[shells[1]][0],
                  truth[shells[2]][0]])
    energies, worst = [], 0.0
    for state in states:
        moments, _ = (cluster.spiral(state) if isinstance(state, SpiralState)
                      else cluster.tile(state))
        e = -1.7 + cluster.energy(moments, _spin_model(truth)(moments))
        worst = max(worst, abs(model.rows(state)[0] @ c - e))
        energies.append(e * state.ncell)
    assert worst < 1e-13

    fitted = [SupercellState(s.supercell, s.moments, energy=e) if isinstance(s, SupercellState)
              else SpiralState(s.q, s.phases, energy=e) for s, e in zip(states, energies)]
    fit = energy_mapping(fitted, model=model)
    assert np.allclose(fit.parameters, c, atol=1e-12)
    assert np.abs(fit.residuals).max() < 1e-12
    assert np.abs(fit.loo_errors).max() < 1e-12


def test_a_commensurate_spiral_and_its_supercell_have_the_same_row():
    system, _ = _diamond_cluster()
    terms = [BondTerm((0, 1, (0, 0, 0)), 1), BondTerm((0, 1, (0, 0, 0)), 2),
             BondTerm((0, 0, (1, 0, 0)), 1)]
    model = MappingModel(system.cell, system.structure, [0, 1], terms)
    tau = np.asarray(system.structure.positions_crystal(system.cell))
    q, phases = np.array([0.5, 0.0, 0.25]), np.array([0.3, 2.1])
    supercell = np.diag([2, 1, 4])
    cells = supercell_cells(supercell)
    moments = np.zeros((len(cells), 2, 3))
    for c, t in enumerate(cells):
        for k in range(2):
            angle = phases[k] - 2 * np.pi * q @ (t + tau[k])
            moments[c, k] = [np.cos(angle), np.sin(angle), 0.0]
    a = model.rows(SpiralState(q, phases))[0]
    b = model.rows(SupercellState(supercell, moments))[0]
    assert np.abs(a - b).max() < 1e-13


def test_the_slopes_are_the_derivative_of_the_spiral_row():
    system, _ = _diamond_cluster()
    terms = [BondTerm((0, 1, (0, 0, 0)), 1), BondTerm((0, 1, (0, 0, 0)), 2),
             BondTerm((0, 0, (1, 0, 0)), 1)]
    model = MappingModel(system.cell, system.structure, [0, 1], terms)
    q, phases, h = np.array([0.13, -0.21, 0.37]), np.array([0.3, 2.1]), 1e-6
    _, slope = model.rows(SpiralState(q, phases))
    for c in range(3):
        dq = np.zeros(3)
        dq[c] = h
        difference = (model.rows(SpiralState(q + dq, phases))[0]
                      - model.rows(SpiralState(q - dq, phases))[0]) / (2 * h)
        assert np.abs(difference - slope[c]).max() < 1e-8


def test_the_same_j_as_sublattice_exchange_on_its_own_inputs():
    """The construction of ``test_sublattice_exchange.py``: diamond, three shells,
    40 random spirals with the A-B angle phi in the turning frame."""
    system, cluster = _diamond_cluster()
    cell, structure = system.cell, system.structure
    representatives = [(0, 1, (0, 0, 0)), (0, 0, (1, 0, 0)), (0, 1, (-1, 0, 0))]
    rng = np.random.default_rng(7)
    q = rng.uniform(-0.5, 0.5, size=(40, 3))
    phi = rng.uniform(0.0, 2.0 * np.pi, size=40)
    tau = np.asarray(structure.positions_crystal(cell))
    truth = (0.0031, -0.0012, 0.0004)
    energy = np.full(40, -1.25)
    # The energies as the sublattice test writes them: brute-force bonds by length.
    bonds = {}
    at = np.asarray(cell.at) / cell.alat
    for i, j in itertools.product(range(2), repeat=2):
        for lattice in itertools.product(range(-3, 4), repeat=3):
            length = float(np.linalg.norm((tau[j] + np.array(lattice) - tau[i]) @ at))
            if 1e-8 < length < 0.85:
                key = min((i, j, lattice), (j, i, tuple(-x for x in lattice)))
                bonds[key] = round(length, 6)
    lengths = sorted(set(bonds.values()))
    for (i, j, lattice), length in bonds.items():
        def theta(atom, r):
            return phi * atom - 2 * np.pi * q @ (np.array(r, dtype=float) + tau[atom])
        energy -= truth[lengths.index(length)] * np.cos(theta(j, lattice) - theta(i, (0, 0, 0)))
    reference = sublattice_exchange(q, phi, energy, cell, structure, shells=representatives,
                                    sublattice=[0, 1])
    states = [SpiralState(q[n], [0.0, phi[n]], energy=energy[n]) for n in range(40)]
    fit = energy_mapping(states, cell, structure, [0, 1],
                         [BondTerm(b, 1) for b in representatives])
    assert np.allclose(fit.parameters[1:], reference.couplings, atol=1e-13)
    assert np.allclose(fit.parameters[1:], truth, atol=1e-13)
    assert fit.parameter("offset") == pytest.approx(reference.offset, abs=1e-13)
    assert [set(inv.bonds) for inv in fit.model.invariants] == [set(s) for s in reference.bonds]


def test_the_same_j_as_heisenberg_exchange_times_m_squared():
    """fcc, two shells, a moment of 2.3: heisenberg_exchange fits m^2 J, this fits J."""
    system = _system(_ONE_ATOM.format(ibrav=2))
    cell, structure = system.cell, system.structure
    at = np.asarray(cell.at) / cell.alat
    rng = np.random.default_rng(11)
    q = np.vstack([np.zeros(3), rng.uniform(-0.5, 0.5, size=(12, 3))])
    m = 2.3
    truth = {0.707107: 0.004, 1.0: -0.0015}
    energy = np.full(len(q), -3.0)
    seen = set()
    for r in itertools.product(range(-2, 3), repeat=3):
        length = round(float(np.linalg.norm(np.array(r) @ at)), 6)
        if length in truth and tuple(-x for x in r) not in seen:
            seen.add(r)
            energy -= truth[length] * np.cos(2 * np.pi * q @ np.array(r))
    scan = SimpleNamespace(wavevectors=q, energies=energy,
                           moments=np.tile([0.0, 0.0, m], (len(q), 1)))
    shells = [[1, 0, 0], [1, 1, -1]]
    j_heisenberg = heisenberg_exchange(scan, cell, shells)
    lengths = [round(float(np.linalg.norm(np.array(s) @ at)), 6) for s in shells]
    assert lengths == [0.707107, 1.0]
    states = [SpiralState(q[n], [0.0], energy=energy[n]) for n in range(len(q))]
    fit = energy_mapping(states, cell, structure, [0], [BondTerm((0, 0, s), 1) for s in shells])
    assert np.allclose(fit.parameters[1:], m**2 * np.asarray(j_heisenberg), atol=1e-13)
    assert np.allclose(fit.parameters[1:], [truth[x] for x in lengths], atol=1e-13)
    # ...and the factor is visible: J itself is off by m^2 - 1.
    assert np.abs(fit.parameters[1:] - np.asarray(j_heisenberg)).max() > 1e-3


# ----------------------------------------------------------------------------
# the guards


def test_a_biquadratic_first_shell_and_a_bilinear_shell_at_twice_the_distance_on_spirals():
    """On flat spirals (e.e)^2 = (1 + cos 2x) / 2, so the biquadratic first shell is
    the offset plus half the bilinear shell at 2R: the refusal names the three."""
    system = _system(_ONE_ATOM.format(ibrav=1))
    terms = [BondTerm((0, 0, (1, 0, 0)), 2), BondTerm((0, 0, (2, 0, 0)), 1)]
    model = MappingModel(system.cell, system.structure, [0], terms)
    rng = np.random.default_rng(5)
    states = [SpiralState(rng.uniform(-0.5, 0.5, 3), [0.0], energy=rng.normal())
              for _ in range(12)]
    with pytest.raises(MappingRankError) as error:
        energy_mapping(states, model=model)
    message = str(error.value)
    for name in model.names:
        assert f"[{name}]" in message
    # Noncollinear supercells separate them.
    states = []
    for supercell in (np.diag([2, 1, 1]), np.diag([3, 1, 1]), np.diag([4, 1, 1]),
                      np.diag([2, 2, 1])):
        for _ in range(3):
            ncell = len(supercell_cells(supercell))
            states.append(SupercellState(supercell, _random_unit(rng, (ncell, 1)),
                                         energy=rng.normal()))
    fit = energy_mapping(states, model=model)
    assert np.isfinite(fit.condition)


def test_errors_are_none_when_the_states_equal_the_parameters_and_loo_matches_the_hat_matrix():
    system, _ = _diamond_cluster()
    terms = [BondTerm((0, 1, (0, 0, 0)), 1), BondTerm((0, 0, (1, 0, 0)), 1)]
    model = MappingModel(system.cell, system.structure, [0, 1], terms)
    rng = np.random.default_rng(9)
    states = [SpiralState(rng.uniform(-0.5, 0.5, 3), rng.uniform(0, 6, 2),
                          energy=rng.normal()) for _ in range(3)]
    exact = energy_mapping(states, model=model)
    assert exact.errors is None
    assert np.abs(exact.residuals).max() < 1e-12
    assert exact.unpredictable == (0, 1, 2)
    states += [SpiralState(rng.uniform(-0.5, 0.5, 3), rng.uniform(0, 6, 2),
                           energy=rng.normal()) for _ in range(5)]
    fit = energy_mapping(states, model=model)
    assert fit.errors is not None and np.all(fit.errors > 0)
    a = model.design(states)
    y = np.array([s.energy for s in states])
    hat = a @ np.linalg.inv(a.T @ a) @ a.T
    loo = y - (y - hat @ y) / (1 - np.diag(hat))
    assert np.abs(fit.loo - loo).max() < 1e-10


# ----------------------------------------------------------------------------
# Ising labels: the published four-state form


def _ising_states(energy):
    """Spin F/AF times orbital ++, +-, -- in the primitive diamond cell."""
    out = []
    for spins, orbitals in itertools.product(((1, 1), (1, -1)), ((1, 1), (1, -1), (-1, -1))):
        out.append(SupercellState.collinear(np.eye(3), [spins], orbitals=[orbitals],
                                            energy=None if energy is None else energy(spins,
                                                                                    orbitals)))
    return out


#: The refusal of the four states F/AF x (++, +-) with unrelated Ising labels: two
#: relations, one with h and one with the odd bond term, and the hint.
FOUR_STATE_REFUSAL = (
    "the states do not separate these terms: on every state +1 [offset] +1 [site 0: s] "
    "-0.25 [0-1 R=(0,0,0): s_i s_j] = 0; +1 [0-1 R=(0,0,0): (e_i.e_j)] +1 "
    "[0-1 R=(0,0,0): (e_i.e_j) s_i s_j] -2 [0-1 R=(0,0,0): (e_i.e_j) s_i] = 0. There are "
    "4 rows for 6 parameters. The Ising labels carry a single-ion term and bond terms odd "
    "in the labels; add the state with both labels reversed")


def test_the_four_state_ising_form_names_the_odd_terms_and_the_reversed_state_fixes_them():
    """E = E0 - sum_bonds [J e.e + K s s + D (e.e) s s + J' (e.e)(s_i + s_j)] - h sum s.

    Labels whose relation is not stated allow every term odd in them: h, and
    J' (the exchange of a (++) bond differs from that of a (--) bond). The model
    adds both. E(++) - E(+-) = -(8 K + 8 D (e.e) + 2 h + 8 J' (e.e)) on the four
    nearest bonds, so a four-state fit reads a sum of them as K. The four states
    F/AF x (++, +-) are refused with the relations and the hint. With the two
    (--) states the six states fix the six numbers.
    """
    system, cluster = _diamond_cluster()
    nn = cluster.shells()[0]
    e0, j, k, d, h, jp = -2.0, 0.003, 0.0011, -0.0004, 0.0023, 0.0006

    def energy(spins, orbitals):
        moments = np.array([[0, 0, spins[a]] for t, a in cluster.sites], dtype=float)
        labels = np.array([orbitals[a] for t, a in cluster.sites], dtype=float)

        def pair(n1, n2, key, u):
            if key != nn:
                return 0.0
            x = moments[n1] @ moments[n2]
            s = labels[n1] * labels[n2]
            return -j * x - k * s - d * x * s - jp * x * (labels[n1] + labels[n2])
        single = -h * sum(orbitals)
        return e0 + cluster.energy(moments, pair) + single

    bond = (0, 1, (0, 0, 0))
    terms = [BondTerm(bond, 1), BondTerm(bond, 0, (1, 1)), BondTerm(bond, 1, (1, 1))]
    with pytest.warns(UserWarning) as record:
        model = MappingModel(system.cell, system.structure, [0, 1], terms, ising=True)
    messages = " ".join(str(w.message) for w in record)
    assert "both labels" in messages and "invariant under every one of the 48" in messages
    odd = "0-1 R=(0,0,0): (e_i.e_j) s_i"
    assert model.names == ("offset", "site 0: s", "0-1 R=(0,0,0): (e_i.e_j)",
                           "0-1 R=(0,0,0): s_i s_j", "0-1 R=(0,0,0): (e_i.e_j) s_i s_j", odd)
    assert model.ising_added == ("site 0: s", odd)
    states = _ising_states(energy)
    plus_plus, plus_minus = states[0], states[1]
    assert plus_plus.energy - plus_minus.energy == pytest.approx(
        -(8 * k + 8 * d + 2 * h + 8 * jp), abs=1e-14)
    four = [s for s in states if not np.all(s.orbitals == -1)]
    with pytest.raises(MappingRankError, match="both labels reversed") as error:
        energy_mapping(four, model=model)
    assert str(error.value) == FOUR_STATE_REFUSAL
    fit = energy_mapping(states, model=model)
    assert np.abs(fit.residuals).max() < 1e-14
    assert np.allclose(fit.parameters, [e0, h, j, k, d, 2 * jp], atol=1e-13)


def test_ising_labels_related_by_a_site_mirror_have_no_single_ion_term():
    """The pair cell, with the two labels related by the named mirror of site 0.

    The threefold axis sends a label to a third orbital state, so the stars use the
    subgroup that keeps the pair, and there the single-ion seed vanishes. With two
    unrelated angles no site operation exchanges them, and h is carried.
    """
    pair = _system(PAIR)
    basis = OrbitalBasis.build(pair, {0: 2, 1: 2}, {0: CUBIC, 1: CUBIC})
    doublet = basis.doublets(0)[0]
    mirror = basis.frames[0].reflection
    det, alpha = basis.turn(mirror, 0, doublet)
    assert det == -1
    plus = 0.4
    minus = 2 * alpha - plus
    angles = {0: (plus, minus), 1: (plus, minus)}       # O of the inversion is 1
    bond = (0, 1, (0, 0, 0))
    terms = [SiteTerm(0, 1), BondTerm(bond, 0, (1, 1))]
    with pytest.warns(UserWarning, match="third orbital state"):
        model = MappingModel(pair.cell, pair.structure, [0, 1], terms, basis=basis,
                             doublet=doublet, ising=angles)
    assert len(model.operations) == 4                   # E, the mirror, i, the twofold axis
    assert "site 0: s" in model.vanishing
    assert not any("single-ion" in n for n in model.notes)
    with pytest.warns(UserWarning) as record:
        unrelated = MappingModel(pair.cell, pair.structure, [0, 1], terms, basis=basis,
                                 doublet=doublet, ising={0: (plus, plus + 1.0),
                                                         1: (plus, plus + 1.0)})
    messages = " ".join(str(w.message) for w in record)
    assert "third orbital state" in messages and "both labels" in messages
    assert len(unrelated.operations) == 2               # E and the inversion
    assert "site 0: s" in unrelated.names


def test_a_complex_orbital_label_is_refused():
    with pytest.raises(ValueError, match="tau\\^y"):
        SpiralState([0, 0, 0], [0.0], orbitals=[0.3 + 0.2j])


# ----------------------------------------------------------------------------
# suggest_states


def test_suggest_states_names_the_biquadratic_term_unreachable_on_collinear_states():
    system, _ = _diamond_cluster()
    terms = [BondTerm((0, 1, (0, 0, 0)), 1), BondTerm((0, 1, (0, 0, 0)), 2),
             BondTerm((0, 0, (1, 0, 0)), 1), BondTerm((0, 1, (-1, 0, 0)), 1)]
    model = MappingModel(system.cell, system.structure, [0, 1], terms)
    assert len(hermite_supercells(2)) == 7 and len(hermite_supercells(4)) == 35
    suggestion = suggest_states(model, max_cells=2)
    assert len(suggestion.unreachable) == 1
    assert "(e_i.e_j)^2" in suggestion.unreachable[0] and "[offset]" in suggestion.unreachable[0]
    assert len(suggestion.states) == 4                  # offset and the three J
    rows = model.design(suggestion.states)
    reachable = np.delete(rows, 2, axis=1)
    assert np.linalg.matrix_rank(reachable) == 4
    assert np.isfinite(suggestion.condition)


# ----------------------------------------------------------------------------
# orbitals: the count of invariants, and a bond-dependent model in a cluster


def _proper_angle(rotation):
    """The angle (degrees) of the proper part ``det(R) R`` of a Cartesian operation."""
    proper = np.linalg.det(rotation) * rotation
    return float(np.degrees(np.arccos(np.clip((np.trace(proper) - 1) / 2, -1, 1))))


#: The character of the doublet E (or E_g) of the site groups D3d and C3v, by the
#: angle of the proper part: identity and inversion 2, the threefold -1, the
#: twofold (C2', and the mirrors through their proper part) 0. Typed by hand.
_CHI_E = {0: 2.0, 120: -1.0, 180: 0.0}


def _hand_count(system, bond):
    """Invariants of the bilinear tau_i tau_j on a bond: a character sum over its stabiliser.

    A non-reversing operation contributes chi(g)^2, a reversing one chi(g^2)
    (the trace of the swap times the two actions). No D matrix, no O_g.
    """
    group = system.symmetry_group()
    positions = np.asarray(system.structure.positions_crystal(system.cell))
    at = np.asarray(system.cell.at)
    i, j, r = bond

    def locate(x):
        d = x[None, :] - positions
        n = int(np.flatnonzero(np.all(np.abs(d - np.rint(d)) < 1e-5, axis=1))[0])
        return n, np.rint(d[n]).astype(int)

    def key(a, b, d):
        return min((a, b, tuple(d)), (b, a, tuple(-np.asarray(d))))

    reference = key(i, j, np.asarray(r))
    total, size = 0.0, 0
    for rotation, translation in zip(group.rotation_array(), group.translation_array()):
        a, sa = locate(positions[i] @ rotation + translation)
        b, sb = locate((positions[j] + np.asarray(r)) @ rotation + translation)
        d = sb - sa
        if key(a, b, d) != reference:
            continue
        size += 1
        cart = at.T @ rotation.T @ np.linalg.inv(at.T)
        reverses = (a, b, tuple(d)) != (i, j, tuple(r))
        if not reverses:
            total += _CHI_E[round(_proper_angle(cart))] ** 2
        else:
            total += _CHI_E[round(_proper_angle(cart @ cart))]
    return total / size, size


@pytest.mark.parametrize("cell, atoms, bond, expected", [
    ("pair", (0, 1), (0, 1, (0, 0, 0)), 1),          # on the threefold axis, all 12 keep it
    ("pair", (0, 1), (0, 0, (1, -1, 0)), 3),         # A-A in the plane, one mirror reverses it
    ("feo", (2, 3), (2, 2, (1, -1, 0)), 2),          # Fe1-Fe1 in the plane, C2h
    ("feo", (2, 3), (2, 3, (0, 0, 0)), 1),           # Fe1-Fe2 along the threefold axis
    ("feo", (2, 3), (2, 3, (-1, 0, 0)), 2),          # Fe1-Fe2 nearest neighbours, one mirror
])
def test_the_bilinear_orbital_invariants_match_a_character_count(cell, atoms, bond, expected):
    system = _system(PAIR if cell == "pair" else FEO)
    basis = OrbitalBasis.build(system, {a: 2 for a in atoms}, {a: CUBIC for a in atoms})
    doublet = basis.doublets(atoms[0])[0]
    count, stabiliser = _hand_count(system, bond)
    assert count == pytest.approx(round(count), abs=1e-12)
    assert round(count) == expected
    model = MappingModel(system.cell, system.structure, list(atoms),
                         [BondTerm(bond, 0, (1, 1))], basis=basis, doublet=doublet)
    assert len(model.invariants) == round(count)
    assert len(model.vanishing) + len(model.dependent) == 4 - round(count)


def test_the_single_ion_terms_of_a_d3d_doublet():
    """D3d: no invariant of order 1 or 2, one of order 3, and it is cos(3 theta)
    because the named reflection sends theta to -theta."""
    system = _system(FEO)
    basis = OrbitalBasis.build(system, {2: 2, 3: 2}, {2: CUBIC, 3: CUBIC})
    doublet = basis.doublets(2)[0]
    terms = [SiteTerm(2, n) for n in (1, 2, 3)]
    model = MappingModel(system.cell, system.structure, [2, 3], terms, basis=basis,
                         doublet=doublet)
    # The hand count: chi_n = 2 T_n(chi / 2) on an operation of determinant +1 on
    # the doublet (chi != 0 here), 0 on a reflection, averaged over the 12.
    group = system.symmetry_group()
    at = np.asarray(system.cell.at)
    chis = [_CHI_E[round(_proper_angle(at.T @ r.T @ np.linalg.inv(at.T)))]
            for r in group.rotation_array()]
    assert len(chis) == 12
    hand = [sum(0.0 if c == 0 else 2 * np.cos(n * np.arccos(c / 2)) for c in chis) / 12
            for n in (1, 2, 3)]
    assert np.allclose(hand, [0, 0, 1], atol=1e-12)
    assert model.names == ("offset", "site 2: cos(3 th)")
    assert set(model.vanishing) == {"site 2: cos(th)", "site 2: sin(th)", "site 2: cos(2 th)",
                                    "site 2: sin(2 th)", "site 2: sin(3 th)"}


def _quadrupole_matrices():
    """``u -> Q_u[m, m'] = int Y_m Y_m' P2(u . r) dOmega`` on the code's l = 2 harmonics."""
    x, w = np.polynomial.legendre.leggauss(16)
    phi = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    ct, ph = np.meshgrid(x, phi, indexing="ij")
    st = np.sqrt(1 - ct**2)
    r = np.stack([st * np.cos(ph), st * np.sin(ph), ct], axis=-1).reshape(-1, 3)
    weights = (w[:, None] * np.full_like(ph, 2 * np.pi / 32)).reshape(-1)
    y = np.asarray(real_spherical_harmonics(r, 2))[:, 4:9]
    assert np.abs((y * weights[:, None]).T @ y - np.eye(5)).max() < 1e-12

    def q(u):
        p2 = 1.5 * (r @ u) ** 2 - 0.5
        return (y * (weights * p2)[:, None]).T @ y
    return q


def _orbital_cluster_model(cluster, basis, doublet, couplings):
    """The hand model on the cluster: Heisenberg and biquadratic per shell, the
    quadrupoles of the two orbitals along the bond (with and without e.e), and a
    single-ion sum of the cubes of the quadrupoles along x, y and z."""
    q = _quadrupole_matrices()
    axes = {c: q(np.eye(3)[c]) for c in range(3)}
    vectors = {a: basis.doublet_vectors(a, doublet) for a in cluster.magnetic}
    cache = {}

    def quad(u):
        k = tuple(np.round(u, 9))
        if k not in cache:
            cache[k] = q(u)
        return cache[k]

    def energy(moments, labels):
        psi = np.array([vectors[a] @ [np.cos(th / 2), np.sin(th / 2)]
                        for (t, a), th in zip(cluster.sites, labels)])

        def pair(n1, n2, key, u):
            j, b, k, d = couplings.get(key, (0.0, 0.0, 0.0, 0.0))
            x = moments[n1] @ moments[n2]
            m = quad(u)
            w = (psi[n1] @ m @ psi[n1]) * (psi[n2] @ m @ psi[n2])
            return -j * x - b * x * x - k * w - d * x * w

        def single(n):
            return -couplings["h"] * sum((psi[n] @ axes[c] @ psi[n]) ** 3 for c in range(3))
        return cluster.energy(moments, pair, single)
    return energy


def _orbital_terms(cluster, shells):
    terms = []
    for key in shells:
        bond = cluster.bonds[key]
        bond = (bond[0], bond[1], tuple(int(x) for x in bond[2]))
        terms += [BondTerm(bond, 1), BondTerm(bond, 2)]
        for p in (0, 1):
            terms += [BondTerm(bond, p, (1, 1)), BondTerm(bond, p, (1, 0)),
                      BondTerm(bond, p, (0, 1))]
    for a in cluster.magnetic:
        terms += [SiteTerm(a, n) for n in (1, 2, 3)]
    return terms


def _orbital_states(cluster, nmag, rng, count):
    # Period four along the in-plane bonds: on a bond from an atom to its own
    # image the antisymmetric term tau_i x tau_j sums to zero on a flat spiral and
    # on a period of two (between two sublattices a spiral can fix it).
    supercells = [np.diag([4, 1, 1]), np.diag([1, 4, 1]), [[1, 0, 0], [1, 2, 0], [0, 0, 2]],
                  np.diag([2, 2, 2]), np.diag([1, 1, 4]), [[4, 0, 0], [1, 1, 0], [0, 0, 1]]]
    states = []
    for n in range(count):
        if n % 4 == 3:
            q = rng.integers(0, cluster.size, size=3) / cluster.size
            states.append(SpiralState(q, rng.uniform(0, 2 * np.pi, nmag),
                                      orbitals=rng.uniform(0, 2 * np.pi, nmag)))
        else:
            m = supercells[n % len(supercells)]
            ncell = len(supercell_cells(m))
            states.append(SupercellState(m, _random_unit(rng, (ncell, nmag)),
                                         orbitals=rng.uniform(0, 2 * np.pi, (ncell, nmag))))
    return states


def _with_energies(cluster, states, energy):
    out = []
    for s in states:
        moments, labels = cluster.spiral(s) if isinstance(s, SpiralState) else cluster.tile(s)
        e = energy(moments, labels) - 3.0
        if isinstance(s, SpiralState):
            out.append(SpiralState(s.q, s.phases, orbitals=s.orbitals, energy=e))
        else:
            out.append(SupercellState(s.supercell, s.moments, orbitals=s.orbitals,
                                      energy=e * s.ncell))
    return out


@pytest.mark.parametrize("cell", ["feo", "pair"])
def test_a_bond_dependent_orbital_model_in_a_cluster_is_recovered(cell, monkeypatch):
    """The quadrupole model of the cluster lies in the span of the invariants.

    FeO: every operation keeps both irons, and the Fe1-Fe1 bonds are reversed by
    the inversion. The pair: the inversion and the twofold axes swap the two
    sites, so the frames of two sites and a reversal that swaps them both enter.
    The fit reproduces the cluster energies to round-off, predicts states it did
    not see, and recovers J and B exactly. With the pull-back in the wrong
    direction (W in place of W^T) the same energies are not in the span.
    """
    if cell == "feo":
        system, atoms, cutoff = _system(FEO), [2, 3], 0.75
    else:
        system, atoms, cutoff = _system(PAIR), [0, 1], 0.75
    basis = OrbitalBasis.build(system, {a: 2 for a in atoms}, {a: CUBIC for a in atoms})
    doublet = basis.doublets(atoms[0])[0]
    cluster = Cluster(system, atoms, size=4, cutoff=cutoff)
    shells = cluster.shells()
    rng = np.random.default_rng(23)
    couplings = {"h": 0.0021}
    for key in shells:
        couplings[key] = tuple(rng.uniform(-0.004, 0.004, 4))
    energy = _orbital_cluster_model(cluster, basis, doublet, couplings)
    terms = _orbital_terms(cluster, shells)
    model = MappingModel(system.cell, system.structure, atoms, terms, basis=basis,
                         doublet=doublet)
    nparam = len(model.names)
    states = _with_energies(cluster, _orbital_states(cluster, len(atoms), rng, nparam + 16),
                            energy)
    fit = energy_mapping(states, model=model)
    scale = np.std(fit.energies)
    assert np.abs(fit.residuals).max() < 1e-11
    assert np.abs(fit.loo_errors).max() < 1e-10
    # The quadrupole has a constant part c0 = Tr(B^T Q_u B) / 2 on each orbital,
    # so the term D (e.e) w_i w_j holds a Heisenberg D c0_i c0_j, and the J of the
    # seed (e_i.e_j) is J + D c0_i c0_j.
    q = _quadrupole_matrices()
    at = np.asarray(system.cell.at) / system.cell.alat
    tau = np.asarray(system.structure.positions_crystal(system.cell))
    for key in shells:
        bond = cluster.bonds[key]
        bond = (bond[0], bond[1], tuple(int(x) for x in bond[2]))
        u = (np.array(bond[2]) + tau[bond[1]] - tau[bond[0]]) @ at
        m = q(u / np.linalg.norm(u))
        c0 = [0.5 * np.trace(basis.doublet_vectors(a, doublet).T @ m
                             @ basis.doublet_vectors(a, doublet)) for a in bond[:2]]
        expected_j = couplings[key][0] + couplings[key][3] * c0[0] * c0[1]
        j_name = next(inv.name for inv in model.invariants if inv.term == BondTerm(bond, 1))
        b_name = next(inv.name for inv in model.invariants if inv.term == BondTerm(bond, 2))
        assert fit.parameter(j_name) == pytest.approx(expected_j, abs=1e-11)
        assert fit.parameter(b_name) == pytest.approx(couplings[key][1], abs=1e-11)

    monkeypatch.setattr(mapping, "_pullback_matrix", lambda w: w)
    wrong = MappingModel(system.cell, system.structure, atoms, terms, basis=basis,
                         doublet=doublet)
    wrong_fit = energy_mapping(states, model=wrong)
    assert np.abs(wrong_fit.residuals).max() > 1e-4 * scale



# ----------------------------------------------------------------------------
# slopes in a fit, a stated subgroup, the options of suggest_states, refusals


def test_two_spirals_with_slopes_fix_four_parameters_and_the_sign_of_a_slope_matters():
    """Diamond, offset + J1 + B1 + J2. Energies and dE/dq written here from the
    bonds found by length; two spirals give 2 + 6 rows for 4 parameters."""
    system, cluster = _diamond_cluster()
    cell, structure = system.cell, system.structure
    tau = np.asarray(structure.positions_crystal(cell))
    at = np.asarray(cell.at) / cell.alat
    j1, b1, j2, e0 = 0.003, 0.0009, -0.0011, -1.5
    bonds = {}
    for i, j in itertools.product(range(2), repeat=2):
        for lattice in itertools.product(range(-3, 4), repeat=3):
            length = round(float(np.linalg.norm((tau[j] + np.array(lattice) - tau[i]) @ at)), 6)
            if length in (0.433013, 0.707107):
                bonds[min((i, j, lattice), (j, i, tuple(-x for x in lattice)))] = length

    def energy_and_slope(q, phases):
        e, g = e0, np.zeros(3)
        for (i, j, lattice), length in bonds.items():
            s = np.array(lattice, dtype=float) + tau[j] - tau[i]
            delta = phases[j] - phases[i] - 2 * np.pi * q @ s
            if length == 0.433013:
                e -= j1 * np.cos(delta) + b1 * np.cos(delta) ** 2
                g -= 2 * np.pi * s * (j1 * np.sin(delta) + 2 * b1 * np.cos(delta) * np.sin(delta))
            else:
                e -= j2 * np.cos(delta)
                g -= 2 * np.pi * s * j2 * np.sin(delta)
        return e, g

    terms = [BondTerm((0, 1, (0, 0, 0)), 1), BondTerm((0, 1, (0, 0, 0)), 2),
             BondTerm((0, 0, (1, 0, 0)), 1)]
    model = MappingModel(cell, structure, [0, 1], terms)
    spirals = [(np.array([0.13, -0.21, 0.37]), np.array([0.0, 0.9])),
               (np.array([0.31, 0.07, -0.18]), np.array([0.0, 2.3]))]
    states = []
    for q, phases in spirals:
        e, g = energy_and_slope(q, phases)
        states.append(SpiralState(q, phases, energy=e, slopes=g))
    fit = energy_mapping(states, model=model, energy_sigma=1e-5)
    assert np.allclose(fit.parameters, [e0, j1, b1, j2], atol=1e-12)
    assert max(np.abs(r).max() for r in fit.slope_residuals) < 1e-12
    assert fit.errors is not None and np.all(np.isfinite(fit.errors))
    assert np.abs(fit.loo_errors).max() < 1e-10       # one spiral and its slopes fix 4
    with pytest.raises(MappingRankError):
        energy_mapping([SpiralState(s.q, s.phases, energy=s.energy) for s in states],
                       model=model)
    flipped = [SpiralState(s.q, s.phases, energy=s.energy, slopes=-s.slopes) for s in states]
    wrong = energy_mapping(flipped, model=model)
    assert max(np.abs(r).max() for r in wrong.slope_residuals) > 1e-3


def _feo_seed_group(system, basis):
    """The four operations that keep a d_z2 minority seed on both irons: E, i, the
    twofold axis [1-10] and the mirror of the same normal (CODE.md)."""
    from defuqumat.system.symmetry import Symmetries

    group = system.symmetry_group()
    at = np.asarray(system.cell.at)
    keep = []
    for s, (r, t) in enumerate(zip(group.rotation_array(), group.translation_array())):
        cart = at.T @ r.T @ np.linalg.inv(at.T)
        proper = np.linalg.det(cart) * cart
        axis = np.array([1.0, -1.0, 0.0]) / np.sqrt(2)
        if np.allclose(proper, np.eye(3)) or np.allclose(proper, 2 * np.outer(axis, axis)
                                                         - np.eye(3)):
            keep.append(s)
    assert len(keep) == 4
    return Symmetries(rotations=tuple(group.rotations[s] for s in keep),
                      translations=tuple(group.translations[s] for s in keep))


def test_a_stated_subgroup_splits_the_star_of_the_in_plane_bonds():
    """FeO under the group of a d_z2 seed: the three Fe1-Fe1 bonds in the (111)
    plane split into the one along [1-10] and the two others. An operation that the
    basis does not have is refused."""
    system = _system(FEO)
    basis = OrbitalBasis.build(system, {2: 2, 3: 2}, {2: CUBIC, 3: CUBIC})
    doublet = {2: basis.doublets(2)[0], 3: basis.doublets(3)[0]}
    sub = _feo_seed_group(system, basis)
    terms = [BondTerm((2, 2, (1, -1, 0)), 1), BondTerm((2, 2, (0, -1, 1)), 1),
             BondTerm((2, 2, (1, -1, 0)), 0, (1, 1))]
    full = MappingModel(system.cell, system.structure, [2, 3], terms, basis=basis,
                        doublet=doublet)
    assert [len(inv.bonds) for inv in full.invariants[:1]] == [3]
    assert "2-2 R=(0,-1,1): (e_i.e_j)" in dict(full.dependent)
    split = MappingModel(system.cell, system.structure, [2, 3], terms, basis=basis,
                         doublet=doublet, symmetries=sub)
    assert len(split.operations) == 4
    assert [len(inv.bonds) for inv in split.invariants[:2]] == [2, 1]
    # One mirror reverses the [1-10] bond and no operation reverses or swaps the
    # two others' members beyond E, i: the orbital seeds of the star of two keep
    # more invariants than under the full group (2).
    assert len([inv for inv in split.invariants if inv.term == terms[2]]) > 2
    from defuqumat.system.symmetry import Symmetries
    foreign = Symmetries(rotations=(((1, 0, 0), (0, 1, 0), (0, 0, 1)),),
                         translations=((0.5, 0.5, 0.5),))
    with pytest.raises(ValueError, match="not an operation of the OrbitalBasis"):
        MappingModel(system.cell, system.structure, [2, 3], terms, basis=basis,
                     doublet=doublet, symmetries=foreign)


def test_suggest_states_with_ising_choices_existing_states_and_one_axis():
    system, _ = _diamond_cluster()
    bond = (0, 1, (0, 0, 0))
    terms = [BondTerm(bond, 1), BondTerm(bond, 0, (1, 1)), BondTerm(bond, 1, (1, 1))]
    with pytest.warns(UserWarning, match="both labels|invariant under every"):
        model = MappingModel(system.cell, system.structure, [0, 1], terms, ising=True)
    existing = [SupercellState.collinear(np.eye(3), [[1, 1]], orbitals=[[1, 1]])]
    suggestion = suggest_states(model, max_cells=2, axes=(2,), orbital_choices=(1, -1),
                                existing=existing)
    assert all(s.supercell[0, 0] == 1 and s.supercell[1, 1] == 1 for s in suggestion.states)
    assert not suggestion.unreachable
    rows = model.design(existing + list(suggestion.states))
    assert np.linalg.matrix_rank(rows) == len(model.names)
    assert len(suggestion.states) == len(model.names) - 1     # existing has rank one
    fixed = suggest_states(model, max_cells=1, orbitals=[1, -1])
    assert fixed.unreachable                            # one orbital pattern cannot fix h


def test_the_refusals_of_the_model():
    system, _ = _diamond_cluster()
    cell, structure = system.cell, system.structure
    bond = (0, 1, (0, 0, 0))
    with pytest.raises(ValueError, match="constant"):
        MappingModel(cell, structure, [0, 1], [BondTerm(bond, 0, (0, 0))])
    with pytest.raises(ValueError, match="no orbital labels"):
        MappingModel(cell, structure, [0, 1], [BondTerm(bond, 0, (1, 1))])
    with pytest.raises(ValueError, match="need the OrbitalBasis"):
        MappingModel(cell, structure, [0, 1], [BondTerm(bond, 0, (1, 1))],
                     ising={0: (0.0, 1.0), 1: (0.0, 1.0)})
    with pytest.raises(ValueError, match="sigma\\^2"):
        MappingModel(cell, structure, [0, 1], [BondTerm(bond, 0, (2, 0))], ising=True)
    with pytest.raises(ValueError, match="not magnetic"):
        MappingModel(cell, structure, [0], [BondTerm((0, 0, (1, 0, 0)), 1)])



# ----------------------------------------------------------------------------
# after the second read: the guard on residues, the cell "four", the errors


def test_a_column_that_symmetry_cancels_to_round_off_is_named_zero():
    """FeO, eight collinear states of the primitive cell with one angle per iron:
    (e.e) tau on the nearest bonds sums to (e.e) sum_k cos(theta + 2 pi k/3) = 0,
    to round-off. The fit is refused and both columns are named, where a test for
    exact zero fitted them with errors of 1e9 Ry."""
    system = _system(FEO)
    basis = OrbitalBasis.build(system, {2: 2, 3: 2}, {2: CUBIC, 3: CUBIC})
    nn = (2, 3, (-1, 0, 0))
    terms = [BondTerm(nn, 1), BondTerm(nn, 1, (1, 0)), BondTerm(nn, 1, (0, 1))]
    model = MappingModel(system.cell, system.structure, [2, 3], terms, basis=basis,
                         doublet=basis.doublets(2)[0])
    rng = np.random.default_rng(4)
    states = []
    for signs in ((1, 1), (1, -1)):
        for _ in range(4):
            states.append(SupercellState.collinear(
                np.eye(3), [signs], orbitals=[rng.uniform(0, 2 * np.pi, 2)],
                energy=-5.0 - 0.024 * signs[0] * signs[1] + 1e-6 * rng.normal()))
    norms = np.linalg.norm(model.design(states), axis=0)
    assert norms[2:].max() < 1e-14 and norms[2:].min() > 0          # residues, not zeros
    with pytest.raises(MappingRankError) as error:
        energy_mapping(states, model=model)
    message = str(error.value)
    for name in model.names[2:]:
        assert f"[{name}] is zero on every state" in message
    assert "[2-3 R=(-1,0,0): (e_i.e_j)]" not in message.replace(model.names[2], "")


def test_the_named_relation_is_the_same_on_every_draw():
    """tau_i tau_j on the in-plane Fe1-Fe1 bond, on flat spirals: cos cos is -3/2 on
    every state and cos sin cancels to round-off. Three draws of ten spirals name
    the same two relations."""
    system = _system(FEO)
    basis = OrbitalBasis.build(system, {2: 2, 3: 2}, {2: CUBIC, 3: CUBIC})
    model = MappingModel(system.cell, system.structure, [2, 3],
                         [BondTerm((2, 2, (1, -1, 0)), 0, (1, 1))], basis=basis,
                         doublet=basis.doublets(2)[0])
    rng = np.random.default_rng(4)
    messages = set()
    for _ in range(3):
        states = [SpiralState(rng.uniform(-0.5, 0.5, 3), rng.uniform(0, 6, 2),
                              orbitals=rng.uniform(0, 6, 2), energy=rng.normal())
                  for _ in range(10)]
        with pytest.raises(MappingRankError) as error:
            energy_mapping(states, model=model)
        messages.add(str(error.value))
    assert messages == {
        "the states do not separate these terms: on every state "
        "[2-2 R=(1,-1,0): cos(th_i) sin(th_j)] is zero on every state; "
        "+1 [offset] +0.6667 [2-2 R=(1,-1,0): cos(th_i) cos(th_j)] = 0"}


FOUR = """&control
 calculation = 'scf'
/
&system
 ibrav = 1, celldm(1) = 10.0, nat = 4, ntyp = 1, ecutwfc = 20,
 occupations = 'smearing', degauss = 0.02
/
&electrons
/
ATOMIC_SPECIES
 Fe 55.8 Fe.upf
ATOMIC_POSITIONS {crystal}
 Fe  0.21  0.21  0.21
 Fe  0.21 -0.21 -0.21
 Fe -0.21  0.21 -0.21
 Fe -0.21 -0.21  0.21
K_POINTS automatic
 2 2 2 0 0 0
"""


def _four():
    """The cell "four": four sites on four <111> axes, 24 operations, 3-cycles."""
    import warnings

    from defuqumat.paw.symmetry import harmonic_rotations

    system = _system(FOUR)
    rng = np.random.default_rng(31)
    reference = {}
    for a in range(4):
        x = rng.normal(size=(5, 5))
        reference[a] = x + x.T
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # the average of a random X
        basis = OrbitalBasis.build(system, {a: 2 for a in range(4)}, reference)
    group = system.symmetry_group(parent=True)
    d = np.asarray(harmonic_rotations(system.cell, group, 2)[2])
    return system, basis, basis.doublets(0)[0], group, d


def _move(system, basis, doublet, group, d, s, supercell, moments, thetas):
    """The state g X on a diagonal supercell, with D alone: the site (T, i) goes to
    (T M + shift, g(i)), the orbital B_i (cos th/2, sin th/2) to D psi, read with
    B of the image. No transform_tau, no O_g."""
    rotation = np.array(group.rotations[s])
    translation = np.array(group.translations[s])
    positions = np.asarray(system.structure.positions_crystal(system.cell))
    cells = supercell_cells(supercell)
    lookup = {tuple(c): n for n, c in enumerate(cells)}
    size = np.diag(supercell)
    new_m, new_t = np.zeros_like(moments), np.zeros_like(thetas)
    for i in range(4):
        diff = (positions[i] @ rotation + translation)[None, :] - positions
        a = int(np.flatnonzero(np.all(np.abs(diff - np.rint(diff)) < 1e-5, axis=1))[0])
        shift = np.rint(diff[a]).astype(int)
        b_i, b_a = basis.doublet_vectors(i, doublet), basis.doublet_vectors(a, doublet)
        for c, cell in enumerate(cells):
            n = lookup[tuple(int(x) for x in (cell @ rotation + shift) % size)]
            new_m[n, a] = moments[c, i]
            psi = b_i @ [np.cos(thetas[c, i] / 2), np.sin(thetas[c, i] / 2)]
            coefficients = b_a.T @ (d[s] @ psi)
            assert abs(np.linalg.norm(coefficients) - 1) < 1e-10
            new_t[n, a] = 2 * np.arctan2(coefficients[1], coefficients[0])
    return new_m, new_t


def _invariance(system, basis, doublet, group, d, terms, rng):
    model = MappingModel(system.cell, system.structure, [0, 1, 2, 3], terms, basis=basis,
                         doublet=doublet)
    supercell = np.diag([3, 3, 3])
    worst = 0.0
    for _ in range(1):
        moments = _random_unit(rng, (27, 4))
        thetas = rng.uniform(0, 2 * np.pi, (27, 4))
        row = model.rows(SupercellState(supercell, moments, orbitals=thetas))[0]
        for s in range(group.nsym):
            m2, t2 = _move(system, basis, doublet, group, d, s, supercell, moments, thetas)
            row2 = model.rows(SupercellState(supercell, m2, orbitals=t2))[0]
            worst = max(worst, float(np.abs(row - row2).max()))
    return worst


def test_every_row_is_invariant_under_the_group_on_the_cell_four(monkeypatch):
    """On "four" the two ends of a bond turn differently and 14 of the 24 atom maps
    are not their own inverse, so the order of (pa, pb) and the direction of the
    pull-back are both seen: each mutation breaks the invariance of a row."""
    system, basis, doublet, group, d = _four()
    assert sum(any(int(basis.mapping[s, int(basis.mapping[s, a])]) != a for a in range(4))
               for s in range(group.nsym)) == 14
    bonds = [(0, 1, (0, 0, 0)), (0, 1, (0, 1, 1)), (0, 0, (1, 0, 0))]
    terms = []
    for bond in bonds:
        terms.append(BondTerm(bond, 1))
        for p in (0, 1):
            terms += [BondTerm(bond, p, o) for o in ((1, 1), (1, 0), (0, 1), (2, 1))]
    terms += [SiteTerm(0, n) for n in (1, 2, 3)]
    rng = np.random.default_rng(8)
    assert _invariance(system, basis, doublet, group, d, terms, rng) < 1e-12
    monkeypatch.setattr(mapping, "_end_pullbacks",
                        lambda pull, i, j: dict(pa=pull.get(j), pb=pull.get(i)))
    assert _invariance(system, basis, doublet, group, d, terms, rng) > 0.1
    monkeypatch.undo()
    monkeypatch.setattr(mapping, "_pullback_matrix", lambda w: w)
    assert _invariance(system, basis, doublet, group, d, terms, rng) > 0.1


def test_one_seed_is_its_group_average_times_the_size_of_its_star():
    """The column of (e_i.e_j) cos(th_i) cos(th_j) on "four" against the average over
    the 24 operations, with D alone, of the seed written through psi:
    cos(th) = psi^T B diag(1, -1) B^T psi. The column is -|star| times the average."""
    system, basis, doublet, group, d = _four()
    bond = (0, 1, (0, 0, 0))
    model = MappingModel(system.cell, system.structure, [0, 1, 2, 3],
                         [BondTerm(bond, 1, (1, 1))], basis=basis, doublet=doublet)
    invariant = model.invariants[0]
    assert invariant.name == "0-1 R=(0,0,0): (e_i.e_j) cos(th_i) cos(th_j)"
    a_mat = {a: basis.doublet_vectors(a, doublet) @ np.diag([1.0, -1.0])
             @ basis.doublet_vectors(a, doublet).T for a in range(4)}
    rng = np.random.default_rng(12)
    supercell = np.diag([3, 3, 3])
    for _ in range(3):
        moments = _random_unit(rng, (27, 4))
        thetas = rng.uniform(0, 2 * np.pi, (27, 4))
        column = model.rows(SupercellState(supercell, moments, orbitals=thetas))[0][1]
        average = 0.0
        for s in range(group.nsym):
            m2, t2 = _move(system, basis, doublet, group, d, s, supercell, moments, thetas)
            values = []
            for c in range(27):
                psi = [basis.doublet_vectors(a, doublet) @ [np.cos(t2[c, a] / 2),
                                                           np.sin(t2[c, a] / 2)]
                       for a in (0, 1)]
                values.append((m2[c, 0] @ m2[c, 1]) * (psi[0] @ a_mat[0] @ psi[0])
                              * (psi[1] @ a_mat[1] @ psi[1]))
            average += np.mean(values) / group.nsym
        assert column == pytest.approx(-len(invariant.bonds) * average, abs=1e-13)


def _diamond_spirals(rng, count, noise=0.0, slopes=False):
    """Spirals of diamond with the energies of J1 = 0.003 and J2 = -0.0011."""
    system, _ = _diamond_cluster()
    terms = [BondTerm((0, 1, (0, 0, 0)), 1), BondTerm((0, 0, (1, 0, 0)), 1)]
    model = MappingModel(system.cell, system.structure, [0, 1], terms)
    truth = np.array([-1.5, 0.003, -0.0011])
    states = []
    for _ in range(count):
        q, phases = rng.uniform(-0.5, 0.5, 3), np.array([0.0, rng.uniform(0, 6)])
        row, slope = model.rows(SpiralState(q, phases))
        states.append(SpiralState(q, phases, energy=row @ truth + noise * rng.normal(),
                                  slopes=slope @ truth if slopes else None))
    return model, truth, states


def test_the_errors_against_the_closed_form_and_the_scatter_of_draws():
    sigma = 1e-4
    rng = np.random.default_rng(41)
    model, truth, states = _diamond_spirals(rng, 8)
    a = model.design(states)
    closed = sigma * np.sqrt(np.diag(np.linalg.inv(a.T @ a)))
    draws, estimated = [], []
    for _ in range(300):
        noisy = [SpiralState(s.q, s.phases, energy=s.energy + sigma * rng.normal())
                 for s in states]
        stated = energy_mapping(noisy, model=model, energy_sigma=sigma)
        assert np.allclose(stated.errors, closed, rtol=1e-12)
        free = energy_mapping(noisy, model=model)
        draws.append(free.parameters)
        estimated.append(free.errors**2)
    scatter = np.std(draws, axis=0)
    assert np.allclose(scatter, closed, rtol=0.15)
    assert np.allclose(np.sqrt(np.mean(estimated, axis=0)), closed, rtol=0.15)


def test_the_slopes_in_the_leave_one_out_and_their_weight():
    rng = np.random.default_rng(43)
    model, truth, states = _diamond_spirals(rng, 3, slopes=True)
    noisy = states[2].slopes + np.array([3e-4, -2e-4, 1e-4])
    states[2] = SpiralState(states[2].q, states[2].phases, energy=states[2].energy,
                            slopes=noisy)
    sigma_e, sigma_s = 1e-3, 1e-2
    fit = energy_mapping(states, model=model, energy_sigma=sigma_e, slope_sigma=sigma_s)
    rows, targets, owner = [], [], []
    for n, s in enumerate(states):
        row, slope = model.rows(s)
        rows.append(row / sigma_e)
        targets.append(s.energy / sigma_e)
        owner.append(n)
        for c in range(3):
            rows.append(slope[c] / sigma_s)
            targets.append(s.slopes[c] / sigma_s)
            owner.append(n)
    rows, targets, owner = np.array(rows), np.array(targets), np.array(owner)
    solution, *_ = np.linalg.lstsq(rows, targets, rcond=None)
    assert np.allclose(fit.parameters, solution, atol=1e-14)
    for n in range(3):
        keep = owner != n
        refit, *_ = np.linalg.lstsq(rows[keep], targets[keep], rcond=None)
        assert fit.loo[n] == pytest.approx(model.rows(states[n])[0] @ refit, abs=1e-14)
    # The loo of state 0 sees the noisy slopes of state 2; without them it is exact.
    assert abs(fit.loo_errors[0]) > 1e-7
    with pytest.raises(ValueError, match="needs energy_sigma"):
        energy_mapping(states, model=model, slope_sigma=sigma_s)


def test_a_stated_set_that_is_not_a_group_is_refused():
    """FeO: the identity and one threefold rotation without its inverse."""
    from defuqumat.system.symmetry import subgroup

    system = _system(FEO)
    group = system.symmetry_group()
    at = np.asarray(system.cell.at)
    turn = next(s for s, r in enumerate(group.rotation_array())
                if np.linalg.det(r) > 0
                and round(_proper_angle(at.T @ r.T @ np.linalg.inv(at.T))) == 120)
    identity = next(s for s, r in enumerate(group.rotation_array())
                    if np.array_equal(r, np.eye(3, dtype=int)))
    half = subgroup(group, [identity, turn])
    bond = (2, 2, (1, -1, 0))
    with pytest.raises(ValueError, match="not a group"):
        MappingModel(system.cell, system.structure, [2, 3], [BondTerm(bond, 1)],
                     symmetries=half)
    basis = OrbitalBasis.build(system, {2: 2, 3: 2}, {2: CUBIC, 3: CUBIC})
    with pytest.raises(ValueError, match="not a group"):
        MappingModel(system.cell, system.structure, [2, 3], [BondTerm(bond, 1)],
                     symmetries=half, basis=basis, doublet=basis.doublets(2)[0])
