"""P207 probe 4: H_E inside S^(-1/2) H S^(-1/2) on an ultrasoft or PAW dataset, nspin = 1. No SCF.

Usage: probe_augmented.py <worktree> <us|paw>

The cell of ``tests/unit/test_berryfield.py:_augmented_calculation``: one Si atom in a
10 bohr cube, 12 Ry, one string of three points along z, efield = 0.002, the
starting density (and the starting becsum for PAW). The frozen states are the two lowest
generalised eigenvectors of (H, S) at each k, S-orthonormal; the term is
``berry_field.term(states, 0, calculation)``, which holds ``S u`` (``h_epsi_her_apply``'s
``evct``), and it is attached to the raw Hamiltonian before ``symmetrized``.

  W  which wrapper ``symmetrized(fold=True)`` builds with the term attached;
  A  exact moments of the wrapper against eigh(H + H_E, S) from matrix(ik), overlap_matrix(ik);
  C  arms: the wrapper built from H before the term is attached (H_E dropped), the fold
     forced on with the term attached (``_foldable`` patched to True), and twice the field;
  E  run_kpm_dos (exact) and run_kpm_pdos with fixed_density_hamiltonians patched to attach
     the term, against the dense generalised problem (the PDOS reference |<chi|x_n>|^2,
     chi = atomic_orbitals, x_n S-normalised, as P204 states it).
"""
import dataclasses
import sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__file__))
import common  # noqa: E402

root = common.setup(sys.argv[1])
kind = sys.argv[2]

import jax.numpy as jnp  # noqa: E402

import defuqumat.kpm.dos as kdos  # noqa: E402
import defuqumat.kpm.overlap as kov  # noqa: E402
import defuqumat.workflows.nscf as nscf  # noqa: E402
from defuqumat.kpm.bounds import spectral_interval  # noqa: E402
from defuqumat.kpm.traces import run_kpm_pdos  # noqa: E402
from defuqumat.projwfc.projections import atomic_orbitals  # noqa: E402

DATASET = {"us": "Si.pbe-n-rrkjus_psl.0.1.UPF", "paw": "Si.pbe-n-kjpaw_psl.0.1.UPF"}[kind]
TEXT = f"""
 &control
    calculation='scf', lelfield=.true., gdir=3, nppstr=3, nberrycyc=2
 /
 &system
    ibrav=1, celldm(1)=10.0, nat=1, ntyp=1, ecutwfc=12, nbnd=6
 /
 &electrons
    efield=0.002
 /
ATOMIC_SPECIES
Si 28.0 {DATASET}
ATOMIC_POSITIONS bohr
Si 0.3 -0.2 0.7
K_POINTS crystal
3
0.0 0.0 0.0 1
0.0 0.0 0.3333333333333333 1
0.0 0.0 0.6666666666666666 1
"""
calc, system, pseudos = common.calculation_of(root, TEXT)
field = calc.berry_field
nk = system.kpoints.nk
weights = np.asarray(system.kpoints.weights)
density = calc.starting_density()
becsum = calc.starting_becsum() if calc.is_paw else ()
(h,) = nscf.fixed_density_hamiltonians(calc, density, becsum=becsum)
print(common.stamp(), kind, "nk", nk, "npwx", h.npwx, "nkb", h.projectors.nkb, "nocc",
      field.occupied(), "augmented", field.augmented, "fact", field.fact, flush=True)
blocks0 = common.dense_blocks(h, nk, overlap=True)
u0, e0 = common.dense_states(blocks0, 6, h.ndim)
print(common.stamp(), "lowest generalised levels k=0:", np.round(e0[0], 5).tolist(), flush=True)
term = field.term(jnp.asarray(u0), 0, calc)
hb = common.attach(h, term)
blocks_b = common.dense_blocks(hb, nk, overlap=True)

# --- W, A ----------------------------------------------------------------------------
(wrapped,) = kov.symmetrized((hb,), fold=True)
print(common.stamp(), "W symmetrized(fold=True) with the term:", type(wrapped).__name__,
      "is_folded", wrapped.is_folded, "| without the term:",
      kov.symmetrized((h,), fold=True)[0].is_folded, flush=True)
centre, half, _ = spectral_interval((wrapped,), k_batch=None)
half = 1.05 * half
N = 40
route = kdos.kpm_moments((wrapped,), weights, centre, half, N, trace="exact", k_batch=None)[0, 0]
ref = common.dense_dos_moments(blocks_b, weights, centre, half, N)
ref0 = common.dense_dos_moments(blocks0, weights, centre, half, N)
(dropped,) = kov.symmetrized((h,), fold=True)
arm_dropped = kdos.kpm_moments((dropped,), weights, centre, half, N, trace="exact",
                               k_batch=None)[0, 0]
original_foldable = kov._foldable
kov._foldable = lambda hamiltonian: True
(forced,) = kov.symmetrized((hb,), fold=True)
kov._foldable = original_foldable
print(common.stamp(), "C forced fold is_folded", forced.is_folded, flush=True)
arm_forced = kdos.kpm_moments((forced,), weights, centre, half, N, trace="exact",
                              k_batch=None)[0, 0]
field2 = dataclasses.replace(field, efield=2.0 * field.efield)
blocks_2 = common.dense_blocks(common.attach(h, field2.term(jnp.asarray(u0), 0, calc)), nk,
                               overlap=True)
ref2 = common.dense_dos_moments(blocks_2, weights, centre, half, N)
common.report("A exact moments of S^-1/2 (H + H_E) S^-1/2 vs eigh(H + H_E, S)", route, ref,
              arms=[("wrapper built before the term", arm_dropped),
                    ("fold forced with the term", arm_forced),
                    ("dense H_E dropped", ref0)])
a1, a2 = np.abs(ref0 - ref).max(), np.abs(ref0 - ref2).max()
print(common.stamp(), f"C arm at E {a1:.3e}, at 2E {a2:.3e}, ratio {a2 / a1:.3f}", flush=True)
shift = max(np.abs(common.eig(b[0], b[1])[0][:field.occupied()]
                   - common.eig(b0[0], b0[1])[0][:field.occupied()]).max()
            for b, b0 in zip(blocks_b, blocks0))
print(common.stamp(), f"C occupied levels H + H_E vs H: {shift:.3e} Ry", flush=True)

# --- E: the entry points, patched ------------------------------------------------------
original = nscf.fixed_density_hamiltonians


def with_term(calculation, density, **kw):
    return tuple(common.attach(x, term) for x in original(calculation, density, **kw))


nscf.fixed_density_hamiltonians = with_term
dos = kdos.run_kpm_dos(system, pseudos, density, calculation=calc, trace="exact", n_moments=N,
                       control_variate=False, becsum=becsum)
common.report("E run_kpm_dos exact, patched",
              dos.samples[0, 0], common.dense_dos_moments(blocks_b, weights, dos.centre,
                                                          dos.half_width, N),
              arms=[("H_E dropped", common.dense_dos_moments(blocks0, weights, dos.centre,
                                                               dos.half_width, N))])
try:
    pdos = run_kpm_pdos(system, pseudos, density, calculation=calc, n_moments=N, becsum=becsum)
    chi = np.asarray(atomic_orbitals(calc))
    refs = []
    for blocks in (blocks_b, blocks0):
        out = np.zeros(pdos.moments.shape[1:])
        for ik in range(nk):
            m, s, live = blocks[ik]
            w, x = common.eig(m, s)
            proj = np.abs(chi[ik][live].conj().T @ x) ** 2
            out += weights[ik] * proj @ common.chebyshev(w, pdos.centre, pdos.half_width, N)
        refs.append(out)
    common.report("E run_kpm_pdos, patched", pdos.moments[0], refs[0],
                  arms=[("H_E dropped", refs[1])])
except Exception as error:  # noqa: BLE001
    print(common.stamp(), "E run_kpm_pdos raised", type(error).__name__, str(error)[:300])
nscf.fixed_density_hamiltonians = original
print(common.stamp(), "done", flush=True)
