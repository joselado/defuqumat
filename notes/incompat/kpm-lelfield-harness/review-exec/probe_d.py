"""Review probe D (P207, second read): three routes the fast tests do not walk.

Usage: probe_d.py <worktree>

1. ``run_kpm_dos(spin_resolved=True)`` on a spinor whose two strings have unequal weights:
   which error, and before any Hamiltonian.
2. The k walk in chunks that do not divide nk: h2c (nk = 4) with ``k_batch = 3`` and
   ``k_batch = 1`` against the hand-built reference, exact DOS and PDOS moments.
3. ``Calculation.at_spiral_q`` under a field: the copy keeps ``berry_field``, whose Miller
   gathers were built on the spheres of the old q, and ``kcrystal`` does not change. The
   gathers of the kept setup against a fresh ``BerryFieldSetup.build`` on the moved
   calculation, and the two terms on the moved calculation's dense states.
"""
import sys
import time
import types
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
sys.path.insert(0, str(HERE))
import defuqumat  # noqa: E402

print("defuqumat from", defuqumat.__file__, flush=True)
assert str(root) in defuqumat.__file__

import jax.numpy as jnp  # noqa: E402

import fast_head as fast  # noqa: E402

fast.ROOT = root / "tests"
fast.PSEUDO = fast.ROOT / "data" / "pseudo"
fast.QE = fast.ROOT / "data" / "qe"

import defuqumat.workflows.nscf as nscf  # noqa: E402
from defuqumat.io.pwin import parse_pw_input  # noqa: E402
from defuqumat.kpm.dos import require_field_states, run_kpm_dos  # noqa: E402
from defuqumat.kpm.traces import run_kpm_pdos  # noqa: E402
from defuqumat.projwfc.projections import atomic_orbitals  # noqa: E402
from defuqumat.pseudo import read_upf  # noqa: E402
from defuqumat.scf.berryfield import BerryFieldSetup  # noqa: E402
from defuqumat.scf.driver import Calculation  # noqa: E402
from defuqumat.system.builder import build_system  # noqa: E402
from defuqumat.workflows.nscf import fixed_density_hamiltonians  # noqa: E402

T0 = time.time()


def stamp():
    return f"[t={time.time() - T0:.0f}s]"


def build(text, **options):
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(fast.PSEUDO / s.pseudo_file) for s in system.structure.species)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Calculation(system, pseudos, **options)


def stand_in_of(calc, hs, nb=4):
    nk = calc.system.kpoints.nk
    states = np.zeros((len(hs), nk, nb, hs[0].ndim), complex)
    for s, h in enumerate(hs):
        for ik in range(nk):
            states[s, ik] = fast._dense(calc, h, ik)[1][:, :nb].T
    return types.SimpleNamespace(wavefunctions=jnp.asarray(states))


# 1. the spin trace on strings of unequal weights
swaps = fast.CELLS["h2c-nc"] + ((fast.ONE_STRING, fast.TWO_STRINGS.format(w=2)),)
calc = build(fast._text(swaps))
density = calc.starting_density()
hs = fixed_density_hamiltonians(calc, density)
stand_in = stand_in_of(calc, hs)
original = nscf.fixed_density_hamiltonians
built = []
nscf.fixed_density_hamiltonians = lambda *a, **k: built.append(1) or original(*a, **k)
try:
    run_kpm_dos(calc.system, calc.pseudos, density, calculation=calc, result=stand_in,
                spin_resolved=True, trace="exact", n_moments=8, control_variate=False,
                fermi_energy=0.0)
    outcome = "RAN, no error"
except Exception as error:  # noqa: BLE001
    outcome = f"{type(error).__name__}: {str(error)[:110]}"
print(stamp(), f"1. spin_resolved on two strings of weights 1 and 2: {outcome}; Hamiltonians "
      f"built before it: {len(built)}", flush=True)
nscf.fixed_density_hamiltonians = original

# 2. the k walk in chunks
text = fast._text()
for k_batch in (1, 3, None):
    calc = build(text, k_batch=k_batch)
    density = calc.starting_density()
    (h,) = fixed_density_hamiltonians(calc, density)
    stand_in = stand_in_of(calc, (h,))
    terms = fast._hand_terms(calc, stand_in)
    dos = fast._exact_dos(calc, density, stand_in)
    reference = fast._dos_moments(calc, h, terms, dos.centre, dos.half_width)
    dropped = fast._dos_moments(calc, h, None, dos.centre, dos.half_width)
    pdos = run_kpm_pdos(calc.system, calc.pseudos, density, calculation=calc, result=stand_in,
                        n_moments=fast.N, fermi_energy=0.0)
    orbitals = np.asarray(atomic_orbitals(calc, "ortho-atomic"))
    p_ref = fast._projected_moments(calc, h, terms, orbitals, pdos.centre, pdos.half_width)[0]
    p_drop = fast._projected_moments(calc, h, None, orbitals, pdos.centre, pdos.half_width)[0]
    print(stamp(), f"2. h2c, k_batch = {k_batch} (the calculation's {calc.k_batch!r}): exact DOS "
          f"{fast._gap(dos.samples[0, 0], reference):.3e} (dropped "
          f"{fast._gap(dropped, reference):.3e}); PDOS {fast._gap(pdos.moments[0], p_ref):.3e} "
          f"(dropped {fast._gap(p_drop, p_ref):.3e})", flush=True)

# 3. at_spiral_q under a field
text = (fast.QE / "h2-chain-spiral-cone.in").read_text()
for old, new in (("calculation = 'scf'", "calculation = 'scf'\n    lelfield = .true."),
                 ("mixing_beta = 0.3", "mixing_beta = 0.3\n    efield_cart(3) = 0.01"),
                 ("occupations = 'smearing', smearing = 'gaussian', degauss = 0.10",
                  "occupations = 'fixed'"), ("    nbnd = 8\n", "")):
    assert old in text, old
    text = text.replace(old, new)
calc = build(text)
q_old = np.asarray(calc.system.spiral_q, dtype=float)
for q_new in ([0.0, 0.0, 0.10], [0.0, 0.0, 0.37]):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        moved = calc.at_spiral_q(np.asarray(q_new))
        fresh = BerryFieldSetup.build(moved, moved.system.berry_field)
    kept = moved.berry_field
    same_object = kept is calc.berry_field
    shapes = (tuple(kept.plus_gather.shape), tuple(fresh.plus_gather.shape))
    line = (f"3. at_spiral_q {q_old.tolist()} -> {q_new}: the copy keeps the setup "
            f"({same_object}), kcrystal equal "
            f"{bool(np.abs(kept.kcrystal - fresh.kcrystal).max() < 1e-12)}, gather shapes "
            f"kept {shapes[0]} fresh {shapes[1]}")
    if shapes[0] == shapes[1]:
        found = np.asarray(fresh.plus_found) | np.asarray(kept.plus_found)
        differ = int(((np.asarray(kept.plus_gather) != np.asarray(fresh.plus_gather))
                      & found).sum()
                     + (np.asarray(kept.plus_found) != np.asarray(fresh.plus_found)).sum())
        line += f", forward gather entries that differ {differ} of {int(found.sum())}"
        density = moved.starting_density()
        (h,) = fixed_density_hamiltonians(moved, density)
        stand_in = stand_in_of(moved, (h,))
        try:
            require_field_states(moved, stand_in, "dos")
            guard = "passes require_field_states"
        except Exception as error:  # noqa: BLE001
            guard = f"refused: {type(error).__name__}: {str(error)[:60]}"
        t_kept = kept.term(stand_in.wavefunctions, 0, moved)
        t_fresh = fresh.term(stand_in.wavefunctions, 0, moved)
        hand = fast._hand_terms(moved, stand_in)
        nk = moved.system.kpoints.nk
        gap_kept = max(fast._gap(t_kept.matrix(ik), hand[ik]) for ik in range(nk))
        gap_fresh = max(fast._gap(t_fresh.matrix(ik), hand[ik]) for ik in range(nk))
        scale = max(float(np.abs(m).max()) for m in hand)
        line += (f"; {guard}; term of the kept setup against the hand-built term on the moved "
                 f"basis {gap_kept:.3e}, of a fresh setup {gap_fresh:.3e}, of max |H_E| "
                 f"{scale:.3e}")
    print(stamp(), line, flush=True)
print(stamp(), "done", flush=True)
