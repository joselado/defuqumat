"""The k-chunked force and stress of a spin spiral against the single pass.

Run from the worktree root with PYTHONPATH pointing at it:
    PYTHONPATH=$PWD py1.sh notes/incompat/spiral-at-rows-harness/identity.py <cell> [control]

``cell`` is one of CELLS. One SCF of a few iterations gives a frozen state (the
identity is at a frozen state and does not need it converged). The whole route
is the single pass on the device store (``autodiff_forces``/``autodiff_stress``
of a spiral, which ``walks_chunks`` keeps on one tape). The walked route is the
same state as a host store, through ``chunked_gradient`` at chunks of 1, 2 and
3 k-points (3 pads the last chunk with a zero-weight repeat), and through
``compute_forces``/``compute_stress`` at the calculation's own chunk.

``control`` mutates the pairing ``at_rows`` takes, one way at a time:
``up-for-down`` (the up rows for both components), ``swap`` (the down rows
for the up component and the reverse), ``interleaved`` (rows paired as
``r0, nk+r0, r1, nk+r1``, which one-row chunks cannot tell from the right
order), ``wfcU-reversed`` (``wfcU`` taken at the state rows in reverse, a
null by construction: the walk rebuilds ``wfcU`` on the chunk),
``kpoints-up-for-down`` (only ``basis_kpoints`` paired wrongly, which is where
the chunk's rebuilt ``wfcU`` takes its ``k + G``).
"""

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

import defuqumat

print("defuqumat:", defuqumat.__file__, flush=True)

import jax.numpy as jnp  # noqa: E402

from defuqumat.forces import compute_forces  # noqa: E402
from defuqumat.forces.autodiff import autodiff_forces  # noqa: E402
from defuqumat.forces.chunked import chunked_gradient, wants_chunks  # noqa: E402
from defuqumat.forces.energy import FrozenState, state_from_result  # noqa: E402
from defuqumat.io.pwin import parse_pw_input  # noqa: E402
from defuqumat.pseudo import read_upf  # noqa: E402
from defuqumat.scf import Calculation, run_scf  # noqa: E402
from defuqumat.scf import driver  # noqa: E402
from defuqumat.stress import compute_stress  # noqa: E402
from defuqumat.stress.autodiff import autodiff_stress  # noqa: E402
from defuqumat.system import build_system  # noqa: E402

ROOT = Path(defuqumat.__file__).resolve().parents[1]
QE = ROOT / "tests" / "data" / "qe"
PSEUDO = ROOT / "tests" / "data" / "pseudo"

O2 = (QE / "o2-chain-spiral-us.in").read_text()
H2 = (QE / "h2-chain-spiral.in").read_text()


def _o2(dataset, card="", ecutrho=None):
    text = O2.replace("O.pz-rrkjus.UPF", dataset)
    if ecutrho is not None:
        text = text.replace("ecutrho = 200.0", f"ecutrho = {ecutrho}")
    return text + card


CELLS = {
    # norm-conserving oxygen with projectors (HGH), PBE under the spiral default
    "nc": _o2("O.pbe-hgh.UPF", ecutrho=100.0),
    "us": _o2("O.pz-rrkjus.UPF"),
    "us+U": _o2("O.pz-rrkjus.UPF", "HUBBARD {atomic}\nU O-2p 4.0\n"),
    "h2+U": H2 + "HUBBARD {atomic}\nU H-1s 4.0\n",
    # the regime of P187's project: PAW PBE with U in ortho-atomic projectors
    "paw-pbe+U-ortho": _o2("O.pbe-kjpaw.UPF", "HUBBARD {ortho-atomic}\nU O-2p 4.0\n"),
}
# The same at 20/120 Ry, for two pools under one 4 GB cap (the identity between
# one process and two pools does not need the cutoff of the supercell check).
for _name in ("us+U", "paw-pbe+U-ortho"):
    CELLS[_name + "-small"] = CELLS[_name].replace(
        "ecutwfc = 25.0, ecutrho = 200.0", "ecutwfc = 20.0, ecutrho = 120.0")
    assert CELLS[_name + "-small"] != CELLS[_name]


def control(kind):
    """Patch ``at_rows`` so that it pairs the rows wrongly, one way."""
    original_at_rows = driver.Calculation.at_rows
    original_basis_rows = driver.Calculation.basis_rows

    def wrong_basis(self, rows):
        rows = np.asarray(rows)
        nk = self.system.kpoints.nk
        if kind == "up-for-down":
            return np.concatenate([rows, rows])
        if kind == "swap":
            return np.concatenate([nk + rows, rows])
        if kind == "interleaved":
            return np.stack([rows, nk + rows], axis=1).ravel()
        raise ValueError(kind)

    def at_rows(self, rows):
        if kind == "wfcU-reversed":
            # A null by construction for the force and the stress: the walk's
            # at_positions and at_strain rebuild wfcU on the chunk.
            moved = original_at_rows(self, rows)
            if moved.hubbard is not None:
                moved.wfcU = self.wfcU[np.asarray(rows)[::-1]]
            return moved
        if kind == "kcrystal-reversed":
            # ``_kcrystal`` at the state rows in reverse: the k-points at_strain
            # doubles into the chunk's kcart, so this breaks the stress alone.
            moved = original_at_rows(self, rows)
            moved._kcrystal = np.asarray(self._kcrystal)[np.asarray(rows)[::-1]]
            return moved
        if kind == "kpoints-up-for-down":
            # Only basis_kpoints paired wrongly: the k + G at which the chunk
            # rebuilds wfcU in at_positions (its projector core, spheres and
            # |k+G|^2 stay right), so this breaks the Hubbard force alone.
            moved = original_at_rows(self, rows)
            rows = np.asarray(rows)
            moved.basis_kpoints = driver._kpoints_rows(self.basis_kpoints,
                                                       np.concatenate([rows, rows]))
            return moved
        # Only the call inside ``at_rows`` sees the wrong pairing; the
        # sub-calculation's own ``basis_rows`` (``projectors_at``) is restored.
        driver.Calculation.basis_rows = wrong_basis
        try:
            return original_at_rows(self, rows)
        finally:
            driver.Calculation.basis_rows = original_basis_rows

    driver.Calculation.at_rows = at_rows


def main():
    name = sys.argv[1]
    kind = sys.argv[2] if len(sys.argv) > 2 else None
    batches = (1, 2, 3) if kind is None else (1, 2)
    warnings.simplefilter("ignore")
    system = build_system(parse_pw_input(CELLS[name]))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    calculation = Calculation(system, pseudos)
    t0 = time.time()
    result = run_scf(system, pseudos, calculation=calculation, max_iterations=6,
                     conv_thr=1e-9)
    print(f"[{name}] scf {time.time() - t0:.1f} s, E = {float(result.total_energy):.10f}, "
          f"memory_mode = {calculation.memory_mode}, k_batch = {calculation.k_batch}, "
          f"nk = {system.kpoints.nk}, hubbard = {calculation.hubbard is not None}, "
          f"ultrasoft = {calculation.is_ultrasoft}, paw = {calculation.is_paw}",
          flush=True)
    state = state_from_result(result)
    host = FrozenState(wavefunctions=np.asarray(state.wavefunctions),
                       weights=state.weights, eigenvalues=state.eigenvalues,
                       entropy=state.entropy)
    assert not wants_chunks(calculation, state), "the device store keeps the single pass"
    assert wants_chunks(calculation, host), "a host store walks"

    t0 = time.time()
    whole_f = np.asarray(autodiff_forces(calculation, state))
    whole_s = np.asarray(autodiff_stress(calculation, state))
    print(f"[{name}] whole route {time.time() - t0:.1f} s; |F|max = "
          f"{np.abs(whole_f).max():.3e}, min |F_i| = {np.abs(whole_f).min():.3e}, "
          f"|sigma|max = {np.abs(whole_s).max():.3e}, |sigma_xz| = "
          f"{abs(whole_s[0, 2]):.3e}", flush=True)

    if kind is not None:
        control(kind)
    out = {"cell": name, "control": kind, "whole_force": whole_f.tolist(),
           "whole_stress": whole_s.tolist()}
    volume = float(calculation.system.cell.volume)
    positions = calculation.system.structure.positions
    for batch in batches:
        t0 = time.time()
        f = -np.asarray(chunked_gradient(calculation, host, "positions", positions,
                                         k_batch=batch)[1])
        s = -np.asarray(chunked_gradient(calculation, host, "strain", jnp.zeros((3, 3)),
                                         k_batch=batch)[1]) / volume
        df, ds = np.abs(f - whole_f).max(), np.abs(s - whole_s).max()
        out[f"k_batch={batch}"] = (float(df), float(ds))
        import resource
        print(f"[{name}] walked k_batch = {batch}: force - whole {df:.3e}, "
              f"stress - whole {ds:.3e} ({time.time() - t0:.1f} s, peak RSS so far "
              f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB)",
              flush=True)
        # Each chunk size compiles its own passes; the PAW + U cell went past
        # the 4 GB cap at the third size holding all of them.
        import jax
        jax.clear_caches()
    if kind is None:
        # The public doors, at the calculation's own chunk.
        forces = compute_forces(calculation, host)
        stress = compute_stress(calculation, host)
        ref_f = compute_forces(calculation, state)
        ref_s = compute_stress(calculation, state)
        df = np.abs(np.asarray(forces.forces) - np.asarray(ref_f.forces)).max()
        ds = np.abs(np.asarray(stress.tensor) - np.asarray(ref_s.tensor)).max()
        out["doors"] = (float(df), float(ds))
        print(f"[{name}] compute_forces/compute_stress, host against device: "
              f"{df:.3e}, {ds:.3e}", flush=True)
    import resource
    print(f"[{name}] peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
