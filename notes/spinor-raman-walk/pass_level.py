"""The two spinor passes of the walked displacement response, on random bands.

What a fast test of the plan (``plans/spinor-raman-walk.md``) can assert with no
SCF and no response: the two passes of ``chunked_phonon.py`` that contract the
collinear ``qq`` today, in their spinor form, against the whole-k code that is
measured (I3, P202).

* **S'**: the ``mixed`` pass of the prototype (``probe.prototype``) on each
  chunk, against ``phonon.overlap_derivatives`` on the whole k-set.
* **the frozen energy of ``pull_us``**: ``kinetic + nonlocal - Tr[Lambda (S - 1)]``
  summed over chunks (``response/chunked.py:706-719``, the expression the plan
  hoists), against the same three terms of ``forces.energy.energy_at`` with
  ``spinors=True`` on the whole k-set, for a random Hermitian ``Lambda``.

Each with the wrong rules as controls: ``1 x qq`` for ``qq_so``, and the spin
pair transposed.

Usage: pass_level.py <case> [--k=2] [--ecut=12 --ecutrho=48] [--noncolin] [--kb=3]
"""
from __future__ import annotations

import importlib
import re
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe import flag, prototype  # noqa: E402


def main():
    case, flags = sys.argv[1], sys.argv[2:]
    import defuqumat

    print("defuqumat from", defuqumat.__file__, flush=True)
    import jax
    import jax.numpy as jnp

    from defuqumat.batching import k_chunks
    from defuqumat.forces.chunked import _rows_of, row_leaves
    from defuqumat.forces.energy import (
        FrozenState, _kinetic_energy, _spinor_constraint_energy,
        _spinor_projector_energies, energy_at, hoisted,
    )
    from defuqumat.io.pwin import read_pw_input
    from defuqumat.pseudo import read_upf
    from defuqumat.scf import Calculation
    from defuqumat.system import build_system

    ph = importlib.import_module("defuqumat.response.phonon")
    cp = importlib.import_module("defuqumat.response.chunked_phonon")

    root = Path(defuqumat.__file__).resolve().parents[1]
    text = (root / "tests/data/qe" / f"{case}.in").read_text()
    n = flag(flags, "k", "2")
    text = re.sub(r"(K_POINTS[^\n]*\n)[^\n]*\n", rf"\g<1> {n} {n} {n} 0 0 0\n", text)
    with tempfile.NamedTemporaryFile("w", suffix=".in", delete=False) as handle:
        handle.write(text)
    parsed = read_pw_input(handle.name)
    namelist = parsed.namelists["system"]
    namelist.update({"nosym": True, "noinv": True})
    if flag(flags, "noncolin"):
        namelist["noncolin"] = True
    if flag(flags, "ecut"):
        namelist["ecutwfc"] = float(flag(flags, "ecut"))
        namelist.pop("ecutrho", None)
    if flag(flags, "ecutrho"):
        namelist["ecutrho"] = float(flag(flags, "ecutrho"))
    system = build_system(parsed)
    pseudos = tuple(read_upf(root / "tests/data/pseudo" / s.pseudo_file)
                    for s in system.structure.species)
    kb = int(flag(flags, "kb", "3"))
    start = time.time()
    calculation = Calculation(system, pseudos, memory_mode="memory", k_batch=kb)
    assert calculation.noncolin and calculation.is_ultrasoft
    nk = system.kpoints.nk
    npwx = calculation.kinetic.shape[-1]
    nbnd = 4
    rng = np.random.default_rng(20261201)
    mask = np.asarray(calculation.basis.planewaves.mask)
    mask = np.concatenate([mask, mask], axis=-1)[None, :, None, :]
    psi = (rng.normal(size=(1, nk, nbnd, 2 * npwx))
           + 1j * rng.normal(size=(1, nk, nbnd, 2 * npwx))) * mask
    psi = psi / np.linalg.norm(psi, axis=-1, keepdims=True)
    weights = rng.uniform(0.5, 1.0, size=(1, nk, nbnd)) / nk
    eigenvalues = rng.normal(size=(1, nk, nbnd))
    raw = (rng.normal(size=(1, nk, nbnd, nbnd))
           + 1j * rng.normal(size=(1, nk, nbnd, nbnd)))
    lambdas = raw + np.conj(np.swapaxes(raw, -1, -2))
    positions = jnp.asarray(system.structure.positions)
    print(f"{case}: nk = {nk}, npwx = {npwx}, nkb = {calculation.qq_so.shape[-1]}, "
          f"lspinorb = {bool(getattr(system, 'lspinorb', False))}, chunk = {kb}, "
          f"setup {time.time() - start:.1f} s", flush=True)
    qq_so = np.asarray(calculation.qq_so)
    offdiag = np.abs(qq_so[0, 1]).max() / np.abs(qq_so).max()
    print(f"  qq_so: spin off-diagonal block / largest element = {offdiag:.3e}")

    # -- S' ---------------------------------------------------------------
    start = time.time()
    solver = types.SimpleNamespace(psi=jnp.asarray(psi), occupied_counts=(nbnd,),
                                   smearing=None)
    whole = ph.overlap_derivatives(calculation, solver, positions)
    print(f"  whole-k S' for {whole.shape} modes in {time.time() - start:.1f} s",
          flush=True)
    chunks = list(k_chunks(nk, kb))
    print(f"  chunks: {[(rows.tolist(), live) for rows, live in chunks]}")
    big = hoisted(calculation)
    key = (nbnd, (nbnd,), None)
    for mutant in (None, "mixed-scalar", "mixed-transpose"):
        prototype(cp, mutant)
        calculation.__dict__.pop("_streamed_response", None)
        start = time.time()
        passes = cp._phonon_passes(calculation, key)
        worst, scale = 0.0, 0.0
        for atom, cart in ((0, 0), (1, 2)):
            tangent = np.zeros(positions.shape)
            tangent[atom, cart] = 1.0
            tangent = jnp.asarray(tangent, dtype=positions.dtype)
            reference = np.asarray(whole[atom, cart])
            for rows, live in chunks:
                chunk_weights = np.array(weights[:, rows])
                chunk_weights[:, live:] = 0.0
                overlap, _, _ = passes["mixed"](
                    big, row_leaves(calculation, rows), positions, tangent,
                    _rows_of(psi, rows), jnp.asarray(chunk_weights))
                diff = np.abs(np.asarray(overlap)[:, :live]
                              - reference[:, rows[:live]]).max()
                worst = max(worst, float(diff))
                scale = max(scale, float(np.abs(reference).max()))
        print(f"  S' walked ({mutant or 'spinor form'}) against whole-k: "
              f"{worst:.3e} on {scale:.3e}, relative {worst / scale:.3e} "
              f"({time.time() - start:.1f} s)", flush=True)

    # -- the frozen energy of pull_us -------------------------------------
    start = time.time()
    state = FrozenState(wavefunctions=jnp.asarray(psi), weights=jnp.asarray(weights),
                        eigenvalues=jnp.asarray(eigenvalues))
    terms = energy_at(calculation, state, terms=True,
                      multipliers=jnp.asarray(lambdas), spinors=True)
    reference = float(terms["kinetic"] + terms["nonlocal"] + terms["constraint"])
    print(f"  whole-k kinetic + nonlocal + constraint = {reference:.12f} "
          f"(kinetic {float(terms['kinetic']):.6f}, nonlocal "
          f"{float(terms['nonlocal']):.6f}, constraint "
          f"{float(terms['constraint']):.6f}) in {time.time() - start:.1f} s",
          flush=True)

    def scalar(moved):
        qq = jnp.asarray(moved.projectors.qq)
        return jnp.eye(2, dtype=qq.dtype)[:, :, None, None] * qq[None, None]

    def separable(moved, states, w, eps, lam, rule):
        """``response/chunked.py:706-713`` with the rule under test."""
        rows_ = jnp.arange(states.shape[1])
        vkb = moved.projectors_at(rows_)
        dvan, qq = jnp.asarray(moved.dvan_so), jnp.asarray(moved.qq_so)
        if rule == "sep-scalar":
            qq = scalar(moved).astype(qq.dtype)
        elif rule == "sep-transpose":
            dvan, qq = jnp.swapaxes(dvan, 0, 1), jnp.swapaxes(qq, 0, 1)
        elif rule == "qq-transpose":
            qq = jnp.swapaxes(qq, 0, 1)
        elif rule == "dvan-transpose":
            dvan = jnp.swapaxes(dvan, 0, 1)
        kinetic = _kinetic_energy(states, moved.state_kinetic[rows_], w)
        nonlocal_, _ = _spinor_projector_energies(states, vkb, dvan, qq, w, eps)
        norm = _spinor_constraint_energy(states, vkb, qq, lam)
        return kinetic + nonlocal_ - norm

    for rule in (None, "sep-scalar", "sep-transpose", "qq-transpose",
                 "dvan-transpose"):
        total = 0.0
        for rows, live in chunks:
            sub = calculation.at_rows(rows)
            chunk_weights = np.array(weights[:, rows])
            chunk_weights[:, live:] = 0.0
            chunk_lambdas = np.array(lambdas[:, rows])
            chunk_lambdas[:, live:] = 0.0
            total += float(separable(
                sub, _rows_of(psi, rows), jnp.asarray(chunk_weights),
                jnp.asarray(eigenvalues[:, rows]), jnp.asarray(chunk_lambdas), rule))
        print(f"  frozen energy over chunks ({rule or 'spinor form'}) against "
              f"whole-k: {abs(total - reference):.3e} on {abs(reference):.3e}, "
              f"relative {abs(total - reference) / abs(reference):.3e}", flush=True)
    print(f"  total {time.time() - start:.1f} s for the energy part")
    jax.clear_caches()


if __name__ == "__main__":
    main()
