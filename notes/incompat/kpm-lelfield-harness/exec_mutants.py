"""P207 executor harness: each wiring mutant of plan section 10 must die in a fast test.

Usage: exec_mutants.py <worktree> [stage ...]

For each mutant: one exact string replacement in one source file of the worktree, the
named fast tests of ``tests/unit/test_kpm_lelfield.py`` (or another file) run in a child
pytest, the file restored from its saved text whatever happens. A mutant "dies" when the
child exits nonzero. Run through ``tools/local/py1.sh``, which caps this process and its
children together; the parent imports no JAX.
"""
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
stages = set(sys.argv[2:]) or {"1"}
DOS = "defuqumat/kpm/dos.py"
TRACES = "defuqumat/kpm/traces.py"
COND = "defuqumat/kpm/conductivity.py"
CALC = "defuqumat/calculator.py"
TEST = "tests/unit/test_kpm_lelfield.py"

MUTANTS = [
    # (stage, label, file, old, new, test file, -k expression)
    ("1", "term not attached", DOS,
     "    hamiltonians = with_berry_terms(calculation, hamiltonians, result)\n", "",
     TEST, "facade_traces_the_scf or kpm_dos_carries or projected_and_local_traces_carry"),
    ("1", "channels' terms exchanged", DOS,
     "            term = field.term(store, spin, calculation)",
     "            term = field.term(store, len(hamiltonians) - 1 - spin, calculation)",
     TEST, "each_channel"),
    ("1", "channel 0's states for every channel", DOS,
     "            term = field.term(store, spin, calculation)",
     "            term = field.term(store, 0, calculation)", TEST, "each_channel"),
    ("1", "the other sign", DOS,
     "            term = field.term(store, spin, calculation)",
     "            term = field.term(store, spin, calculation)\n"
     "            term = BerryTerm(u=term.u, a=-term.a)",
     TEST, "facade_traces_the_scf or attached_term_is_the_scf or facade_projected "
           "or projected_and_local_traces_carry"),
    ("1", "the empty bands' rows", DOS,
     "    store = result.wavefunctions\n", "    store = result.wavefunctions[:, :, 1:]\n",
     TEST, "attached_term_is_the_scf"),
    ("1", "all nbnd rows in place of the occupied block", DOS,
     "    field = calculation.berry_field\n    store = result.wavefunctions\n",
     "    field = __import__('dataclasses').replace(calculation.berry_field, "
     "nocc=result.wavefunctions.shape[2])\n    store = result.wavefunctions\n",
     TEST, "attached_term_is_the_scf"),
    ("1", "no result refusal", DOS,
     "    if result is None:\n        raise NotImplementedError(FIELD_NEEDS_STATES)",
     "    if result is None:\n        return", TEST, "direct_call_without_states or hands_the_result"),
    ("1", "shape check removed", DOS, "    if (len(shape) != 4 or", "    if False and (len(shape) != 4 or",
     TEST, "direct_call_without_states"),
    ("1", "fail closed by trace removed", DOS, "    if trace not in FIELD_TRACES:",
     "    if False:", TEST, "direct_call_without_states"),
    ("1", "kpoints refusal at the door of run_kpm_dos removed", DOS,
     "    if kpoints is not None and field_is_active(calculation, system):\n"
     "        # at the door",
     "    if False:\n        # at the door", TEST, "spin_trace_is_refused or another_k_set"),
    ("1", "kpoints refusal in kpm_setup removed", DOS,
     "    if kpoints is not None and field_is_active(calculation, system):\n"
     "        raise NotImplementedError(FIELD_KPOINTS_REFUSED)\n    reduced_spiral",
     "    reduced_spiral", TEST, "another_k_set"),
    ("1", "k-set recorded on the field setup not compared", DOS,
     "    if (built is None or built.shape != own.shape",
     "    if False and (built is None or built.shape != own.shape", TEST, "another_k_set"),
    ("1", "unfolding refusal at the door removed", TRACES,
     "    if field_is_active(calculation):  # before ``at_kpoints``",
     "    if False:  # before ``at_kpoints``", TEST, "another_k_set"),
    ("1", "conductivity refusal left after kpm_setup", COND,
     "    if field_is_active(calculation):\n        raise NotImplementedError(FIELD_CONDUCTIVITY_REFUSED)",
     "    if False:\n        raise NotImplementedError(FIELD_CONDUCTIVITY_REFUSED)",
     TEST, "conductivity_refuses"),
    ("1", "unequal weights accepted", TRACES,
     "        if is_reduced(kpoints):\n            raise NotImplementedError(FIELD_UNEQUAL_WEIGHTS)",
     "        pass", TEST, "unequal_weights"),
    ("1", "get_kpm_dos does not pass result", CALC,
     '''        options.setdefault("result", result)  # lelfield's H_E, from the SCF's states
        return run_kpm_dos(''', '''        return run_kpm_dos(''', TEST, "hands_the_result"),
    ("1", "get_kpm_ldos does not pass result", CALC,
     '''        options.setdefault("result", result)  # lelfield's H_E, from the SCF's states
        return run_kpm_ldos(''', '''        return run_kpm_ldos(''', TEST, "hands_the_result"),
    ("1", "host branch: channel 0's term for every channel", DOS,
     "            u, a = field.host_term(store, spin)", "            u, a = field.host_term(store, 0)",
     TEST, "host_store"),
    ("1", "host branch: a term of no states", DOS,
     "            u, a = field.host_term(store, spin)",
     "            u, a = field.host_term(store, spin)\n            a = 0 * a", TEST, "host_store"),
    ("2", "the term attached after symmetrized", DOS,
     "    # before ``symmetrized``: an augmented run's operator is S^(-1/2) (H + H_E) S^(-1/2)\n"
     "    hamiltonians = with_berry_terms(calculation, hamiltonians, result)\n"
     "    batch = resolve_k_batch(calculation.k_batch)\n",
     "    batch = resolve_k_batch(calculation.k_batch)\n"
     "    if not (symmetrize and any(h.has_overlap for h in hamiltonians)):\n"
     "        hamiltonians = with_berry_terms(calculation, hamiltonians, result)\n",
     TEST, "fold_stays"),
    ("2", "the fold forced on with the term", "defuqumat/kpm/overlap.py",
     '            and getattr(hamiltonian, "berry", None) is None\n', "",
     TEST, "fold_stays"),
    # stage 3 as lifted (the refusal mutants of 15847cf4 are in exec_mutants-stage23.log)
    ("3", "no term on a spiral", DOS,
     "    if not field_is_active(calculation):\n        return hamiltonians\n    import equinox as eqx\n",
     "    if not field_is_active(calculation) or calculation.spiral:\n        return hamiltonians\n"
     "    import equinox as eqx\n", TEST, "spiral_with_lelfield"),
    ("3", "the spiral's two components gathered on the up rows (I85)", "defuqumat/scf/berryfield.py",
     "states._alignment(nk + ik, nk + jk, shift)", "states._alignment(ik, jk, shift)",
     TEST, "spiral_with_lelfield"),
    # after the Fable read: a spiral moved with at_spiral_q keeps the setup and the k-set
    ("4", "the moved-basis check removed", DOS,
     "        raise NotImplementedError(FIELD_MOVED_REFUSED)", "        pass",
     TEST, "spiral_with_lelfield"),
]


def run(stage, label, path, old, new, test, select):
    target = root / path
    text = target.read_text()
    assert text.count(old) == 1, (label, text.count(old))
    try:
        target.write_text(text.replace(old, new))
        child = subprocess.run(
            [sys.executable, "-m", "pytest", test, "-q", "-x", "-p", "no:cacheprovider", "-k",
             select], cwd=root, capture_output=True, text=True,
            env={**__import__("os").environ, "PYTHONPATH": str(root)})
    finally:
        target.write_text(text)
    tail = [line for line in child.stdout.splitlines() if line.strip()][-1:]
    verdict = "DIES" if child.returncode != 0 else "SURVIVES"
    print(f"stage {stage} | {label} | {verdict} | {select} | {tail[0] if tail else ''}",
          flush=True)
    return child.returncode != 0


survivors = [m[1] for m in MUTANTS if m[0] in stages and not run(*m)]
print("survivors:", survivors or "none", flush=True)
