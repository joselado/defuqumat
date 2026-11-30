"""Mutations of the fixes of the second read of Stage 5, by another reader (2026-11-30).

The tool is ``../review_checks/mutations.py`` (its loader and its collector); this file adds
the mutations that its fix log did not run, a ``-k`` selection per mutation, and
``defuqumat/calculator.py``, whose ``get_exchange`` is replaced on the class by the one of a
mutated copy of the module.

Each entry: the file, the test file, a ``-k`` selection (``None`` for the whole file), and
the pairs of old and new text. A mutation that leaves the selected tests green SURVIVES.

Run from the worktree root:
    PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage5/review_fixes_checks/mutations_fixes2.py [names]
"""

import contextlib
import importlib
import io
import sys
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "review_checks"))
import mutations as tool  # noqa: E402

ROOT, SUM, FLOW = tool.ROOT, tool.SUM, tool.FLOW
CALC = ROOT / "defuqumat" / "calculator.py"
UNIT, WORK = "test_exchange.py", "test_exchange_workflow.py"

GUARD_OLD = '''        require_an_exchange_regime(self.calculation, projections,
                                   options.get("engine_options"),
                                   bool(options.get("accept_minimisation", False)))
        result = self._ground_state("the exchange")
'''
GUARD_AFTER = '''        result = self._ground_state("the exchange")
        require_an_exchange_regime(self.calculation, projections,
                                   options.get("engine_options"),
                                   bool(options.get("accept_minimisation", False)))
'''
COLUMNS = "            columns = _kept_bands(w)[below[0]:below[0] + w.num_wann]\n"

MUTATIONS = {
    # the band check (finding 2)
    "columns: the old offset": (
        FLOW, WORK, "band_check", COLUMNS,
        "            offset = below[0] + sum(1 for b in w.excluded_bands if b <= below[0] + 1)\n"
        "            columns = np.arange(offset, offset + w.num_wann)\n"),
    "columns: a contiguous slice from the first kept band of the model": (
        FLOW, WORK, None, COLUMNS,
        "            columns = _kept_bands(w)[below[0]] + np.arange(w.num_wann)\n"),
    "columns: the kept bands from the lowest (below[0] dropped)": (
        FLOW, WORK, None, COLUMNS, "            columns = _kept_bands(w)[:w.num_wann]\n"),
    # the refusals (findings 4, 6, 8)
    "the refusal of a held orbital order dropped": (
        FLOW, WORK, "held_orbital",
        'if getattr(getattr(calculation, "hubbard", None), "constraints", None) is not None:',
        "if False:"),
    "the num_iter refusal dropped from the guard": (
        FLOW, WORK, "minimisation",
        'if int(options.get("num_iter", 0)) > 0 and not accept_minimisation:', "if False:"),
    "the guard ignores accept_minimisation": (
        FLOW, WORK, "minimisation",
        'if int(options.get("num_iter", 0)) > 0 and not accept_minimisation:',
        'if int(options.get("num_iter", 0)) > 0:'),
    "the smearing-name refusal dropped": (
        FLOW, WORK, "smearing_width", "    if degauss and smearing is None:\n", "    if False:\n"),
    "vertex 'onsite' for a result with no model": (
        FLOW, WORK, "no_vertex", "return self.model.vertex if self.model is not None else None",
        'return self.model.vertex if self.model is not None else "onsite"'),
    "run_exchange: the group check at the top dropped": (
        FLOW, "test_spin_flip_symmetry.py", "every_entry_point",
        '    require_no_spin_flip(system, "the exchange")\n    if calculation is None:',
        "    if calculation is None:"),
    "run_exchange: k_batch not forwarded to the band check": (
        FLOW, WORK, None, "becsum=becsum, k_batch=k_batch)", "becsum=becsum)"),
    # _gap_middle (finding 6)
    "_gap_middle: every excluded band counted as occupied": (
        FLOW, WORK, "middle_of_the_gap", "2 * sum(1 for b in excluded if b < kept[0]) * nk",
        "2 * len(excluded) * nk"),
    "_gap_middle: the refusal of a band among the kept ones dropped": (
        FLOW, WORK, "middle_of_the_gap", "    if any(kept[0] < b < kept[-1] for b in excluded):",
        "    if False:"),
    "_gap_middle: one electron per excluded band, not one per channel": (
        FLOW, WORK, "middle_of_the_gap", "count = nelec * nk - 2 * sum(", "count = nelec * nk - 1 * sum("),
    "_gap_middle: the refusal of a degenerate cut dropped": (
        FLOW, WORK, "middle_of_the_gap", " or flat[n] - flat[n - 1] < 1.0e-8:", ":"),
    # the result object (finding 1), the two halves apart
    "exchange_result without s_a s_b on J(R) only": (
        FLOW, UNIT, "result_object",
        'j_r = np.einsum("a,b,rab->rab", signs, signs, x_r)\n', 'j_r = x_r\n'),
    "exchange_result without s_a s_b on J(q) only": (
        FLOW, UNIT, "result_object",
        'jq = np.einsum("a,b,qab->qab", signs, signs, model.x)\n', 'jq = model.x\n'),
    # the warning (finding 8)
    "the warning: never scanned": (
        SUM, UNIT, "smearing_whose", "    if int(ngauss) in (0, -99):", "    if True:"),
    "the warning: Fermi-Dirac scanned too": (
        SUM, UNIT, "smearing_whose", "    if int(ngauss) in (0, -99):", "    if int(ngauss) in (0,):"),
    "the warning: a tolerance of 0.1 electrons": (
        SUM, UNIT, "smearing_whose",
        "side = np.where(miss > 1.0e-6, 1, np.where(miss < -1.0e-6, -1, 0))",
        "side = np.where(miss > 1.0e-1, 1, np.where(miss < -1.0e-1, -1, 0))"),
    "the warning: one point per two widths": (
        SUM, UNIT, "smearing_whose",
        "npts = int(min(4001, max(201, np.ceil(4.0 * span / degauss))))",
        "npts = int(min(4001, max(5, np.ceil(0.5 * span / degauss))))"),
    "the warning: more than three crossings": (
        SUM, UNIT, "smearing_whose", "    if crossings > 1:", "    if crossings > 3:"),
    "the warning: zeros of the gap kept in the sign list": (
        SUM, UNIT, "smearing_whose", "    signed = side[side != 0]", "    signed = side"),
    # a mutant that changes a comment only: the baseline of the selection of the group check
    "no change (the baseline of the group check)": (
        FLOW, "test_spin_flip_symmetry.py", "every_entry_point",
        "    # the group first, before a Calculation is built (test_spin_flip_symmetry's rule)",
        "    # the group first, before a Calculation is built"),
    # the facade
    "facade: the guard after the ground state": (CALC, WORK, "before_the_scf", GUARD_OLD, GUARD_AFTER),
    "facade: engine_options not handed to the guard": (
        CALC, WORK, "before_the_scf", '                                   options.get("engine_options"),\n'
        '                                   bool(options.get("accept_minimisation", False)))',
        '                                   None,\n'
        '                                   bool(options.get("accept_minimisation", False)))'),
    "facade: accept_minimisation not handed to the guard": (
        CALC, WORK, "before_the_scf", 'bool(options.get("accept_minimisation", False)))', "False)"),
}


def run(name):
    path, test_file, select, *pairs = MUTATIONS[name]
    for key in [k for k in sys.modules if k.endswith(("test_exchange", "test_exchange_workflow"))
                or k in ("defuqumat.wannier.exchange", "defuqumat.workflows.exchange",
                         "defuqumat.tddft.siteexchange")]:
        del sys.modules[key]
    import defuqumat.calculator
    import defuqumat.wannier
    import defuqumat.workflows
    original = defuqumat.calculator.Calculator.get_exchange
    if path == SUM:
        defuqumat.wannier.exchange = tool.load(SUM, "defuqumat.wannier.exchange", *pairs)
        importlib.import_module("defuqumat.workflows.exchange")
    elif path == FLOW:
        importlib.import_module("defuqumat.wannier.exchange")
        defuqumat.workflows.exchange = tool.load(FLOW, "defuqumat.workflows.exchange", *pairs)
    else:
        importlib.import_module("defuqumat.wannier.exchange")
        importlib.import_module("defuqumat.workflows.exchange")
        text = CALC.read_text()
        for o, n in zip(pairs[0::2], pairs[1::2]):
            assert text.count(o) == 1, (name, "the text to mutate was not found once")
            text = text.replace(o, n)
        copy = types.ModuleType("defuqumat._calculator_mutant")
        copy.__file__, copy.__package__ = str(CALC), "defuqumat"
        sys.modules[copy.__name__] = copy
        exec(compile(text, str(CALC), "exec"), copy.__dict__)
        defuqumat.calculator.Calculator.get_exchange = copy.Calculator.get_exchange
    collect = tool.Collect()
    args = [str(ROOT / "tests" / "unit" / test_file), "-q", "-p", "no:cacheprovider",
            "-m", "not slow", "--no-header"] + (["-k", select] if select else [])
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            pytest.main(args, plugins=[collect])
    finally:
        defuqumat.calculator.Calculator.get_exchange = original
    return collect, select


if __name__ == "__main__":
    import defuqumat
    print("defuqumat from", defuqumat.__file__)
    for name in sys.argv[1:] or list(MUTATIONS):
        for o in MUTATIONS[name][3::2]:
            assert MUTATIONS[name][0].read_text().count(o) >= 1, (name, "not found")
        c, select = run(name)
        verdict = "SURVIVES" if not c.failed else f"killed by {len(c.failed)}"
        print(f"\n== {name}: {verdict} ({c.passed} passed; "
              f"{MUTATIONS[name][1]}{' -k ' + select if select else ', the whole file'})")
        for f in c.failed:
            print("     ", f)
        sys.stdout.flush()
