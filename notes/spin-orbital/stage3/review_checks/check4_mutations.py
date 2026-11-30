"""Review check 4: mutations of mapping.py, each against tests/unit/test_mapping.py.

The module source is changed in memory (the file is not touched), loaded in place of
defuqumat.workflows.mapping, and the test file is run. A mutation that stays green is a
property that no test guards.
"""
import importlib
import sys
import types

import defuqumat
import defuqumat.workflows as workflows
import pytest

print("defuqumat:", defuqumat.__file__)
PATH = "defuqumat/workflows/mapping.py"
SOURCE = open(PATH).read()

MUTATIONS = [
    ("M0 no change", None, None),
    ("M1 bond weight 1 in place of 1/|stab|",
     "        weight = 1.0 / stabiliser\n", "        weight = 1.0\n"),
    ("M2 pull-backs of the two ends exchanged",
     "pa=self.pull[k].get(i), pb=self.pull[k].get(j)",
     "pa=self.pull[k].get(j), pb=self.pull[k].get(i)"),
    ("M3 spiral angle with + 2 pi q.s",
     "delta = state.phases[kb] - state.phases[ka] - 2 * np.pi * state.q @ separation",
     "delta = state.phases[kb] - state.phases[ka] + 2 * np.pi * state.q @ separation"),
    ("M4 spiral in the cell frame (no tau in the separation)",
     'separation = image["d"] + model.positions[image["b"]] - model.positions[image["a"]]',
     'separation = image["d"]'),
    ("M5 residual variance over the number of rows, no degrees of freedom",
     "errors = np.sqrt(np.diag(inverse) * float(residual @ residual) / dof)",
     "errors = np.sqrt(np.diag(inverse) * float(residual @ residual) / a.shape[0])"),
    ("M6 stated-sigma errors without the square root",
     "        errors = np.sqrt(np.diag(inverse))\n", "        errors = np.diag(inverse)\n"),
    ("M7 site weight 1 in place of 1/|site group|",
     "pa=self.pull[k].get(atom), weight=1.0 / stabiliser",
     "pa=self.pull[k].get(atom), weight=1.0"),
    ("M8 stabiliser of the directed bond",
     "stabiliser = sum(1 for _, a, b, d in raw if _canonical(a, b, d) == reference)",
     "stabiliser = sum(1 for _, a, b, d in raw if (a, b, d) == "
     "(i, j, tuple(int(x) for x in lattice)))"),
    ("M9 lattice vector turned with the transpose",
     "d = shift_b + lattice @ rotation - shift_a", "d = shift_b + rotation @ lattice - shift_a"),
    ("M10 spiral: the label of the first end at the second",
     'orbital *= float(_factor(fj, image["pb"], labels[kb]))',
     'orbital *= float(_factor(fj, image["pb"], labels[ka]))'),
    ("M11 loo predicts with the full fit",
     "loo[n] = model.rows(states[n])[0] @ solution",
     "loo[n] = model.rows(states[n])[0] @ parameters"),
    ("M12 slope rows not removed in the leave-one-out",
     "    owners = np.array(owners)\n",
     "    owners = np.array([o if k == 0 or owners[k - 1] != o else -1 "
     "for k, o in enumerate(owners)])\n"),
    ("M13 slope_sigma ignored (slope rows weighted as energies)",
     "rows.append((slope[c] / sigma_s, state.slopes[c] / sigma_s))",
     "rows.append((slope[c] / sigma_e, state.slopes[c] / sigma_e))"),
    ("M14 Ising: an operation to a third state kept as +1",
     "                else:\n                    row = None\n                    break\n",
     "                else:\n                    row[a] = 1.0\n"),
]

results = []
for name, old, new in MUTATIONS:
    source = SOURCE
    if old is not None:
        assert source.count(old) == 1, (name, source.count(old))
        source = source.replace(old, new)
    module = types.ModuleType("defuqumat.workflows.mapping")
    module.__file__ = PATH
    sys.modules["defuqumat.workflows.mapping"] = module
    exec(compile(source, PATH, "exec"), module.__dict__)
    workflows.mapping = module
    for key in [k for k in sys.modules if k.endswith("test_mapping")]:
        del sys.modules[key]
    code = pytest.main(["tests/unit/test_mapping.py", "-q", "-p", "no:cacheprovider",
                        "--no-header", "-rf", "--tb=no"])
    results.append((name, int(code)))
    print(f"### {name}: exit {int(code)}", flush=True)

print("\nSUMMARY")
for name, code in results:
    print(f"  {'green' if code == 0 else 'red  '}  {name}")
