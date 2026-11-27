"""``tools/guide_facts_diff.py`` names what a rewrite of a guide page lost.

Each kind of fact is tested twice on small strings: a rewrite that keeps it in
another form (moved into a fence, a formula rewrapped, a link with new text)
must not be reported, and one that drops it must be. The second half is what
makes the first mean anything: a tool that read nothing would pass it.
"""

import importlib.util
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools" / "guide_facts_diff.py"


@pytest.fixture(scope="module")
def gfd():
    spec = importlib.util.spec_from_file_location("guide_facts_diff", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


OLD = """# Spirals

The moment turns by $\\mathbf q \\cdot \\mathbf R$ and we call `get_spiral_scan(q)`
with `free=(0, 0, 1)`. See [the forces page](forces.md#relax) and
![a plot](img/spirals_eq.png#only-light).

$$
E(q) = -J_1 \\cos q - J_2 \\cos 2q .
$$

The energy is $-2.73$ mRy at the zone boundary, a speedup of 1.2x on a 4 x 4 mesh.
The file h-chain.in sets angle2 and uses 21 wavevectors in 3 steps, to $3 \\times 10^{-6}$ Ry.

```
axis (0, 1, 0): -1.40272 meV
J (mRy) [ 4. -1.] residual 3.8e-18
```

!!! note "Limits"
    Gone with −0.5397 here.
"""


def _missing(gfd, old, new):
    missing, counts = gfd.diff(old, new)
    return {kind: [item for item, _ in items] for kind, items in missing.items()}, counts


def test_reads_every_kind(gfd):
    facts = gfd.extract(OLD)
    assert set(facts["code"]) == {"get_spiral_scan(q)", "free=(0, 0, 1)"}
    assert set(facts["link"]) == {"forces.md#relax", "img/spirals_eq.png#only-light"}
    assert "E(q)=-J_1\\cosq-J_2\\cos2q" in facts["formula"]
    assert "\\mathbfq\\cdot\\mathbfR" in facts["formula"]
    assert set(facts["admonition"]) == {"Limits"}
    numbers = set(facts["number"])
    assert {"-2.73 mRy", "1.2x", "-1.40272 meV", "3.8e-18", "-0.5397", "21",
            "3e-6 Ry"} <= numbers
    # a mesh is not a ratio, digits glued to a word are not a number, nor is
    # a file name; integers below ten count only with a unit
    assert not {"4 x", "2", "3", "4"} & numbers
    assert not any("chain" in n or n.startswith("2.") for n in numbers)


def test_a_rewrite_that_keeps_every_fact_reports_nothing(gfd):
    new = """# Spin spirals

!!! question "Why"
    A new admonition is not a loss.

We scan with a link of new text to [forces](forces.md#relax). The moment
turns by $\\mathbf{q}\\cdot\\mathbf{R}$.
![another caption](img/spirals_eq.png#only-light)

The curve, $E(q)=-J_1\\cos q-J_2\\cos 2q$, falls to $-2.73$ mRy; it is 1.2x
faster, over 21 wavevectors, to $3\\times10^{-6}$ Ry.

```python
calc.get_spiral_scan(q)
relax(free=(0, 0, 1))
```

```
axis (0, 1, 0): -1.40272 meV
J (mRy) [ 4. -1.] residual 3.8e-18
```

??? note "Limits"
    Kept, now folded, with -0.5397.
"""
    missing, counts = _missing(gfd, OLD, new)
    assert not any(missing.values()), missing
    assert all(counts.values()), counts


def test_a_rewrite_that_drops_facts_names_each(gfd):
    new = """# Spin spirals

The moment turns by $\\mathbf q\\cdot\\mathbf R$, as `get_spiral_scan(q)` does.
The energy is $-2.74$ mRy, and 2.73 eV.

```
axis (0, 1, 0): -1.40350 meV
```

!!! note "The limits"
"""
    missing, _ = _missing(gfd, OLD, new)
    assert missing["code"] == ["free=(0, 0, 1)"]
    assert set(missing["link"]) == {"forces.md#relax", "img/spirals_eq.png#only-light"}
    assert set(missing["formula"]) == {"E(q)=-J_1\\cosq-J_2\\cos2q", "3\\times10^{-6}"}
    assert missing["admonition"] == ["Limits"]
    # the value moved, and a kept value with another unit is still a loss
    assert {"-2.73 mRy", "-1.40272 meV", "3.8e-18", "1.2x", "21"} <= set(missing["number"])


def test_allow_file_and_exit_status(gfd):
    new = OLD.replace("-1.40272 meV", "-1.40350 meV").replace("3.8e-18", "4.1e-18")
    missing, counts = gfd.diff(OLD, new)
    text, status = gfd.report(missing, counts, {}, "test")
    assert status == 1
    assert "number\t-1.40272 meV\t(old line" in text
    allow = gfd.read_allow("# rerun on this commit\n"
                           "number\t-1.40272 meV\trerun, the old file route agrees\n"
                           "number\t3.8e-18\trerun, round-off\n"
                           "code\tnever_there\tstale\n")
    text, status = gfd.report(missing, counts, allow, "test")
    assert status == 0
    assert "every missing item is allowed" in text
    assert "allow entry that matched nothing: code\tnever_there" in text
    # a line copied from the report keeps its indent, and works once a reason
    # replaces the line number
    assert gfd.read_allow("  formula\t\\psi\\;u\\\\[3pt]\tcorrected\n") == {
        ("formula", "\\psi\\;u\\\\[3pt]"): "corrected"}
    with pytest.raises(ValueError):
        gfd.read_allow("  number\t3.8e-18\t(old line 171)\n")   # reason not written
    with pytest.raises(ValueError):
        gfd.read_allow("number\t3.8e-18\n")          # no reason
    with pytest.raises(ValueError):
        gfd.read_allow("words\t3.8e-18\treason\n")   # not a kind


def test_an_empty_old_page_is_not_a_pass(gfd):
    missing, counts = gfd.diff("", "anything")
    _, status = gfd.report(missing, counts, {}, "test")
    assert status == 1


def test_a_page_absent_at_the_ref_exits_2(gfd, capsys):
    assert gfd.main(["spirals.md", "--old", "no-such-ref-guide-facts"]) == 2
    assert "cannot read" in capsys.readouterr().err
