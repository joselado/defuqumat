"""Every public ``Calculator.get_*`` has a size line or a reason on the unsized list.

Phase 4 of ``plans/memory-management.md``: the registry is
:data:`defuqumat.memory.SIZED_GET` (the methods whose peak is a step that
:func:`defuqumat.memory.check_step` sizes, mapped to that size function and the
entry point that runs it) and :data:`defuqumat.memory.UNSIZED_GET` (every other
method, with the reason it has no size line). The inventory behind the reasons is
``notes/memory-inventory.md``.

A new ``get_*`` that is in neither list fails here, and so does a name in either
list that is no longer a method. The count of unsized methods must equal
:data:`UNSIZED_CEILING`, the acceptance number of the inventory: a rise fails, and
so does a fall, so that a landing that sizes a route lowers the constant and leaves
no slack for a new unsized method. Each check is also run on an injected registry to
show that it fires. Nothing here builds a ``Calculation``.
"""

from __future__ import annotations

import ast
import inspect
from types import MappingProxyType

import pytest

from defuqumat import calculator, memory
from defuqumat.calculator import Calculator
from defuqumat.memory import (SIZED_GET, UNSIZED_GET, StepSize, entry_point,
                              facade_registry_problems)

pytestmark = pytest.mark.unit

#: The acceptance number of Phase 4: how many public ``get_*`` have no size line
#: (``notes/memory-inventory.md``, 2026-12-01; 78 after the KPM conductivity was
#: walked and sized, P227). A landing that sizes a route moves
#: its name to ``SIZED_GET`` and lowers this; nothing may raise it.
UNSIZED_CEILING = 78


def _public_getters() -> list[str]:
    return sorted(name for name, value in vars(Calculator).items()
                  if name.startswith("get_") and callable(value))


def test_the_two_lists_split_the_getters():
    assert len(SIZED_GET) + len(UNSIZED_GET) == len(_public_getters())


def test_every_public_getter_is_sized_or_on_the_unsized_list():
    assert facade_registry_problems(_public_getters()) == ()


def test_the_registry_check_fires_on_a_missing_a_stale_and_a_doubled_name():
    names = _public_getters()
    missing = facade_registry_problems(names + ["get_new_quantity"])
    assert len(missing) == 1 and "get_new_quantity" in missing[0]
    assert "neither" in missing[0]

    stale = facade_registry_problems(
        names, unsized=MappingProxyType({**UNSIZED_GET, "get_gone": "a reason"}))
    assert len(stale) == 1 and "get_gone" in stale[0]
    assert "no longer" in stale[0]

    sized_name = next(iter(SIZED_GET))
    doubled = facade_registry_problems(
        names, unsized=MappingProxyType({**UNSIZED_GET, sized_name: "a reason"}))
    assert len(doubled) == 1 and sized_name in doubled[0] and "both" in doubled[0]

    empty = facade_registry_problems(
        names, unsized=MappingProxyType(
            {**UNSIZED_GET, next(iter(UNSIZED_GET)): "  "}))
    assert len(empty) == 1 and "reason" in empty[0]


def _count_problem(unsized, ceiling: int = UNSIZED_CEILING) -> str | None:
    """``None`` when the count equals the ceiling. Above it, a new method went on
    the list; below it, a landing sized a route and must lower the constant, so
    that the slack it leaves cannot be taken by a new unsized method."""
    if len(unsized) == ceiling:
        return None
    if len(unsized) > ceiling:
        return (f"{len(unsized)} unsized get_* against a ceiling of {ceiling}: a new "
                "method needs a size line (memory.SIZED_GET), not a place on the "
                "unsized list")
    return (f"{len(unsized)} unsized get_* against a ceiling of {ceiling}: lower "
            "UNSIZED_CEILING to the new count")


def test_the_unsized_count_is_the_ceiling():
    assert _count_problem(UNSIZED_GET) is None, _count_problem(UNSIZED_GET)


def test_the_count_guard_fires_on_one_more_and_on_one_less():
    padded = {**UNSIZED_GET, "get_padding": "a reason"}
    assert "a new method needs" in _count_problem(padded)
    fewer = dict(list(UNSIZED_GET.items())[1:])
    assert "lower UNSIZED_CEILING" in _count_problem(fewer)


def test_the_registry_is_frozen():
    assert isinstance(SIZED_GET, MappingProxyType)
    assert isinstance(UNSIZED_GET, MappingProxyType)
    with pytest.raises(TypeError):
        UNSIZED_GET["get_scf"] = "x"
    entry = next(iter(SIZED_GET.values()))
    with pytest.raises(AttributeError):
        entry.site = "elsewhere"


#: The size functions a :class:`StepSize` may name: the solve's, and the steps'
#: own ones that :func:`~defuqumat.memory.check_step` takes as its ``estimator``.
SIZE_FUNCTIONS = (memory.step_estimate, memory.kpm_conductivity_estimate)


def test_each_sized_entry_is_a_size_function_at_a_checked_site():
    for name, entry in SIZED_GET.items():
        assert isinstance(entry, StepSize), name
        assert any(entry.estimate is f for f in SIZE_FUNCTIONS), name
        function = entry_point(entry.site)
        assert "memory_check" in inspect.signature(function).parameters, (
            f"{name}: {entry.site} takes no memory_check, so check_step cannot be "
            "reached with the caller's switch")


def test_each_sized_getter_calls_its_entry_point():
    """The facade body of a sized method calls the function its entry names,
    read from the source, so a facade that moves to another route leaves the
    registry with a failing test rather than a wrong size line."""
    tree = ast.parse(inspect.getsource(calculator))
    facade = next(node for node in tree.body
                  if isinstance(node, ast.ClassDef) and node.name == "Calculator")
    bodies = {node.name: node for node in facade.body if isinstance(node, ast.FunctionDef)}
    for name, entry in SIZED_GET.items():
        called = {node.func.id for node in ast.walk(bodies[name])
                  if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
        function = entry.site.rpartition(":")[2]
        assert function in called, f"{name} does not call {function}"
