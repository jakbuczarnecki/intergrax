"""AHS-W1-02: the W1 regression inventory is fixed and never narrowed (OQ-27).

The inventory file lists the regression families of roadmap section 9 W1. This check fails when a family
is removed, when a family falls below its recorded floor, or when a listed file is missing or holds no
test. It lives in the ADAS unit tier, which the `adas-tests` CI job collects on every pull request.
"""

from __future__ import annotations

import ast
import copy
import json
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve()
_REPO = _HERE.parents[5]
_INVENTORY = _HERE.with_name("w1_regression_inventory.json")

# Fixed floors: a family may grow, never shrink. Raising a floor is allowed; lowering one is a narrowing.
_FLOORS = {
    "adas_unit": 28,
    "adas_integration": 5,
    "adaptive_runtime": 25,
    "experiments": 7,
    "evaluation": 4,
    "execution_budget": 18,
}


def _has_test(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test")
        for node in ast.walk(tree)
    )


def check_inventory(inventory: dict, repo: Path = _REPO) -> list[str]:
    """Return the violations of the inventory; empty means it holds."""
    problems: list[str] = []
    families = inventory.get("families", {})
    for name, floor in _FLOORS.items():
        if name not in families:
            problems.append(f"family removed: {name}")
            continue
        files = families[name].get("files", [])
        if len(set(files)) < floor:
            problems.append(f"family narrowed: {name} has {len(set(files))} files, floor {floor}")
        for rel in files:
            path = repo / rel
            if not path.is_file():
                problems.append(f"missing file in {name}: {rel}")
            elif not _has_test(path):
                problems.append(f"no test in {name}: {rel}")
    return problems


@pytest.fixture(scope="module")
def inventory() -> dict:
    return json.loads(_INVENTORY.read_text(encoding="utf-8"))


def test_inventory_holds(inventory: dict) -> None:
    assert check_inventory(inventory) == []


def test_adas_families_are_the_ci_collected_tiers(inventory: dict) -> None:
    for rel in inventory["families"]["adas_unit"]["files"]:
        assert rel.startswith("tests/unit/runtime/adaptive/agent_design_search/")
    for rel in inventory["families"]["adas_integration"]["files"]:
        assert rel.startswith("tests/integration/runtime/adaptive/agent_design_search/")


@pytest.mark.parametrize("family", sorted(_FLOORS))
def test_removing_a_family_fails_the_check(inventory: dict, family: str) -> None:
    broken = copy.deepcopy(inventory)
    del broken["families"][family]
    assert f"family removed: {family}" in check_inventory(broken)


@pytest.mark.parametrize("family", sorted(_FLOORS))
def test_dropping_a_file_fails_the_check(inventory: dict, family: str) -> None:
    broken = copy.deepcopy(inventory)
    broken["families"][family]["files"].pop()
    assert any(p.startswith(f"family narrowed: {family}") for p in check_inventory(broken))


def test_missing_file_fails_the_check(inventory: dict) -> None:
    broken = copy.deepcopy(inventory)
    broken["families"]["evaluation"]["files"].append("tests/unit/eval/test_does_not_exist.py")
    assert any(p.startswith("missing file in evaluation") for p in check_inventory(broken))


_WORKFLOW = _REPO / ".github" / "workflows" / "unit-tests.yml"
_BOUND_FAMILIES = ("adaptive_runtime", "experiments", "evaluation", "execution_budget")


def adas_tests_selection(workflow_text: str) -> set[str]:
    """Return the test paths in the pytest selection of the `adas-tests` job."""
    start = workflow_text.index("\n  adas-tests:")
    block = workflow_text[start + 1 :]
    lines = block.splitlines()[1:]
    body: list[str] = []
    for line in lines:
        if line.startswith("  ") and not line.startswith("   ") and line.strip() and not line.strip().startswith("#"):
            break
        body.append(line)
    return {tok for line in body for tok in line.split() if tok.startswith("tests/")}


def test_new_families_are_in_the_adas_tests_ci_selection(inventory: dict) -> None:
    selection = adas_tests_selection(_WORKFLOW.read_text(encoding="utf-8"))
    for family in _BOUND_FAMILIES:
        missing = [rel for rel in inventory["families"][family]["files"] if rel not in selection]
        assert missing == [], f"{family} files missing from the adas-tests selection: {missing}"


def test_path_missing_from_the_workflow_fails_the_binding(inventory: dict) -> None:
    text = _WORKFLOW.read_text(encoding="utf-8")
    victim = inventory["families"]["evaluation"]["files"][0]
    selection = adas_tests_selection(text.replace(victim, "tests/removed_from_workflow.py"))
    assert victim not in selection
