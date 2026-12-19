# © Artur Czarnecki. All rights reserved.

"""NT-G02-02 — STATE-X canonical citation targets and witness node identifiers exist."""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from pathlib import Path

import pytest
from tests.qualification.state_x._state_x_final_support import PRIMARY_FRZ_CRITERION_EVIDENCE

pytestmark = [pytest.mark.qualification, pytest.mark.gate]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_STATE_X_DIR = _REPO_ROOT / "tests/qualification/state_x"
_INVENTORY_PATH = _REPO_ROOT / "governance/qualification/frz_evidence_surface_inventory.v1.json"


@dataclass(frozen=True, slots=True)
class _WitnessIndex:
    by_module: dict[str, set[str]]
    all_names: set[str]


def _collect_witness_index(directory: Path) -> _WitnessIndex:
    by_module: dict[str, set[str]] = {}
    all_names: set[str] = set()
    for path in directory.rglob("*.py"):
        if path.name == "test_g02_citation_targets_exist.py":
            continue
        rel = path.relative_to(_REPO_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        names = {
            node.name
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")
        }
        if names:
            by_module[rel] = names
            all_names.update(names)
    return _WitnessIndex(by_module=by_module, all_names=all_names)


def _owner_modules_for_witness(test_name: str, index: _WitnessIndex) -> list[str]:
    return sorted(rel for rel, names in index.by_module.items() if test_name in names)


_CITED_OWNER_MODULES: dict[str, str] = {
    "test_r4_r1_q1_worker_recovery_positive_runtime_reconciles_identity": (
        "tests/qualification/state_x/_r4_r1_restore_consumer_convergence_tests.py"
    ),
    "test_r4_r1_worker_recovery_positive_runtime_reconciles_identity": (
        "tests/qualification/state_x/_r4_r1_restore_consumer_convergence_tests.py"
    ),
}


def validate_witness_citation(test_name: str, index: _WitnessIndex) -> list[str]:
    errors: list[str] = []
    cited = _CITED_OWNER_MODULES.get(test_name)
    if cited is not None:
        names = index.by_module.get(cited, set())
        if test_name not in names:
            errors.append(f"{test_name} not defined in cited module {cited}")
        return errors
    owners = _owner_modules_for_witness(test_name, index)
    if len(owners) != 1:
        errors.append(f"{test_name}: expected exactly one owner module, got {owners}")
    return errors


def _witness_resolves_in_owner_module(test_name: str, index: _WitnessIndex) -> bool:
    return not validate_witness_citation(test_name, index)


def _catalog_witnesses_missing_in_owner_module() -> set[str]:
    index = _collect_witness_index(_STATE_X_DIR)
    missing: set[str] = set()
    for row in PRIMARY_FRZ_CRITERION_EVIDENCE:
        for test_name in row.exact_tests:
            if not _witness_resolves_in_owner_module(test_name, index):
                missing.add(test_name)
    return missing


def test_nt_g02_02_qualification_roots_exist() -> None:
    inv = json.loads(_INVENTORY_PATH.read_text(encoding="utf-8"))
    repair = inv["state_x_citation_repair"]
    assert repair.get("finding_id") == "A3-018"
    for rel in repair["qualification_roots"]:
        assert (_REPO_ROOT / rel).is_file(), rel


def test_nt_g02_02_seeded_missing_witness_in_target_module_fails() -> None:
    index = _collect_witness_index(_STATE_X_DIR)
    assert not _witness_resolves_in_owner_module("__g02_seeded_missing_witness__", index)


def test_nt_g02_02_seeded_misnamed_witness_not_in_r4_r1_owner_module() -> None:
    index = _collect_witness_index(_STATE_X_DIR)
    wrong = "test_r4_r1_worker_recovery_positive_runtime_reconciles_identity"
    correct = "test_r4_r1_q1_worker_recovery_positive_runtime_reconciles_identity"
    owner = "tests/qualification/state_x/_r4_r1_restore_consumer_convergence_tests.py"
    assert owner in index.by_module
    assert correct in index.by_module[owner]
    assert wrong not in index.by_module[owner]
    assert not _witness_resolves_in_owner_module(wrong, index)


def test_nt_g02_02_a3_018_citation_residual_exact() -> None:
    """Misnamed catalog witnesses must fail cited-module validation (A3-018 residual)."""
    index = _collect_witness_index(_STATE_X_DIR)
    wrong = "test_r4_r1_worker_recovery_positive_runtime_reconciles_identity"
    assert validate_witness_citation(wrong, index)


def test_nt_g02_02_seeded_name_present_only_in_non_cited_module_fails() -> None:
    """Exact cited-module proof: the name may not live in a sibling module only."""
    index = _collect_witness_index(_STATE_X_DIR)
    correct = "test_r4_r1_q1_worker_recovery_positive_runtime_reconciles_identity"
    owner = "tests/qualification/state_x/_r4_r1_restore_consumer_convergence_tests.py"
    decoy_module = "tests/qualification/state_x/test_g02_citation_targets_exist.py"
    assert correct in index.by_module[owner]
    poisoned_modules = dict(index.by_module)
    poisoned_modules[owner] = poisoned_modules[owner] - {correct}
    poisoned_modules[decoy_module] = poisoned_modules.get(decoy_module, set()) | {correct}
    poisoned = _WitnessIndex(by_module=poisoned_modules, all_names=index.all_names)
    assert validate_witness_citation(correct, poisoned)


@pytest.mark.parametrize(
    "criterion_id,test_name",
    [(row.criterion_id, test_name) for row in PRIMARY_FRZ_CRITERION_EVIDENCE for test_name in row.exact_tests],
)
def test_nt_g02_02_witness_in_owner_module(criterion_id: str, test_name: str) -> None:
    index = _collect_witness_index(_STATE_X_DIR)
    errors = validate_witness_citation(test_name, index)
    assert errors == [], f"{criterion_id}: " + "; ".join(errors)


def test_nt_g02_02_a3_018_original_frz_rec_09_citation_fails() -> None:
    """The original FRZ-REC-09 citation (test_sxf_q21) is absent and must fail the gate."""
    index = _collect_witness_index(_STATE_X_DIR)
    assert "test_sxf_q21" not in index.all_names
    errors = validate_witness_citation("test_sxf_q21", index)
    assert errors
    assert "expected exactly one owner module" in errors[0]


def test_nt_g02_02_catalog_rejects_injected_nonexistent_name() -> None:
    """A nonexistent name injected next to real catalog witnesses is reported, not skipped."""
    index = _collect_witness_index(_STATE_X_DIR)
    real = [t for row in PRIMARY_FRZ_CRITERION_EVIDENCE for t in row.exact_tests]
    bad = [t for t in [*real, "test_sxf_q21"] if not _witness_resolves_in_owner_module(t, index)]
    assert bad == ["test_sxf_q21"]
