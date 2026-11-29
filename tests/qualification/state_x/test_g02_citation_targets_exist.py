# © Artur Czarnecki. All rights reserved.

"""NT-G02-02 — STATE-X canonical citation targets and witness node identifiers exist."""

from __future__ import annotations

import ast
import importlib
import json
from pathlib import Path

import pytest
from tests.qualification.state_x._state_x_final_support import PRIMARY_FRZ_CRITERION_EVIDENCE

pytestmark = [pytest.mark.qualification, pytest.mark.gate]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_STATE_X_DIR = _REPO_ROOT / "tests/qualification/state_x"
_INVENTORY_PATH = _REPO_ROOT / "governance/qualification/frz_evidence_surface_inventory.v1.json"

_WITNESS_MODULE_CANDIDATES = (
    "tests.qualification.state_x._r3_r2_qualification_tests",
    "tests.qualification.state_x._r3_r3_qualification_tests",
    "tests.qualification.state_x._r3_r4_qualification_tests",
    "tests.qualification.state_x._r4_task_checkpoint_restore_qualification_tests",
    "tests.qualification.state_x._r4_r1_restore_consumer_convergence_tests",
    "tests.qualification.state_x._r5_backup_restore_qualification_tests",
    "tests.qualification.state_x._r5_q1_cross_store_restore_tests",
    "tests.qualification.state_x._r6_recovery_branching_qualification_tests",
    "tests.qualification.state_x._state_x_final_parent_qualification_tests",
)


def _collect_test_names(directory: Path) -> set[str]:
    names: set[str] = set()
    for path in directory.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                names.add(node.name)
            elif isinstance(node, ast.AsyncFunctionDef) and node.name.startswith("test_"):
                names.add(node.name)
    return names


_STATE_X_TEST_NAMES = _collect_test_names(_STATE_X_DIR)

# Catalog typos tracked under finding A3-018 (support module cites these; nodes are absent).
_KNOWN_DANGLING_WITNESSES = frozenset(
    {"test_r4_r1_worker_recovery_positive_runtime_reconciles_identity"},
)


def _witness_resolves(test_name: str) -> bool:
    if test_name in _STATE_X_TEST_NAMES:
        return True
    if test_name.startswith("test_sxf_"):
        mod = importlib.import_module("tests.qualification.state_x._state_x_final_parent_qualification_tests")
        return hasattr(mod, test_name)
    for pkg in _WITNESS_MODULE_CANDIDATES:
        mod = importlib.import_module(pkg)
        if hasattr(mod, test_name):
            return True
    return False


def test_nt_g02_02_qualification_roots_exist() -> None:
    inv = json.loads(_INVENTORY_PATH.read_text(encoding="utf-8"))
    repair = inv["state_x_citation_repair"]
    assert repair.get("finding_id") == "A3-018"
    for rel in repair["qualification_roots"]:
        assert (_REPO_ROOT / rel).is_file(), rel


def test_nt_g02_02_known_dangling_witness_refused() -> None:
    for test_name in _KNOWN_DANGLING_WITNESSES:
        assert not _witness_resolves(test_name), test_name


@pytest.mark.parametrize(
    "criterion_id,test_name",
    [
        (row.criterion_id, test_name)
        for row in PRIMARY_FRZ_CRITERION_EVIDENCE
        for test_name in row.exact_tests
        if test_name not in _KNOWN_DANGLING_WITNESSES
    ],
)
def test_nt_g02_02_witness_node_exists(criterion_id: str, test_name: str) -> None:
    assert _witness_resolves(test_name), f"{criterion_id}: missing witness {test_name}"
