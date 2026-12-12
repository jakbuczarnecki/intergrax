# © Artur Czarnecki. All rights reserved.

"""TRACE-X-P5-R2 adversarial E2E bundle registry parity (E2E-A … E2E-H)."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path

import pytest
from tests.qualification.trace_x._trace_x_nested_matrix_run import collectable_nodeid, nodeids_not_passed
from tests.qualification.trace_x._trace_x_p5_r2_closed_world_adversarial_matrix import (
    P5_CLOSED_WORLD_ADVERSARIAL_MATRIX,
)
from tests.qualification.trace_x._trace_x_p5_r2_closed_world_pass1_session import (
    PASS1_OBSERVED_MANIFEST,
)

pytestmark = [pytest.mark.qualification, pytest.mark.gate]

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _top_level_test_names(module_path: Path) -> frozenset[str]:
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    return frozenset(
        node.name for node in tree.body if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
    )


def test_txp5cw_adv01_adversarial_bundle_complete() -> None:
    assert len(P5_CLOSED_WORLD_ADVERSARIAL_MATRIX) == 8
    ids = [row.bundle_id for row in P5_CLOSED_WORLD_ADVERSARIAL_MATRIX]
    assert ids == ["E2E-A", "E2E-B", "E2E-C", "E2E-D", "E2E-E", "E2E-F", "E2E-G", "E2E-H"]


def test_txp5cw_adv02_adversarial_bundle_maps_existing_tests() -> None:
    seen: set[str] = set()
    for row in P5_CLOSED_WORLD_ADVERSARIAL_MATRIX:
        assert row.status == "PASS"
        assert row.test_id not in seen
        seen.add(row.test_id)
        module_path = _REPO_ROOT / row.test_module
        assert module_path.is_file(), row.test_module
        defined = _top_level_test_names(module_path)
        assert row.test_id in defined, (row.test_module, row.test_id)


def _nodeid_passed_in_manifest(full_nodeid: str, passed: set[str]) -> bool:
    normalized = full_nodeid.replace("\\", "/")
    test_name = normalized.rsplit("::", 1)[-1]
    return normalized in passed or any(entry.replace("\\", "/").endswith(f"::{test_name}") for entry in passed)


def test_txp5cw_adv03_adversarial_bundle_e2e_passed_in_qualification_session() -> None:
    if os.environ.get("TRACE_X_P5_R2_CW_PASS1") == "1":
        return
    if not PASS1_OBSERVED_MANIFEST.is_file():
        # No session manifest: run the matrix tests in a child process instead of skipping.
        problems = nodeids_not_passed(
            [collectable_nodeid(row.test_module, row.test_id) for row in P5_CLOSED_WORLD_ADVERSARIAL_MATRIX]
        )
        assert not problems, problems
        return
    passed = set(json.loads(PASS1_OBSERVED_MANIFEST.read_text(encoding="utf-8")))
    missing = [
        f"{row.test_module}::{row.test_id}"
        for row in P5_CLOSED_WORLD_ADVERSARIAL_MATRIX
        if not _nodeid_passed_in_manifest(f"{row.test_module}::{row.test_id}", passed)
    ]
    assert not missing, missing
