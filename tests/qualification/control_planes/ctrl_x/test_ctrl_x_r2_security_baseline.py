# © Artur Czarnecki. All rights reserved.

"""CTRL-X-R2 security suite A/B/C baseline matrix (R2-D).

The matrix is a HISTORIC record: at A, B and C (R2 baselines) the 15 node ids
failed (pre-existing test debt). At 4148f6b69 and at the ECS-S5-27-DW1 HEAD the
four files holding them run green (46 passed, exit 0; ECS-S5-18 probe X1). The
current contract asserted here is therefore: the historic columns stay FAIL,
and every one of the 15 node ids still resolves to a real test function, so
the debt cannot be hidden by deleting or renaming a test.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Final

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gate]

CTRL_X_SECURITY_BASELINE_A: Final[str] = "5e9878d71d363542d25ada19cff2590aa37448d3"
CTRL_X_SECURITY_BASELINE_B: Final[str] = "1178d6c7b2f5b027bf30e0bddb37d85ef936f15a"

# Recorded via: uv run pytest -p no:xdist tests/unit/runtime/security -q --tb=no
# at A (worktree), B (START_HEAD), and C (post-R2) — identical 15 failures, same node ids.
CTRL_X_SECURITY_FAILURE_MATRIX: Final[tuple[dict[str, str], ...]] = (
    {
        "node_id": "tests/unit/runtime/security/test_p0_safety_7_sandbox_isolation_fail_closed.py::test_valid_sandbox_reaches_provider",  # noqa: E501
        "a": "FAIL",
        "b": "FAIL",
        "c": "FAIL",
        "classification": "PRE-EXISTING TEST DEBT",
        "r1_r2": "no",
    },
    {
        "node_id": "tests/unit/runtime/security/test_p0_safety_8_retry_redelivery_authorization.py::test_default_side_effect_tool_executes_once_despite_retry_policy",  # noqa: E501
        "a": "FAIL",
        "b": "FAIL",
        "c": "FAIL",
        "classification": "PRE-EXISTING TEST DEBT",
        "r1_r2": "no",
    },
    {
        "node_id": "tests/unit/runtime/security/test_p0_safety_8_retry_redelivery_authorization.py::test_explicit_retry_safe_side_effect_retries_when_authorized",  # noqa: E501
        "a": "FAIL",
        "b": "FAIL",
        "c": "FAIL",
        "classification": "PRE-EXISTING TEST DEBT",
        "r1_r2": "no",
    },
    {
        "node_id": "tests/unit/runtime/security/test_p0_safety_8_retry_redelivery_authorization.py::test_fresh_sandbox_authorization_blocks_retry_when_unavailable",  # noqa: E501
        "a": "FAIL",
        "b": "FAIL",
        "c": "FAIL",
        "classification": "PRE-EXISTING TEST DEBT",
        "r1_r2": "no",
    },
    {
        "node_id": "tests/unit/runtime/security/test_p0_safety_8_retry_redelivery_authorization.py::test_side_effect_timeout_does_not_blind_retry",  # noqa: E501
        "a": "FAIL",
        "b": "FAIL",
        "c": "FAIL",
        "classification": "PRE-EXISTING TEST DEBT",
        "r1_r2": "no",
    },
    {
        "node_id": "tests/unit/runtime/security/test_p0_safety_8_retry_redelivery_authorization.py::test_plugin_default_side_effect_retry_safety_is_single_attempt",  # noqa: E501
        "a": "FAIL",
        "b": "FAIL",
        "c": "FAIL",
        "classification": "PRE-EXISTING TEST DEBT",
        "r1_r2": "no",
    },
    {
        "node_id": "tests/unit/runtime/security/test_p0_safety_8_retry_redelivery_authorization.py::test_idempotency_key_preserved_across_retry_attempts",  # noqa: E501
        "a": "FAIL",
        "b": "FAIL",
        "c": "FAIL",
        "classification": "PRE-EXISTING TEST DEBT",
        "r1_r2": "no",
    },
    {
        "node_id": "tests/unit/runtime/security/test_sec_ent.py::test_resolve_encryptor_uses_valid_secrets_store",
        "a": "FAIL",
        "b": "FAIL",
        "c": "FAIL",
        "classification": "PRE-EXISTING TEST DEBT",
        "r1_r2": "no",
    },
    {
        "node_id": "tests/unit/runtime/security/test_sec_ent.py::test_resolve_encryptor_fails_closed_on_resolution_error",  # noqa: E501
        "a": "FAIL",
        "b": "FAIL",
        "c": "FAIL",
        "classification": "PRE-EXISTING TEST DEBT",
        "r1_r2": "no",
    },
    {
        "node_id": "tests/unit/runtime/security/test_sec_ent.py::test_resolve_encryptor_fails_closed_on_conformance_error",  # noqa: E501
        "a": "FAIL",
        "b": "FAIL",
        "c": "FAIL",
        "classification": "PRE-EXISTING TEST DEBT",
        "r1_r2": "no",
    },
    {
        "node_id": "tests/unit/runtime/security/test_sec_ent.py::test_harness_envelope_encryptor_not_selected_by_resolver",  # noqa: E501
        "a": "FAIL",
        "b": "FAIL",
        "c": "FAIL",
        "classification": "PRE-EXISTING TEST DEBT",
        "r1_r2": "no",
    },
    {
        "node_id": "tests/unit/runtime/security/test_sec_ent.py::test_defense_middleware_blocks_cross_tenant_scope",
        "a": "FAIL",
        "b": "FAIL",
        "c": "FAIL",
        "classification": "PRE-EXISTING TEST DEBT",
        "r1_r2": "no",
    },
    {
        "node_id": "tests/unit/runtime/security/test_sec_ent.py::test_security_spine_counters_increment",
        "a": "FAIL",
        "b": "FAIL",
        "c": "FAIL",
        "classification": "PRE-EXISTING TEST DEBT",
        "r1_r2": "no",
    },
    {
        "node_id": "tests/unit/runtime/security/test_sec_planes_evol.py::test_defense_blocked_emits_platform_signal",
        "a": "FAIL",
        "b": "FAIL",
        "c": "FAIL",
        "classification": "PRE-EXISTING TEST DEBT",
        "r1_r2": "no",
    },
    {
        "node_id": "tests/unit/runtime/security/test_sec_planes_evol.py::test_encryption_denied_emits_platform_signal",
        "a": "FAIL",
        "b": "FAIL",
        "c": "FAIL",
        "classification": "PRE-EXISTING TEST DEBT",
        "r1_r2": "no",
    },
)


# Current status of the 15 node ids (ECS-S5-18 probe X1; DW1 re-run at HEAD): the
# files pass. Execution is not repeated here (about 85 s); resolution is asserted.
CTRL_X_SECURITY_CURRENT_STATUS: Final[str] = "PASS (historic failures resolved)"

_REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[4]


def _unresolved_node_ids(node_ids: list[str], root: Path = _REPO_ROOT) -> list[str]:
    missing: list[str] = []
    for node_id in node_ids:
        rel, _, func = node_id.partition("::")
        path = root / rel
        if not path.is_file():
            missing.append(node_id)
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        if func not in names:
            missing.append(node_id)
    return missing


def test_r2_sec_baseline_matrix_covers_fifteen_historic_failures() -> None:
    assert len(CTRL_X_SECURITY_FAILURE_MATRIX) == 15
    assert len({row["node_id"] for row in CTRL_X_SECURITY_FAILURE_MATRIX}) == 15
    # historic columns: failed at A, B and C
    assert all(row["a"] == row["b"] == row["c"] == "FAIL" for row in CTRL_X_SECURITY_FAILURE_MATRIX)
    assert all(row["classification"] == "PRE-EXISTING TEST DEBT" for row in CTRL_X_SECURITY_FAILURE_MATRIX)


def test_r2_sec_baseline_historic_node_ids_still_resolve_to_tests() -> None:
    ids = [row["node_id"] for row in CTRL_X_SECURITY_FAILURE_MATRIX]
    assert _unresolved_node_ids(ids) == []
    assert CTRL_X_SECURITY_CURRENT_STATUS.startswith("PASS")


def test_r2_sec_baseline_resolution_negative_control() -> None:
    ids = [row["node_id"] for row in CTRL_X_SECURITY_FAILURE_MATRIX]
    seeded_func = ids[0] + "_renamed"
    seeded_file = ids[1].replace(".py::", "_gone.py::")
    assert _unresolved_node_ids([seeded_func, seeded_file]) == [seeded_func, seeded_file]
