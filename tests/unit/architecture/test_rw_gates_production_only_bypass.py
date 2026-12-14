"""FRZ-PRD-08 gates: production-only bypass (NT-PRD-08-1) and CREATE provenance (NT-PRD-08-2).

A branch taken only in production mode must not skip a control: its body may not
consist solely of ``pass`` / ``continue`` / log calls / a permissive ``return``.

A ``create_work`` intent present in the provider invocation store (PIS) but bound by
no GCA record fails the provenance inventory (T-IGX-190-A).
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
)
from intergrax.contracts.external_work import (
    ExternalTaskCorrelation,
    ExternalWorkSnapshot,
    ExternalWorkStatus,
)
from intergrax.contracts.governed_external_work_create_follow_on import (
    GovernedExternalWorkCreateFollowOnRecordV1,
    compute_snapshot_content_digest,
)
from intergrax.contracts.provider_invocation import (
    ProviderInvocation,
    ProviderInvocationOutcome,
    ProviderInvocationStatus,
)
from intergrax.runtime.enterprise_reliability.sqlite_provider_invocation_store import (
    open_provider_invocation_store_at,
)
from tests.unit.architecture.rw_gates_scan_files import rglob_py
from tests.unit.contracts.test_governed_execution_result import _ger_v2

from external_contractor_adapter.side_effect_actions import ACTION_CREATE_EXTERNAL_WORK
from governed_contractor_application.host.sqlite_governed_external_work_host_store_bundle import (
    open_sqlite_governed_external_work_host_store_bundle_at,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO = Path(__file__).resolve().parents[3]
_PRODUCT_ROOTS = ("intergrax", "agents", "applications")
_PRODUCTION_FLAGS = ("production_mode", "is_production", "is_production_mode")
_STRICT_MEMBERS = ("ExecutionMode.STRICT",)


def _is_production_condition(test: ast.expr) -> bool:
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return any(_is_production_condition(value) for value in test.values)
    if isinstance(test, ast.Name):
        return test.id in _PRODUCTION_FLAGS
    if isinstance(test, ast.Attribute):
        return test.attr in _PRODUCTION_FLAGS
    if isinstance(test, ast.Call):
        return ast.unparse(test.func).split(".")[-1].lstrip("_").startswith("is_production")
    if isinstance(test, ast.Compare) and isinstance(test.ops[0], (ast.Eq, ast.Is)):
        return ast.unparse(test.comparators[0]) in _STRICT_MEMBERS
    return False


def _is_skip_statement(node: ast.stmt) -> bool:
    if isinstance(node, (ast.Pass, ast.Continue)):
        return True
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
        return ast.unparse(node.value.func).startswith(("logger.", "log.", "warnings."))
    if isinstance(node, ast.Return):
        value = node.value
        return value is None or isinstance(value, (ast.Constant, ast.Name, ast.List, ast.Tuple))
    return False


def _production_only_bypasses(path: str, source: str) -> Iterator[str]:
    for function in ast.walk(ast.parse(source)):
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for node in ast.walk(function):
            if (
                isinstance(node, ast.If)
                and _is_production_condition(node.test)
                and all(_is_skip_statement(item) for item in node.body)
            ):
                yield f"{path}::{function.name}"


def test_nt_prd_08_1_no_production_only_control_bypass() -> None:
    findings: set[str] = set()
    for root in _PRODUCT_ROOTS:
        for file in rglob_py(_REPO / root, _REPO):
            rel = file.relative_to(_REPO).as_posix()
            if "/tests/" in rel:
                continue
            source = file.read_text(encoding="utf-8-sig")
            if "production" in source or "ExecutionMode.STRICT" in source:
                findings.update(_production_only_bypasses(rel, source))
    assert sorted(findings) == []


@pytest.mark.parametrize(
    "condition",
    [
        "production_mode",
        "config.production_mode and unknown",
        "_is_production_environment(env)",
        "env.execution_mode is ExecutionMode.STRICT",
    ],
)
def test_nt_prd_08_1_gate_detects_seeded_bypass(condition: str) -> None:
    seeded = (
        "def check(env):\n"
        f"    if {condition}:\n"
        "        logger.warning('skipped')\n"
        "        return None\n"
        "    raise ValueError('control')\n"
    )
    assert list(_production_only_bypasses("applications/seeded.py", seeded))


_T0 = datetime(2026, 1, 1, tzinfo=UTC)


def _intent(invocation_id: str, operation: str = "create_work") -> ProviderInvocation:
    return ProviderInvocation(
        invocation_id=invocation_id,
        provider_id="provider-a",
        operation=operation,
        task_id=mint_task_id(),
        run_id=mint_run_id(),
        request_digest="sha256:" + "0" * 64,
        started_at=_T0,
        tenant_id="tenant-a",
    )


def _follow_on(create_invocation_id: str) -> GovernedExternalWorkCreateFollowOnRecordV1:
    task_id, run_id = mint_task_id(), mint_run_id()
    snapshot = ExternalWorkSnapshot(
        correlation=ExternalTaskCorrelation(
            task_id=str(task_id),
            run_id=str(run_id),
            provider_id="provider-a",
            external_task_id="ew-1",
        ),
        status=ExternalWorkStatus.QUOTE_AVAILABLE,
        created_at=_T0,
        updated_at=_T0,
    )
    return GovernedExternalWorkCreateFollowOnRecordV1(
        execution_id=mint_execution_id(),
        task_id=task_id,
        run_id=run_id,
        attempt_id=mint_attempt_id(),
        tenant_id="tenant-a",
        principal_id="principal-a",
        create_provider_invocation_id=create_invocation_id,
        snapshot=snapshot,
        snapshot_content_digest=compute_snapshot_content_digest(snapshot),
        recorded_at=_T0,
    )


def _histories(
    tmp_path: Path,
    intents: list[ProviderInvocation],
    follow_ons: tuple[GovernedExternalWorkCreateFollowOnRecordV1, ...] = (),
) -> tuple[Path, Path]:
    pis_db, gca_db = tmp_path / "pis.db", tmp_path / "gca.db"
    pis = open_provider_invocation_store_at(pis_db)
    for intent in intents:
        pis.put_invocation(intent)
    pis.close()
    gca = open_sqlite_governed_external_work_host_store_bundle_at(gca_db)
    for record in follow_ons:
        gca.bundle.execution_store.put_create_follow_on_record(record.execution_id, record)
    gca.close()
    return pis_db, gca_db


def _inventory(pis_db: Path, gca_db: Path) -> int:
    from scripts.qualification.pis_create_provenance_inventory import main

    return main(["--pis-db", str(pis_db), "--gca-db", str(gca_db)])


def test_nt_prd_08_2_pis_only_create_fails_provenance_inventory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pis_db, gca_db = _histories(tmp_path, [_intent("inv-legacy-no-outcome"), _intent("gca-pinv:orphan")])
    pis = open_provider_invocation_store_at(pis_db)
    pis.put_outcome(
        ProviderInvocationOutcome(
            invocation_id="inv-legacy-no-outcome",
            status=ProviderInvocationStatus.SUCCEEDED,
            completed_at=_T0,
            tenant_id="tenant-a",
        )
    )
    pis.put_invocation(_intent("inv-legacy-unknown"))
    pis.close()

    assert _inventory(pis_db, gca_db) == 1
    assert capsys.readouterr().out.split() == [
        "gca-pinv:orphan",
        "inv-legacy-no-outcome",
        "inv-legacy-unknown",
    ]


def test_nt_prd_08_2_bound_creates_and_other_operations_pass(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ger = _ger_v2(action=ACTION_CREATE_EXTERNAL_WORK)
    pis_db, gca_db = _histories(
        tmp_path,
        [ger.provider_invocation, _intent("inv-f02-bound"), _intent("inv-c", "cancel_work")],
        (_follow_on("inv-f02-bound"),),
    )
    gca = open_sqlite_governed_external_work_host_store_bundle_at(gca_db)
    gca.bundle.execution_store.put_result(ger)
    gca.close()

    assert _inventory(pis_db, gca_db) == 0
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("missing", ["pis.db", "gca.db"])
def test_nt_prd_08_2_unreadable_history_fails_without_creating_it(tmp_path: Path, missing: str) -> None:
    pis_db, gca_db = _histories(tmp_path, [])
    (tmp_path / missing).unlink()

    assert _inventory(pis_db, gca_db) == 2
    assert not (tmp_path / missing).exists()
