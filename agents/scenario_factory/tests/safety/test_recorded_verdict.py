# © Artur Czarnecki. All rights reserved.

"""SFS-W2-05: only a recorded, accepted report of this scope and tree passes."""

from __future__ import annotations

from pathlib import Path

import pytest

from agents.scenario_factory import contracts as c
from agents.scenario_factory.safety import (
    GateResult,
    GateStatus,
    RecordedSafetyGates,
    RecordedVerdict,
    SafetyGate,
    SafetyReport,
)
from agents.scenario_factory.tests.persistence.support import (
    FOREIGN_SCOPES,
    PRINCIPAL,
    SCENARIO,
    SCOPE,
    WORK_ITEM,
    Backend,
    Platform,
    open_scenario,
)

TREE = "sha256:" + "a" * 64
OTHER_TREE = "sha256:" + "b" * 64


def _report(status: GateStatus = GateStatus.PASSED, tree: str = TREE) -> SafetyReport:
    return SafetyReport(
        tree_digest=tree,
        results=tuple(
            GateResult(gate=gate, status=status, tree_digest=tree, findings=(), notes=()) for gate in SafetyGate
        ),
    )


def _backend(tmp_path: Path) -> Backend:
    backend = Platform("memory", tmp_path).open()
    open_scenario(backend.records)
    return backend


def _record(gates: RecordedSafetyGates, report: SafetyReport, *, minute: int = 1, tree: str = TREE) -> None:
    gates.record(
        SCOPE,
        report,
        package_tree_digest=tree,
        scenario_id=SCENARIO,
        work_item_id=WORK_ITEM,
        created_by=c.PrincipalRef.model_validate(PRINCIPAL),
        created_at=f"2026-01-01T00:{minute:02d}:00.000000Z",
    )


def _verdict(
    gates: RecordedSafetyGates, *, tenant_id: str = SCOPE.tenant_id, workspace_id: str = SCOPE.workspace_id, tree=TREE
) -> RecordedVerdict | None:
    return gates.verdict(tenant_id=tenant_id, workspace_id=workspace_id, scenario_id=SCENARIO, package_tree_digest=tree)


def test_an_accepted_report_is_read_back_as_passed(tmp_path: Path) -> None:
    gates = RecordedSafetyGates(_backend(tmp_path).records)
    _record(gates, _report())
    assert _verdict(gates) == RecordedVerdict(SCOPE.tenant_id, TREE, passed=True)


def test_no_record_means_the_gates_did_not_run(tmp_path: Path) -> None:
    gates = RecordedSafetyGates(_backend(tmp_path).records)
    _record(gates, _report())
    assert _verdict(gates, tree=OTHER_TREE) is None


def test_another_tenant_or_workspace_sees_no_pass(tmp_path: Path) -> None:
    gates = RecordedSafetyGates(_backend(tmp_path).records)
    _record(gates, _report())
    for scope in FOREIGN_SCOPES:
        verdict = _verdict(gates, tenant_id=scope.tenant_id, workspace_id=scope.workspace_id)
        assert verdict is None or not verdict.passed


@pytest.mark.parametrize("status", [GateStatus.FAILED, GateStatus.ERRORED])
def test_a_later_rejection_supersedes_a_pass(tmp_path: Path, status: GateStatus) -> None:
    gates = RecordedSafetyGates(_backend(tmp_path).records)
    _record(gates, _report())
    _record(gates, _report(status), minute=2)
    assert _verdict(gates) == RecordedVerdict(SCOPE.tenant_id, TREE, passed=False)


def test_a_pass_of_another_tree_cannot_be_recorded(tmp_path: Path) -> None:
    gates = RecordedSafetyGates(_backend(tmp_path).records)
    with pytest.raises(ValueError):
        _record(gates, _report(tree=OTHER_TREE))


def test_tampered_content_does_not_pass(tmp_path: Path) -> None:
    backend = _backend(tmp_path)
    gates = RecordedSafetyGates(backend.records)
    _record(gates, _report(GateStatus.FAILED))
    for key, stored in list(backend.content.objects.items()):
        backend.content.put(key, stored.body.replace(b"FAILED", b"PASSED"))
    assert _verdict(gates) == RecordedVerdict(SCOPE.tenant_id, TREE, passed=False)
