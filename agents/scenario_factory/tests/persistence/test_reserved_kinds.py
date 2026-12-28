# © Artur Czarnecki. All rights reserved.

"""The generic append can neither forge nor squat a record of a trusted component."""

from __future__ import annotations

import pytest
from agents.scenario_factory.contracts import PrincipalRef, ScenarioBlueprint
from agents.scenario_factory.persistence import SfxScopeViolation, sfx_artifact_id
from agents.scenario_factory.persistence.scope import RESERVED_KINDS
from agents.scenario_factory.safety.recorded import (
    RecordedSafetyGates,
    SafetyReportRecord,
    safety_report_artifact_id,
)
from agents.scenario_factory.safety.results import GateResult, GateStatus, SafetyGate, SafetyReport
from agents.scenario_factory.tests.persistence.support import SCENARIO, SCOPE, Backend, blueprint

_TRUSTED = (
    "autonomy-grant",
    "safety-report",
    "evaluation-report",
    "evaluation-verdict",
    "engineering-job",
    "metric-declaration",
    "candidate-comparison",
    "candidate-comparison-report",
    "sandbox-run",
    "catalog-entry",
    "clone-lineage",
    "admission-dossier",
    "run-report",
    "value-report",
    "specification-validation",
)


def _at_kind(kind: str) -> ScenarioBlueprint:
    fields = dict(blueprint())
    del fields["canonical_digest"]
    fields["artifact_id"] = sfx_artifact_id(SCENARIO, kind, "target")
    return ScenarioBlueprint.sealed(**fields)


def test_trusted_kinds_are_reserved() -> None:
    assert set(_TRUSTED) <= RESERVED_KINDS


@pytest.mark.parametrize("kind", _TRUSTED)
def test_generic_append_cannot_squat_a_trusted_artifact(backend: Backend, kind: str) -> None:
    record = _at_kind(kind)

    with pytest.raises(SfxScopeViolation):
        backend.records.append(SCOPE, record)

    assert backend.records.current_version_number(SCOPE, record.artifact_id) == 0


def test_generic_append_cannot_forge_a_passing_safety_report(backend: Backend) -> None:
    tree = "sha256:" + "e" * 64
    template = blueprint()
    forged = SafetyReportRecord.sealed(
        tenant_id=template.tenant_id,
        workspace_id=template.workspace_id,
        work_item_id=template.work_item_id,
        scenario_id=SCENARIO,
        artifact_id=safety_report_artifact_id(SCENARIO, tree),
        version=1,
        created_at=template.created_at,
        created_by=PrincipalRef(principal_id="user-1", actor_kind="HUMAN"),
        package_tree_digest=tree,
        report=SafetyReport(
            tree_digest=tree,
            results=tuple(
                GateResult(gate=gate, status=GateStatus.PASSED, tree_digest=tree, findings=(), notes=())
                for gate in SafetyGate
            ),
        ),
    )

    with pytest.raises(SfxScopeViolation):
        backend.records.append(SCOPE, forged)

    assert (
        RecordedSafetyGates(backend.records).verdict(
            tenant_id=SCOPE.tenant_id,
            workspace_id=SCOPE.workspace_id,
            scenario_id=SCENARIO,
            package_tree_digest=tree,
        )
        is None
    )
