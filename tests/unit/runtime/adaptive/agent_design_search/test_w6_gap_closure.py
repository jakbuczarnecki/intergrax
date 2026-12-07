# © Artur Czarnecki. All rights reserved.

"""AHE-W6 gap closure: deployment states, workspace pointer, approvals, registration, rollback."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from intergrax.contracts.runtime_policy import PolicyAction
from intergrax.runtime.adaptive.agent_design_search.contracts import AgentCandidateStatus
from intergrax.runtime.adaptive.agent_design_search.promotion_approvals import (
    SQLitePromotionApprovalStore,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_contracts import (
    PromotionApproval,
    PromotionApprovalError,
    PromotionConflictError,
    PromotionEvidenceKind,
    PromotionStage,
    RollbackTrigger,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_owner_adapters import (
    EvaluationVerdict,
    ExecutionEffectObservation,
    OwnerPromotionEvidence,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_registration import (
    SQLiteAgentRegistrationStore,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_rollback_monitor import (
    ActivationHealthSignal,
    AdasRollbackMonitor,
    RollbackThresholds,
)
from intergrax.runtime.adaptive.contracts import ProfileArtifactType
from intergrax.runtime.adaptive.profile_pointer_store import (
    SQLiteProfileActivePointerStore,
    effective_active_pointer,
)
from tests.unit.runtime.adaptive.agent_design_search.test_w6_promotion import (
    _PRINCIPAL,
    _SCOPE,
    _activate,
    _World,
    _world,
)

pytestmark = pytest.mark.unit

_POINTER = {"task_class": "merge-lab", "artifact_type": ProfileArtifactType.ORCHESTRATION}


def _states(world: _World) -> list[AgentCandidateStatus]:
    history = world.bridge.archive.get_deployment_history(world.candidate_id, **_SCOPE)
    return [entry.status for entry in history]


def _registrations(world: _World, objective_id: str) -> list[tuple[str | None, str]]:
    scope = ("tenant-a", "ws-a", world.bridge.application_id, objective_id)
    return [(e.candidate_id, e.version_id) for e in world.bridge.registrations.history(scope)]


@pytest.mark.parametrize("durable", [False, True])
async def test_states_registration_and_workspace_pointer(tmp_path: Path, durable: bool) -> None:
    world = await _world(tmp_path if durable else None)
    if durable:
        store = SQLiteAgentRegistrationStore(tmp_path / "registrations.db")
        world.bridge = replace(world.bridge, registrations=store)
    activation = _activate(world)
    request = activation.request
    target = request.target_version_id

    tenant_pointer = world.pointers.get_pointer(tenant_id="tenant-a", **_POINTER)
    assert tenant_pointer is not None and tenant_pointer.active_version_id == "baseline-v1"
    other = effective_active_pointer(world.pointers, tenant_id="tenant-a", workspace_id="ws-b", **_POINTER)
    assert other is not None and other.active_version_id == "baseline-v1"
    assert world.active() == target
    baseline = world.versions.get("baseline-v1")
    assert baseline is not None and baseline.status.value != "retired"
    assert _registrations(world, request.objective_id) == [(world.candidate_id, target)]

    rolled = world.rollback(activation)
    assert world.rollback(activation) == rolled
    assert world.active() == "baseline-v1"
    assert _states(world) == [
        AgentCandidateStatus.SHADOW,
        AgentCandidateStatus.CANARY,
        AgentCandidateStatus.PROMOTED,
        AgentCandidateStatus.RETIRED,
    ]
    assert _registrations(world, request.objective_id) == [
        (world.candidate_id, target),
        (None, "baseline-v1"),
    ]


async def test_replay_reconciles_a_crash_before_the_journal_commit(tmp_path: Path) -> None:
    world = await _world(tmp_path)
    world.promote(PromotionStage.SHADOW)
    world.promote(PromotionStage.CANARY)
    journal = world.bridge.journal

    class _CrashingCommit:
        def __getattr__(self, name: str) -> object:
            return getattr(journal, name)

        def commit(self, *args: object, **kwargs: object) -> object:
            raise sqlite3.OperationalError("crash")

    request = world.request(PromotionStage.PRODUCTION)
    prior = dict(world.evidence.stages)
    crashing = replace(world.bridge, journal=_CrashingCommit())
    with pytest.raises(sqlite3.OperationalError):
        crashing.promote(_PRINCIPAL, request, prior_operations=prior)
    world.bridge.promote(_PRINCIPAL, request, prior_operations=prior)
    assert _states(world).count(AgentCandidateStatus.PROMOTED) == 1
    assert len(_registrations(world, request.objective_id)) == 1


def test_workspace_pointer_leaves_stored_tenant_pointers_readable(tmp_path: Path) -> None:
    store = SQLiteProfileActivePointerStore(tmp_path / "pointers.db")
    store.swap_active(
        tenant_id="tenant-a",
        new_active_version_id="v1",
        expected_active_version_id=None,
        **_POINTER,
    )
    with sqlite3.connect(tmp_path / "pointers.db") as conn:
        (payload,) = conn.execute("SELECT payload_json FROM profile_active_pointers").fetchone()
    assert "workspace_id" not in payload


async def test_durable_approvals_survive_restart_and_stay_revoked(tmp_path: Path) -> None:
    world = await _world()
    request = world.request(PromotionStage.SHADOW)
    approval = PromotionApproval(
        approval_id="governance-1",
        operation_id=request.operation_id,
        tenant_id="tenant-a",
        workspace_id="ws-a",
        approver_id="approver-a",
        expires_at=datetime.now(UTC) + timedelta(hours=1),
    )
    path = tmp_path / "approvals.db"
    store = SQLitePromotionApprovalStore(path)
    store.record(approval)
    store.record(approval)
    with pytest.raises(PromotionApprovalError, match="reused"):
        store.record(approval.model_copy(update={"approver_id": "approver-b"}))
    assert SQLitePromotionApprovalStore(path).approval_for(request) == approval
    other = request.model_copy(update={"workspace_id": "ws-b"})
    assert SQLitePromotionApprovalStore(path).approval_for(other) is None

    store.revoke("governance-1", tenant_id="tenant-a", workspace_id="ws-a")
    store.record(approval)  # re-delivery does not revive a revoked approval
    assert SQLitePromotionApprovalStore(path).approval_for(request) is None
    bridge = replace(world.bridge, authority=SQLitePromotionApprovalStore(path))
    with pytest.raises(PromotionApprovalError):
        bridge.promote(_PRINCIPAL, request)


@dataclass
class _Evaluation:
    def verdicts_for(self, request):  # type: ignore[no-untyped-def]
        return [
            EvaluationVerdict(
                kind=PromotionEvidenceKind.SHADOW_EVALUATION,
                tenant_id=request.tenant_id,
                workspace_id=request.workspace_id,
                candidate_id=request.candidate_id,
                evidence_bundle_digest=request.evidence_bundle_digest,
                stage_operation_id="stage-1",
                passed=True,
                evidence_ref="eval-1",
                issued_by="evaluation-owner",
            )
        ]


@dataclass
class _Execution:
    workspace_id: str = "ws-a"
    effects: int | None = 0

    def effects_for(self, request, *, stage_operation_id):  # type: ignore[no-untyped-def]
        return ExecutionEffectObservation(
            tenant_id=request.tenant_id,
            workspace_id=self.workspace_id,
            candidate_id=request.candidate_id,
            stage_operation_id=stage_operation_id,
            external_effects_observed=self.effects,
            execution_ref="run-1",
        )


@pytest.mark.parametrize(
    ("execution", "expected"),
    [(_Execution(), 0), (_Execution(effects=None), None), (_Execution(workspace_id="ws-b"), None)],
)
async def test_owner_adapter_keeps_unknown_effects_unknown(execution: _Execution, expected: int | None) -> None:
    world = await _world()
    evidence = OwnerPromotionEvidence(evaluation=_Evaluation(), execution=execution)
    (attestation,) = evidence.attestations_for(world.request(PromotionStage.SHADOW))
    assert attestation.external_effects_observed == expected
    assert attestation.issued_by == "evaluation-owner"


_LIMITS = RollbackThresholds(min_utility=0.5, max_regression_rate=0.1, max_cost=10.0)


@dataclass
class _Health:
    values: dict[str, object] | None

    def signal_for(self, **scope: str) -> ActivationHealthSignal | None:
        if self.values is None:
            return None
        return ActivationHealthSignal(**{**scope, "evidence_ref": "window-1", **self.values})


@pytest.mark.parametrize(
    ("values", "trigger"),
    [
        ({"utility": 0.4}, RollbackTrigger.UTILITY_BELOW_THRESHOLD),
        ({"regression_rate": 0.2}, RollbackTrigger.REGRESSION_ABOVE_THRESHOLD),
        ({"cost": 11.0}, RollbackTrigger.COST_ABOVE_BUDGET),
        ({"policy_violation": True, "utility": 0.1}, RollbackTrigger.POLICY_VIOLATION),
        ({"utility": 0.5, "regression_rate": 0.1, "cost": 10.0}, None),
        ({}, None),
        (None, None),
        ({"utility": 0.1, "workspace_id": "ws-b"}, None),
    ],
)
async def test_rollback_monitor(values: dict[str, object] | None, trigger: RollbackTrigger | None) -> None:
    world = await _world()
    activation = _activate(world)
    monitor = AdasRollbackMonitor(world.bridge, _Health(values), _LIMITS)
    result = monitor.check(_PRINCIPAL, activation_operation_id=activation.operation_id, **_SCOPE)
    if trigger is None:
        assert result is None
        assert world.active() == activation.request.target_version_id
    else:
        assert result is not None and result.rollback_trigger is trigger
        assert world.active() == "baseline-v1"


async def test_rollback_monitor_does_not_bypass_authorization() -> None:
    world = await _world()
    activation = _activate(world)
    world.policy.action = PolicyAction.DENY
    monitor = AdasRollbackMonitor(world.bridge, _Health({"utility": 0.0}), _LIMITS)
    with pytest.raises(Exception) as refused:
        monitor.check(_PRINCIPAL, activation_operation_id=activation.operation_id, **_SCOPE)
    assert not isinstance(refused.value, PromotionConflictError)
    assert world.active() == activation.request.target_version_id
