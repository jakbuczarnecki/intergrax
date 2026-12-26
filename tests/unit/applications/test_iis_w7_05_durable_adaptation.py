# © Artur Czarnecki. All rights reserved.

"""IIS-W7-05 — a Governance stage approval gates AHI apply and survives a restart."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from intergrax.applications._shared.durable_adaptation_approval_wiring import (
    wire_durable_adaptation_approval,
)
from intergrax.integrations.contracts.base import IntegrationConfigurationError
from intergrax.runtime.adaptive.adaptation_executor import AdaptationExecutor
from intergrax.runtime.adaptive.adaptation_models import (
    AdaptationEngineRunResult,
    AdaptationProposalCandidate,
    AdaptationProposalPackage,
)
from intergrax.runtime.adaptive.contracts import ProfileArtifactType, ProfileVersionDraft
from intergrax.runtime.adaptive.policy_learning_approval import PolicyLearningApprovalRequiredError
from intergrax.runtime.adaptive.profile_lifecycle import ProfileVersionLifecycleManager
from intergrax.runtime.adaptive.profile_mutation_store import SQLiteAdaptiveProfileMutationStore
from intergrax.runtime.adaptive.profile_pointer_store import SQLiteProfileActivePointerStore
from intergrax.runtime.adaptive.profile_version_store import (
    InMemoryProfileVersionStore,
    SQLiteProfileVersionStore,
)
from intergrax.runtime.adaptive.promotion_authority import ProposalStoreIssuedLedger
from intergrax.runtime.adaptive.proposal_store import InMemoryProposalStore, SQLiteProposalStore
from intergrax.runtime.architecture.adaptive_governance import (
    AdaptiveAuthorityLevel,
    AdaptiveLoopEnvelope,
    AdaptiveLoopGateResult,
    AdaptiveLoopKind,
    AdaptiveLoopProposal,
)
from intergrax.runtime.governance.contracts.stage_approval import (
    StageApprovalError,
    StageApprovalScope,
    StageApprovalStage,
)
from intergrax.runtime.governance.sqlite_stage_approval_store import SQLiteStageApprovalStore
from tests.unit.runtime.adaptive.promotion_support import EVIDENCE

pytestmark = [pytest.mark.unit]

_TENANT = "tenant_a"
_TASK = "echo.basic"
_ENGINE = "policy_engine"
_APPROVER = "owner:alice"
_ARTIFACT = ProfileArtifactType.RAG


class _Host:
    """Durable stores over files; every instance stands for one process lifetime."""

    def __init__(self, root: Path) -> None:
        self.approvals = SQLiteStageApprovalStore(str(root / "approvals.db"))
        self.proposals = SQLiteProposalStore(root / "proposals.db")
        self.versions = SQLiteProfileVersionStore(root / "profiles.db")
        self.pointers = SQLiteProfileActivePointerStore(root / "profiles.db")
        self.mutations = SQLiteAdaptiveProfileMutationStore(root / "profiles.db")

    def adapter(self, scope: StageApprovalScope, reference: str):
        return wire_durable_adaptation_approval(
            approval_store=self.approvals,
            proposal_store=self.proposals,
            profile_version_store=self.versions,
            scope=scope,
            reference=reference,
            task_class=_TASK,
        )

    def executor(self, approval_store=None) -> AdaptationExecutor:
        return AdaptationExecutor(
            profile_store=self.versions,
            pointer_store=self.pointers,
            lifecycle_manager=ProfileVersionLifecycleManager(self.versions),
            mutation_store=self.mutations,
            approval_store=approval_store,
            issued_ledger=ProposalStoreIssuedLedger(self.proposals),
            evidence_store=EVIDENCE,
        )

    def propose(self, proposal_id: str, version_id: str) -> AdaptationProposalPackage:
        envelope = AdaptiveLoopEnvelope(
            loop_id=f"loop-{proposal_id}",
            kind=AdaptiveLoopKind.POLICY_LEARNING,
            max_iterations=5,
            max_delta_percent=10.0,
            authority=AdaptiveAuthorityLevel.RECOMMEND,
            requires_human_approval=True,
            cooldown_seconds=3600,
        )
        package = AdaptationProposalPackage(
            proposal_id=proposal_id,
            candidate=AdaptationProposalCandidate(
                loop_id=envelope.loop_id,
                source_engine=_ENGINE,
                proposal=AdaptiveLoopProposal(
                    envelope=envelope,
                    proposed_change_summary="s",
                    human_approver_id=_APPROVER,
                ),
                profile_draft=ProfileVersionDraft(
                    version_id=version_id,
                    artifact_type=_ARTIFACT,
                    artifact_payload={"v": version_id},
                ),
            ),
            envelope_gate=AdaptiveLoopGateResult(loop_id=envelope.loop_id, passed=True),
            passed_all_gates=True,
            capability_gate_passed=True,
            golden_scenario_gate_passed=True,
        )
        self.proposals.append_run(AdaptationEngineRunResult(tenant_id=_TENANT, task_class=_TASK, packages=[package]))
        self.executor().shadow(package, tenant_id=_TENANT, task_class=_TASK)
        return package


def _scope(version_id: str, **changes: object) -> StageApprovalScope:
    values: dict[str, object] = {
        "tenant_id": _TENANT,
        "workspace_id": "ws-1",
        "artifact_id": _ARTIFACT.value,
        "version_id": version_id,
        "stage": StageApprovalStage.PRODUCTION,
    }
    values.update(changes)
    return StageApprovalScope.model_validate(values)


def _grant(host: _Host, scope: StageApprovalScope, **kwargs: object) -> str:
    return host.approvals.grant(
        scope,
        approver_id=str(kwargs.pop("approver_id", _APPROVER)),
        requested_by="owner:bob",
        **kwargs,
    ).reference


def _apply(executor: AdaptationExecutor, package: AdaptationProposalPackage, *, expected: str | None):
    assert package.candidate.profile_draft is not None
    return executor.apply(
        package,
        tenant_id=_TENANT,
        task_class=_TASK,
        version_id=package.candidate.profile_draft.version_id,
        expected_active_version_id=expected,
    )


def test_approval_and_rollback_identity_survive_restart(tmp_path: Path) -> None:
    host = _Host(tmp_path)
    base = host.propose("p0", "v0")
    base_ref = _grant(host, _scope("v0"))
    _apply(host.executor(host.adapter(_scope("v0"), base_ref)), base, expected=None)
    candidate = host.propose("p1", "v1")
    reference = _grant(host, _scope("v1"))

    reopened = _Host(tmp_path)
    executor = reopened.executor(reopened.adapter(_scope("v1"), reference))
    applied = _apply(executor, candidate, expected="v0")
    restored = (
        _Host(tmp_path)
        .executor()
        .rollback(
            tenant_id=_TENANT,
            task_class=_TASK,
            artifact_type=_ARTIFACT,
            expected_active_version_id="v1",
        )
    )

    assert applied.previous_version_id == "v0"
    assert restored.restored_version_id == "v0"


def test_approval_matches_only_its_exact_proposal_and_version(tmp_path: Path) -> None:
    host = _Host(tmp_path)
    host.propose("p1", "v1")
    host.propose("p2", "v2")
    reference = _grant(host, _scope("v1"))

    assert host.adapter(_scope("v1"), reference).is_approved("p1", tenant_id=_TENANT)
    assert not host.adapter(_scope("v1"), reference).is_approved("p2", tenant_id=_TENANT)
    assert not host.adapter(_scope("v2"), reference).is_approved("p2", tenant_id=_TENANT)


@pytest.mark.parametrize(
    "granted",
    [
        {"tenant_id": "tenant_b"},
        {"workspace_id": "ws-2"},
        {"stage": StageApprovalStage.CANARY},
    ],
)
def test_approval_of_another_scope_is_refused(tmp_path: Path, granted: dict[str, object]) -> None:
    host = _Host(tmp_path)
    package = host.propose("p1", "v1")
    reference = _grant(host, _scope("v1", **granted))

    with pytest.raises(PolicyLearningApprovalRequiredError):
        _apply(host.executor(host.adapter(_scope("v1"), reference)), package, expected=None)


def test_forged_and_expired_approval_are_refused(tmp_path: Path) -> None:
    host = _Host(tmp_path)
    host.propose("p1", "v1")
    expired = _grant(
        host,
        _scope("v1"),
        now=datetime.now(UTC) - timedelta(hours=2),
        timeout=timedelta(hours=1),
    )

    assert not host.adapter(_scope("v1"), "forged").is_approved("p1", tenant_id=_TENANT)
    assert not host.adapter(_scope("v1"), expired).is_approved("p1", tenant_id=_TENANT)


def test_self_approval_is_refused(tmp_path: Path) -> None:
    host = _Host(tmp_path)
    host.propose("p1", "v1")

    with pytest.raises(StageApprovalError):
        _grant(host, _scope("v1"), approver_id="owner:bob")
    engine = _grant(host, _scope("v1"), approver_id=_ENGINE)
    assert not host.adapter(_scope("v1"), engine).is_approved("p1", tenant_id=_TENANT)


def test_replayed_promotion_is_refused(tmp_path: Path) -> None:
    host = _Host(tmp_path)
    package = host.propose("p1", "v1")
    executor = host.executor(host.adapter(_scope("v1"), _grant(host, _scope("v1"))))
    _apply(executor, package, expected=None)

    with pytest.raises(ValueError, match="shadow or canary"):
        _apply(executor, package, expected="v1")


@pytest.mark.parametrize(
    "replaced",
    [
        {"proposal_store": InMemoryProposalStore()},
        {"profile_version_store": InMemoryProfileVersionStore()},
        {"scope": _scope("v1", stage=StageApprovalStage.SHADOW)},
        {"reference": " "},
    ],
)
def test_non_durable_or_incomplete_setup_is_refused(tmp_path: Path, replaced: dict[str, object]) -> None:
    host = _Host(tmp_path)
    arguments: dict[str, object] = {
        "approval_store": host.approvals,
        "proposal_store": host.proposals,
        "profile_version_store": host.versions,
        "scope": _scope("v1"),
        "reference": "r",
        "task_class": _TASK,
    }

    with pytest.raises(IntegrationConfigurationError):
        wire_durable_adaptation_approval(**{**arguments, **replaced})


def test_adapter_records_nothing(tmp_path: Path) -> None:
    adapter = _Host(tmp_path).adapter(_scope("v1"), "r")

    with pytest.raises(StageApprovalError):
        adapter.record_approval("p1", tenant_id=_TENANT, approver_id=_APPROVER)
    with pytest.raises(StageApprovalError):
        adapter.clear()
