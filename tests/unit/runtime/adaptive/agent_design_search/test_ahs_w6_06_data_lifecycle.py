# © Artur Czarnecki. All rights reserved.

"""AHS-W6-06 / ADAS-90.1, 90.3, 90.4: one authorized and audited service over the ADAS stores."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from intergrax.contracts.agent_run import RequestIdentity
from intergrax.contracts.control_plane_mutation import ControlPlaneMutationRequest
from intergrax.contracts.runtime_policy import PolicyAction, PolicyDecision
from intergrax.memory.contracts.experience_consent import ExperienceEnvironment
from intergrax.runtime.adaptive.agent_design_search.adaptive_stopping import AdasTrialObservation
from intergrax.runtime.adaptive.agent_design_search.archive import (
    AdasRetentionPolicy,
    AgentCandidateDeploymentState,
    InMemoryAgentDesignArchive,
)
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AgentCandidateStatus,
    SearchSelectionOutcome,
)
from intergrax.runtime.adaptive.agent_design_search.data_authorization import (
    AdasDataAction,
    AdasDataAuthorization,
)
from intergrax.runtime.adaptive.agent_design_search.data_lifecycle import (
    AdasDataLifecycleEvent,
    AdasDataLifecycleRefused,
    AdasDataLifecycleService,
    AdasDataOperationAuthorizer,
    AdasDataPhase,
    AdasDataStores,
    AdasStoreStatus,
)
from intergrax.runtime.adaptive.agent_design_search.data_lifecycle_composition import (
    AdasDataLifecycleCompositionError,
    compose_lab_adas_data_lifecycle,
)
from intergrax.runtime.adaptive.agent_design_search.experience_usage import (
    ExperienceUsageRecord,
    InMemoryExperienceUsageJournal,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_allocation import AdasAllocation
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import AdasExperimentScope
from intergrax.runtime.adaptive.agent_design_search.promotion_contracts import (
    AgentCandidatePromotionRequest,
    PromotionOperation,
    PromotionOperationState,
    PromotionStage,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_journal import SQLitePromotionOperationJournal
from intergrax.runtime.adaptive.agent_design_search.search_budget_store import SQLiteAdasSearchBudgetStore
from intergrax.runtime.adaptive.agent_design_search.search_envelope import AdasSearchEnvelope
from intergrax.runtime.adaptive.agent_design_search.selection_report import SQLiteSelectionReportStore
from intergrax.runtime.adaptive.agent_design_search.shared_selection import (
    SelectionRunScope,
    UnevaluatedCandidate,
    persist_search_run_report,
    select_search_run,
)
from intergrax.runtime.adaptive.agent_design_search.sqlite_archive import SQLiteAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.sqlite_experience_usage_journal import (
    SQLiteExperienceUsageJournal,
)
from intergrax.runtime.adaptive.agent_design_search.sqlite_trial_journal import SQLiteAdasTrialJournal
from intergrax.runtime.adaptive.agent_design_search.stage_records import (
    AdasStageRecord,
    AdasStageStatus,
    InMemoryAdasStageRecordStore,
    SQLiteAdasStageRecordStore,
)
from intergrax.runtime.adaptive.agent_design_search.w2_store import (
    SQLiteW2Store,
    W2ResourceAccounting,
    W2SearchResult,
)
from intergrax.runtime.adaptive.contracts import ProfileArtifactType
from intergrax.runtime.governance.control_plane_mutation_authorization import (
    ControlPlaneMutationAuthorizationBoundary,
)
from tests.unit.runtime.adaptive.agent_design_search.test_ahs_w3_04_selection_robustness import TUNING
from tests.unit.runtime.adaptive.agent_design_search.test_contracts import sample_evaluation_mapping, sample_record

pytestmark = pytest.mark.unit

_WRITTEN = datetime(2026, 1, 1, tzinfo=UTC)
_NOW = _WRITTEN + timedelta(days=31)
_POLICY = AdasRetentionPolicy(maximum_age={"keep-30d": timedelta(days=30)})
_OWN = ("tenant-a", "ws-a")
_FOREIGN = ("tenant-a", "ws-b")
_ADMIN = RequestIdentity(tenant_id="tenant-a", user_id="admin")


class _Policy:
    def __init__(self, action: PolicyAction = PolicyAction.ALLOW) -> None:
        self.action = action
        self.requests: list[ControlPlaneMutationRequest] = []

    def evaluate(self, request: ControlPlaneMutationRequest) -> PolicyDecision:
        self.requests.append(request)
        return PolicyDecision(action=self.action, reason="test", policy_rule_id="test.data")


class _Sink:
    def __init__(self, fail_on: AdasDataPhase | None = None) -> None:
        self.events: list[AdasDataLifecycleEvent] = []
        self.fail_on = fail_on

    def emit(self, event: AdasDataLifecycleEvent) -> None:
        if event.phase is self.fail_on:
            raise RuntimeError("audit store is down")
        self.events.append(event)


def issued(
    action: AdasDataAction,
    tenant_id: str = "tenant-a",
    workspace_id: str = "ws-a",
    candidate_id: str | None = None,
) -> AdasDataAuthorization:
    """A genuine authorization: a real authorizer over a control plane that allows."""
    authorizer = AdasDataOperationAuthorizer(
        control_plane=ControlPlaneMutationAuthorizationBoundary(evaluator=_Policy()), events=_Sink()
    )
    principal = RequestIdentity(tenant_id=tenant_id, user_id="admin")
    return authorizer.authorize(action, principal, tenant_id, workspace_id, "test-op", candidate_id)


class _Host:
    def __init__(self, root: Path) -> None:
        self.archive = SQLiteAgentDesignArchive(root / "archive.db")
        self.stages = SQLiteAdasStageRecordStore(root / "stages.db")
        self.budget = SQLiteAdasSearchBudgetStore(root / "budget.db")
        self.w2 = SQLiteW2Store(root / "w2.db")
        self.trials = SQLiteAdasTrialJournal(root / "trials.db")
        self.usage = SQLiteExperienceUsageJournal(root / "usage.db")
        self.sink = _Sink()
        self.policy = _Policy()
        self.placed: dict[str, dict[str, Any]] = {}

    def service(self, **stores: Any) -> AdasDataLifecycleService:
        values: dict[str, Any] = {
            "archive": self.archive,
            "stage_records": self.stages,
            "budget": self.budget,
            "w2": self.w2,
            "trial_journal": self.trials,
            "usage_journal": self.usage,
            "selection_reports": None,
            "promotion_journal": None,
            **stores,
        }
        return AdasDataLifecycleService(
            stores=AdasDataStores(**values),
            control_plane=ControlPlaneMutationAuthorizationBoundary(evaluator=self.policy),
            events=self.sink,
            retention_policy=_POLICY,
            clock=lambda: _NOW,
        )

    def seed(
        self,
        run: str,
        candidate: str,
        scope: tuple[str, str] = _OWN,
        *,
        written: datetime = _WRITTEN,
        finished: bool = True,
    ) -> None:
        """One run with a row in every store."""
        tenant, workspace = scope
        ids = {"tenant_id": tenant, "workspace_id": workspace}
        record = sample_record(candidate_id=candidate)
        self.placed[candidate] = {
            **ids,
            "envelope": record.envelope.model_copy(update={**ids, "retention_policy": "keep-30d"}),
            "search_run_id": run,
            "created_at": written,
        }
        self.archive.append_candidate_snapshot(
            record.model_copy(update=self.placed[candidate]), tenant_id=tenant, workspace_id=workspace
        )
        statuses = [AdasStageStatus.STARTED, *([AdasStageStatus.COMPLETED] if finished else [])]
        for status in statuses:
            self.stages.append(
                AdasStageRecord(
                    search_run_id=run,
                    objective_id="obj-1",
                    stage="selection",
                    occurrence=0,
                    status=status,
                    input_digest="d",
                    started_at=written,
                    tenant_id=tenant,
                    workspace_id=workspace,
                )
            )
        experiment = AdasExperimentScope(tenant, workspace, "scope/lab")
        envelope = AdasSearchEnvelope(
            tokens=1.0, cost=1.0, deadline_at=_NOW - timedelta(days=1), parallelism=1, executions=1, candidates=1
        )
        self.budget.declare(experiment, run, envelope, now=written)
        self.w2.append_search_result(
            W2SearchResult(
                search_run_id=run,
                objective_id="obj-1",
                status="completed",
                selection_outcome=SearchSelectionOutcome.RETAIN_BASELINE,
                stop_reason="done",
                resource_accounting=W2ResourceAccounting(
                    tokens_consumed=None, monetary_consumed=None, root_executions_consumed=0
                ),
                tenant_id=tenant,
                workspace_id=workspace,
            )
        )
        self.trials.record(experiment, AdasTrialObservation(candidate_id=candidate, gate_passed=True))
        self.trials.record_allocation(experiment, run, AdasAllocation(justifications=(), stop_reason=None, detail=""))
        self.usage.record(
            ExperienceUsageRecord(
                objective_id="obj-1",
                search_run_id=run,
                candidate_id=candidate,
                retrieved_experience_ids=(),
                used_experience_ids=(),
                blocking_experience_ids=(),
                truncated=False,
                recorded_at=written,
                tenant_id=tenant,
                workspace_id=workspace,
            )
        )

    def evaluate(self, candidate: str) -> None:
        """Bring a seeded candidate to the status a deployment needs."""
        placed = self.placed[candidate]
        ids = {"tenant_id": placed["tenant_id"], "workspace_id": placed["workspace_id"]}
        passed = sample_record(
            candidate_id=candidate,
            sequence=1,
            status=AgentCandidateStatus.STATIC_GATE_PASSED,
            static_gate_result={"passed": True},
        )
        evaluated = sample_record(
            candidate_id=candidate,
            sequence=2,
            status=AgentCandidateStatus.EVALUATED,
            static_gate_result={"passed": True},
            evaluation_result=sample_evaluation_mapping(passed=True),
        )
        for record in (passed, evaluated):
            self.archive.append_candidate_snapshot(record.model_copy(update=placed), **ids)

    def rows(self, run: str, scope: tuple[str, str] = _OWN) -> tuple[int, ...]:
        """(stage, budget, w2, allocation, usage) rows of one run."""
        tenant, workspace = scope
        ids = {"tenant_id": tenant, "workspace_id": workspace}
        experiment = AdasExperimentScope(tenant, workspace, "scope/lab")
        return (
            len(self.stages.records(search_run_id=run, **ids)),
            int(self.budget.read(experiment, run, accounting=object(), now=_NOW) is not None),  # type: ignore[arg-type]
            int(self.w2.get_search_result(run, **ids) is not None),
            len(self.trials.allocations(experiment, run)),
            len(self.usage.for_search(search_run_id=run, **ids)),
        )

    def trial_ids(self, scope: tuple[str, str] = _OWN) -> set[str]:
        experiment = AdasExperimentScope(*scope, "scope/lab")
        return {trial.candidate_id for trial in self.trials.history(experiment)}


_KEPT = (2, 1, 1, 1, 1)
_GONE = (0, 0, 0, 0, 0)


@pytest.fixture
def host(tmp_path: Path) -> _Host:
    return _Host(tmp_path)


def _purge(service: AdasDataLifecycleService, active: frozenset[str] = frozenset(), operation: str = "op-1"):
    return service.purge(
        principal=_ADMIN,
        tenant_id=_OWN[0],
        workspace_id=_OWN[1],
        operation_id=operation,
        active_search_run_ids=active,
    )


def _hold(service: AdasDataLifecycleService, candidate: str):
    return service.place_legal_hold(
        candidate, principal=_ADMIN, tenant_id=_OWN[0], workspace_id=_OWN[1], operation_id="hold-1"
    )


def test_purge_removes_one_scope_from_every_store_and_leaves_a_foreign_one(host: _Host) -> None:
    host.seed("run-1", "c-1")
    host.seed("run-1", "c-f", _FOREIGN)

    report = _purge(host.service())

    assert report.failed_stores == ()
    assert host.rows("run-1") == _GONE
    assert host.trial_ids() == set()
    assert host.rows("run-1", _FOREIGN) == _KEPT
    assert host.trial_ids(_FOREIGN) == {"c-f"}
    assert any("adas_budget_executions" in item for item in report.retained_by_other_owners)


def test_a_held_run_stays_whole_until_released(host: _Host) -> None:
    host.seed("run-held", "c-held")
    host.seed("run-held", "c-sibling")
    host.seed("run-2", "c-2")
    service = host.service()
    assert _hold(service, "c-held").changed

    report = _purge(service)

    assert report.held_search_run_ids == ("run-held",)
    assert host.rows("run-held")[:3] == (2, 1, 1)
    assert host.rows("run-2") == _GONE
    assert host.trial_ids() == {"c-held", "c-sibling"}

    # The sibling left the archive in the first purge; a repeat still keeps its trial.
    _purge(service, operation="op-2")
    assert host.trial_ids() == {"c-held", "c-sibling"}

    service.release_legal_hold(
        "c-held", principal=_ADMIN, tenant_id=_OWN[0], workspace_id=_OWN[1], operation_id="release-1"
    )
    _purge(service, operation="op-3")
    assert host.rows("run-held") == _GONE
    assert host.trial_ids() == set()


class _Broken:
    def purge_scope(self, *args: object, **kwargs: object) -> int:
        raise OSError("disk")

    def open_search_run_ids(self, **kwargs: object) -> frozenset[str]:
        return frozenset()


@pytest.mark.parametrize("operation", ["compact", "purge"])
def test_a_repeat_after_a_crash_between_stores_finishes_the_job(host: _Host, operation: str) -> None:
    host.seed("run-1", "c-1")
    crashed = host.service(w2=_Broken())
    request = {
        "principal": _ADMIN,
        "tenant_id": _OWN[0],
        "workspace_id": _OWN[1],
        "operation_id": "op-1",
        "active_search_run_ids": frozenset(),
    }

    first = getattr(crashed, operation)(**request)
    assert first.failed_stores == ("w2_records",)
    assert host.rows("run-1") == (0, 0, 1, 0, 0)

    second = getattr(host.service(), operation)(**request)
    assert second.failed_stores == ()
    assert host.rows("run-1") == _GONE
    assert host.trial_ids() == set()


def test_an_archive_failure_removes_nothing_elsewhere(host: _Host) -> None:
    host.seed("run-1", "c-1")

    class _BrokenArchive:
        def purge_scope(self, **kwargs: object) -> None:
            raise OSError("disk")

    report = _purge(host.service(archive=_BrokenArchive()))

    assert report.failed_stores[0] == "archive"
    assert {item.status for item in report.outcomes[1:]} <= {AdasStoreStatus.SKIPPED, AdasStoreStatus.NOT_CONFIGURED}
    assert host.rows("run-1") == _KEPT


def test_compaction_removes_only_expired_runs_and_an_unknown_rule_keeps_the_data(host: _Host) -> None:
    host.seed("run-old", "c-old")
    host.seed("run-young", "c-young", written=_NOW)
    request = {"principal": _ADMIN, "tenant_id": _OWN[0], "workspace_id": _OWN[1]}

    unknown = host.service()
    object.__setattr__(unknown, "retention_policy", AdasRetentionPolicy())
    unknown.compact(operation_id="op-0", active_search_run_ids=frozenset(), **request)
    assert host.rows("run-old") == _KEPT

    host.service().compact(operation_id="op-1", active_search_run_ids=frozenset(), **request)

    assert host.rows("run-old") == _GONE
    assert host.rows("run-young") == _KEPT
    assert host.trial_ids() == {"c-young"}


def test_a_run_in_progress_is_not_touched(host: _Host) -> None:
    host.seed("run-named", "c-named")
    host.seed("run-done", "c-done")

    report = _purge(host.service(), frozenset({"run-named"}))

    assert report.in_progress_search_run_ids == ("run-named",)
    assert host.rows("run-named") == _KEPT
    assert host.rows("run-done") == _GONE
    assert "c-named" in host.trial_ids()


def test_an_open_stage_marks_a_run_as_running_until_its_deadline_passed(host: _Host) -> None:
    ids = {"tenant_id": _OWN[0], "workspace_id": _OWN[1]}
    host.stages.append(
        AdasStageRecord(
            search_run_id="run-open",
            objective_id="obj-1",
            stage="selection",
            occurrence=0,
            status=AdasStageStatus.STARTED,
            input_digest="d",
            started_at=_WRITTEN,
            tenant_id=_OWN[0],
            workspace_id=_OWN[1],
        )
    )
    assert _purge(host.service()).in_progress_search_run_ids == ("run-open",)
    assert len(host.stages.records(search_run_id="run-open", **ids)) == 1

    envelope = AdasSearchEnvelope(
        tokens=1.0, cost=1.0, deadline_at=_NOW - timedelta(days=1), parallelism=1, executions=1, candidates=1
    )
    host.budget.declare(AdasExperimentScope(*_OWN, "scope/lab"), "run-open", envelope, now=_WRITTEN)
    assert _purge(host.service(), operation="op-2").in_progress_search_run_ids == ()
    assert host.stages.records(search_run_id="run-open", **ids) == ()


@pytest.mark.parametrize(
    ("principal", "action"),
    [
        (_ADMIN, PolicyAction.DENY),
        (_ADMIN, PolicyAction.REQUIRE_HUMAN),
        (RequestIdentity(tenant_id="tenant-b", user_id="admin"), PolicyAction.ALLOW),
        (RequestIdentity(tenant_id="tenant-a"), PolicyAction.ALLOW),
    ],
)
def test_a_refused_caller_changes_nothing(host: _Host, principal: RequestIdentity, action: PolicyAction) -> None:
    host.seed("run-1", "c-1")
    host.policy.action = action
    service = host.service()
    request = {"principal": principal, "tenant_id": _OWN[0], "workspace_id": _OWN[1], "operation_id": "op-1"}

    for call in (
        lambda: service.purge(active_search_run_ids=frozenset(), **request),
        lambda: service.compact(active_search_run_ids=frozenset(), **request),
        lambda: service.place_legal_hold("c-1", **request),
        lambda: service.release_legal_hold("c-1", **request),
    ):
        with pytest.raises(AdasDataLifecycleRefused):
            call()

    assert host.rows("run-1") == _KEPT
    assert {event.phase for event in host.sink.events} <= {AdasDataPhase.REFUSED}


def test_every_operation_is_audited_without_evidence_content(host: _Host) -> None:
    host.seed("run-1", "c-1")
    service = host.service()
    _hold(service, "c-1")
    _purge(service)

    assert [(e.action.value, e.phase.value) for e in host.sink.events] == [
        ("place_legal_hold", "authorized"),
        ("place_legal_hold", "completed"),
        ("purge", "authorized"),
        ("purge", "completed"),
    ]
    assert "obj-1" not in "".join(event.model_dump_json() for event in host.sink.events)


def test_an_operation_that_cannot_be_audited_does_not_run(host: _Host) -> None:
    host.seed("run-1", "c-1")
    host.sink.fail_on = AdasDataPhase.AUTHORIZED
    with pytest.raises(RuntimeError, match="audit store"):
        _purge(host.service())
    assert host.rows("run-1") == _KEPT

    host.sink.fail_on = AdasDataPhase.COMPLETED
    assert not _purge(host.service()).completion_audited


def _state(candidate: str, status: AgentCandidateStatus) -> AgentCandidateDeploymentState:
    return AgentCandidateDeploymentState(
        candidate_id=candidate,
        tenant_id=_OWN[0],
        workspace_id=_OWN[1],
        status=status,
        operation_id=f"deploy-{status.value}",
        recorded_at=_WRITTEN,
    )


_PATHS = {
    "shadow": (AgentCandidateStatus.SHADOW,),
    "canary": (AgentCandidateStatus.SHADOW, AgentCandidateStatus.CANARY),
    "promoted": (AgentCandidateStatus.SHADOW, AgentCandidateStatus.CANARY, AgentCandidateStatus.PROMOTED),
}


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("status", ["shadow", "canary", "promoted"])
def test_a_purge_keeps_an_active_deployment_until_it_is_withdrawn(host: _Host, backend: str, status: str) -> None:
    if backend == "memory":
        host.archive = InMemoryAgentDesignArchive()  # type: ignore[assignment]
    host.seed("run-live", "c-live")
    host.seed("run-live", "c-sibling")
    host.seed("run-2", "c-2")
    host.evaluate("c-live")
    for step in _PATHS[status]:
        host.archive.append_deployment_state(_state("c-live", step))
    service = host.service()

    report = _purge(service)

    assert report.active_candidate_ids == ("c-live",)
    assert report.active_deployment_search_run_ids == ("run-live",)
    assert report.held_candidate_ids == ()
    assert report.held_search_run_ids == ()
    assert host.archive.get_latest_candidate_snapshot("c-live", tenant_id=_OWN[0], workspace_id=_OWN[1])
    assert host.rows("run-live")[:3] == (2, 1, 1)
    assert host.rows("run-2") == _GONE
    assert host.trial_ids() == {"c-live", "c-sibling"}

    host.archive.append_deployment_state(_state("c-live", AgentCandidateStatus.RETIRED))
    repeated = _purge(service, operation="op-2")

    assert repeated.active_candidate_ids == ()
    assert host.archive.get_latest_candidate_snapshot("c-live", tenant_id=_OWN[0], workspace_id=_OWN[1]) is None
    assert host.rows("run-live") == _GONE
    assert host.trial_ids() == set()


def test_compaction_keeps_the_whole_run_of_an_active_deployment(host: _Host) -> None:
    host.seed("run-live", "c-live")
    host.seed("run-live", "c-sibling")
    host.evaluate("c-live")
    host.archive.append_deployment_state(_state("c-live", AgentCandidateStatus.SHADOW))

    report = host.service().compact(
        principal=_ADMIN,
        tenant_id=_OWN[0],
        workspace_id=_OWN[1],
        operation_id="op-1",
        active_search_run_ids=frozenset(),
    )

    assert report.active_deployment_search_run_ids == ("run-live",)
    assert host.rows("run-live")[:3] == (2, 1, 1)
    assert host.trial_ids() == {"c-live", "c-sibling"}


@pytest.mark.parametrize("payload", ["not json", "{}", '{"schema_version": "adas_deployment_state.v999"}'])
def test_an_unreadable_deployment_entry_counts_as_active(host: _Host, tmp_path: Path, payload: str) -> None:
    host.seed("run-live", "c-live")
    host.evaluate("c-live")
    host.archive.append_deployment_state(_state("c-live", AgentCandidateStatus.SHADOW))
    connection = sqlite3.connect(tmp_path / "archive.db")
    with connection:
        connection.execute("UPDATE adas_deployment_states SET payload_json = ?", (payload,))
    connection.close()

    report = _purge(host.service())

    assert report.failed_stores == ()
    assert report.active_candidate_ids == ("c-live",)
    assert host.rows("run-live")[:3] == (2, 1, 1)


def test_in_memory_stores_purge_by_scope_and_held_run() -> None:
    stages = InMemoryAdasStageRecordStore()
    usage = InMemoryExperienceUsageJournal()
    for tenant, run in (("tenant-a", "run-1"), ("tenant-a", "run-2"), ("tenant-b", "run-1")):
        stages.append(
            AdasStageRecord(
                search_run_id=run,
                tenant_id=tenant,
                workspace_id="ws-a",
                objective_id="obj-1",
                stage="selection",
                occurrence=0,
                status=AdasStageStatus.STARTED,
                input_digest="d",
                started_at=_WRITTEN,
            )
        )
        usage.record(ExperienceUsageRecord(tenant, "ws-a", "obj-1", run, None, (), (), (), False, _WRITTEN))

    for store in (stages, usage):
        assert (
            store.purge_scope(
                "tenant-a",
                "ws-a",
                authorization=issued(AdasDataAction.PURGE),
                held_search_run_ids=frozenset({"run-2"}),
            )
            == 1
        )
    assert len(usage.for_search(tenant_id="tenant-a", workspace_id="ws-a", search_run_id="run-2")) == 1
    assert len(usage.for_search(tenant_id="tenant-b", workspace_id="ws-a", search_run_id="run-1")) == 1
    assert len(stages.records(tenant_id="tenant-b", workspace_id="ws-a", search_run_id="run-1")) == 1


def _operation(candidate: str, stage: PromotionStage) -> PromotionOperation:
    request = AgentCandidatePromotionRequest(
        stage=stage,
        tenant_id=_OWN[0],
        workspace_id=_OWN[1],
        task_class="merge-lab",
        artifact_type=ProfileArtifactType.ORCHESTRATION,
        objective_id="obj-1",
        candidate_id=candidate,
        evidence_bundle_id="bundle-1",
        evidence_bundle_digest="e" * 64,
        candidate_configuration_digest="c" * 64,
        baseline_version_id="baseline-v1",
        target_version_id=f"target-{candidate}",
        requested_by="operator-a",
        canary_traffic_percent=50.0 if stage is PromotionStage.CANARY else 0.0,
    )
    return PromotionOperation(
        operation_id=request.operation_id,
        request=request,
        state=PromotionOperationState.PENDING,
        approval_id="approval-1",
        approver_id="approver-a",
        recorded_at=_WRITTEN,
    )


@pytest.mark.parametrize("unfinished", ["pending", "unverified"])
def test_a_purge_keeps_the_candidate_of_an_unfinished_promotion(host: _Host, tmp_path: Path, unfinished: str) -> None:
    host.seed("run-live", "c-live")
    host.seed("run-2", "c-2")
    journal = SQLitePromotionOperationJournal(tmp_path / "journal.db")
    stage = PromotionStage.SHADOW if unfinished == "pending" else PromotionStage.PRODUCTION
    operation = journal.begin(_operation("c-live", stage))
    if unfinished == "unverified":
        journal.commit(operation.operation_id, tenant_id=_OWN[0], workspace_id=_OWN[1])
    service = host.service(promotion_journal=journal)

    report = _purge(service)

    assert report.active_candidate_ids == ("c-live",)
    assert host.rows("run-live")[:3] == (2, 1, 1)
    assert host.rows("run-2") == _GONE
    # The journal is the audit record: the purge only reads it.
    assert journal.get(operation.operation_id, tenant_id=_OWN[0], workspace_id=_OWN[1]) is not None

    if unfinished == "unverified":
        journal.record_verification(operation.operation_id, tenant_id=_OWN[0], workspace_id=_OWN[1], passed=True)
        _purge(service, operation="op-2")
        assert host.rows("run-live") == _GONE
        assert journal.get(operation.operation_id, tenant_id=_OWN[0], workspace_id=_OWN[1]) is not None


def test_compaction_covers_the_selection_reports_of_the_removed_runs_only(host: _Host, tmp_path: Path) -> None:
    reports = SQLiteSelectionReportStore(tmp_path / "reports.db")
    host.seed("run-old", "c-old")
    host.seed("run-young", "c-young", written=_NOW)
    for run in ("run-old", "run-young"):
        scope = SelectionRunScope(tenant_id=_OWN[0], workspace_id=_OWN[1], search_run_id=run, objective_id="obj-1")
        decision = select_search_run(
            scope=scope,
            dataset=TUNING,
            baseline=None,
            candidates=(),
            unevaluated=(UnevaluatedCandidate("gated-out", ("duplicate",)),),
        )
        persist_search_run_report(reports, decision.report)

    host.service(selection_reports=reports).compact(
        principal=_ADMIN,
        tenant_id=_OWN[0],
        workspace_id=_OWN[1],
        operation_id="op-1",
        active_search_run_ids=frozenset(),
    )

    assert reports.get_run(*_OWN, "run-old") is None
    assert reports.get_run(*_OWN, "run-young") is not None


def _lab_stores(host: _Host, tmp_path: Path, **changes: Any) -> AdasDataStores:
    values: dict[str, Any] = {
        "archive": host.archive,
        "stage_records": host.stages,
        "budget": host.budget,
        "w2": host.w2,
        "trial_journal": host.trials,
        "usage_journal": host.usage,
        "selection_reports": SQLiteSelectionReportStore(tmp_path / "reports.db"),
        "promotion_journal": SQLitePromotionOperationJournal(tmp_path / "journal.db"),
    }
    return AdasDataStores(**{**values, **changes})


def _compose_lifecycle(
    host: _Host, stores: AdasDataStores, environment: ExperienceEnvironment = ExperienceEnvironment.LAB
) -> AdasDataLifecycleService:
    return compose_lab_adas_data_lifecycle(
        stores=stores,
        control_plane=ControlPlaneMutationAuthorizationBoundary(evaluator=host.policy),
        events=host.sink,
        retention_policy=_POLICY,
        clock=lambda: _NOW,
        environment=lambda: environment,
    )


def test_the_lab_composition_deletes_nothing(host: _Host, tmp_path: Path) -> None:
    host.seed("run-1", "c-1")

    _compose_lifecycle(host, _lab_stores(host, tmp_path))

    assert host.rows("run-1") == _KEPT
    assert host.sink.events == []


def test_the_lab_composition_is_refused_outside_the_lab_and_on_volatile_stores(host: _Host, tmp_path: Path) -> None:
    with pytest.raises(AdasDataLifecycleCompositionError):
        _compose_lifecycle(host, _lab_stores(host, tmp_path), ExperienceEnvironment.PRODUCTION)
    for changes in (
        {"archive": InMemoryAgentDesignArchive()},
        {"usage_journal": InMemoryExperienceUsageJournal()},
        {"selection_reports": None},
        {"promotion_journal": None},
    ):
        with pytest.raises(AdasDataLifecycleCompositionError):
            _compose_lifecycle(host, _lab_stores(host, tmp_path, **changes))
