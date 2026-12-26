# © Artur Czarnecki. All rights reserved.

"""AHS-W6-06 / ADAS-90.5: no ADAS port returns or accepts foreign-scope data."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from intergrax.contracts.agent_run import RequestIdentity
from intergrax.memory.contracts.trusted_experience import (
    ExperienceAuthorizationDenied,
    ExperienceRetrievalQuery,
    ExperienceScope,
)
from intergrax.runtime.adaptive.agent_design_search.adaptive_stopping import AdasTrialObservation
from intergrax.runtime.adaptive.agent_design_search.archive import (
    AgentCandidateDeploymentState,
    AgentDesignArchive,
    AgentDesignArchiveError,
    AgentDesignArchiveScopeError,
    InMemoryAgentDesignArchive,
)
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AgentCandidateEvidenceBundle,
    AgentCandidateStatus,
    SearchSelectionOutcome,
    W1TerminalEvidenceOutcome,
    compute_evidence_bundle_digest,
)
from intergrax.runtime.adaptive.agent_design_search.evidence_export import (
    AdasEvidenceExportError,
    export_search_evidence,
)
from intergrax.runtime.adaptive.agent_design_search.experience_contracts import (
    ExperienceError,
    ExperiencePublicationDenied,
    ExperienceQualificationError,
)
from intergrax.runtime.adaptive.agent_design_search.experience_usage import (
    ExperienceUsageRecord,
    InMemoryExperienceUsageJournal,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_allocation import AdasAllocation
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import AdasExperimentScope
from intergrax.runtime.adaptive.agent_design_search.resource_economics import AdasEconomicReport
from intergrax.runtime.adaptive.agent_design_search.search_budget_store import (
    AdasSearchBudgetStoreError,
    SQLiteAdasSearchBudgetStore,
)
from intergrax.runtime.adaptive.agent_design_search.search_envelope import (
    AdasSearchEnvelope,
    build_search_budget_report,
)
from intergrax.runtime.adaptive.agent_design_search.selection_report import (
    InMemorySelectionReportStore,
    SQLiteSelectionReportStore,
)
from intergrax.runtime.adaptive.agent_design_search.sqlite_archive import SQLiteAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.sqlite_trial_journal import SQLiteAdasTrialJournal
from intergrax.runtime.adaptive.agent_design_search.stage_records import (
    AdasStageRecord,
    AdasStageRecordError,
    AdasStageStatus,
    InMemoryAdasStageRecordStore,
    SQLiteAdasStageRecordStore,
)
from intergrax.runtime.adaptive.agent_design_search.w2_store import (
    InMemoryW2Store,
    SQLiteW2Store,
    W2ResourceAccounting,
    W2SearchResult,
)
from tests.unit.runtime.adaptive.agent_design_search.test_ahs_w3_04_report_durability import _report as _run_report
from tests.unit.runtime.adaptive.agent_design_search.test_ahs_w3_04_selection_robustness import (
    TENANT,
)
from tests.unit.runtime.adaptive.agent_design_search.test_ahs_w3_04_selection_robustness import (
    _report as _selection_report,
)
from tests.unit.runtime.adaptive.agent_design_search.test_ahs_w6_06_export_authorisation import permitted_export
from tests.unit.runtime.adaptive.agent_design_search.test_contracts import sample_record
from tests.unit.runtime.adaptive.agent_design_search.test_experience import _IDENTITY, _RETENTION
from tests.unit.runtime.adaptive.agent_design_search.test_experience_port_integration import _SCOPE, _q, _setup

pytestmark = pytest.mark.unit

_OWN = {"tenant_id": "tenant-a", "workspace_id": "ws-a"}
_FOREIGN = [
    {"tenant_id": "tenant-b", "workspace_id": "ws-a"},
    {"tenant_id": "tenant-a", "workspace_id": "ws-b"},
]
_BLANK = {"tenant_id": "tenant-a", "workspace_id": " "}
_NOW = datetime(2026, 1, 1, tzinfo=UTC)
_BUNDLE_ID = "bundle_cand-1"


def _seed(archive: AgentDesignArchive) -> None:
    """One gate-rejected candidate with its sealed bundle in the own scope."""
    draft = sample_record()
    failed = sample_record(
        sequence=1,
        status=AgentCandidateStatus.STATIC_GATE_FAILED,
        static_gate_result={"passed": False},
        rejection_reason="static rejection",
    )
    bundle = AgentCandidateEvidenceBundle(
        bundle_id=_BUNDLE_ID,
        candidate_id=draft.candidate_id,
        objective_id=draft.objective_id,
        tenant_id=draft.tenant_id,
        workspace_id=draft.workspace_id,
        created_at=_NOW,
        created_by="operator",
        baseline_configuration_digest="a" * 64,
        candidate_configuration_digest="b" * 64,
        candidate_record=failed,
        static_gate_result={"passed": False},
        terminal_evidence_outcome=W1TerminalEvidenceOutcome.STATIC_PRE_EXECUTION_REJECTION,
        assembled_at=_NOW,
        sealed=True,
    )
    bundle = bundle.model_copy(update={"bundle_digest": compute_evidence_bundle_digest(bundle)})
    archive.append_candidate_snapshot(draft, **_OWN)
    archive.append_candidate_snapshot(failed, **_OWN)
    archive.append_sealed_evidence_bundle(bundle, **_OWN)


@pytest.fixture(params=["memory", "sqlite"])
def archive(request: pytest.FixtureRequest, tmp_path: Path) -> AgentDesignArchive:
    if request.param == "memory":
        return InMemoryAgentDesignArchive()
    return SQLiteAgentDesignArchive(tmp_path / "archive.db")


@pytest.mark.parametrize("foreign", _FOREIGN)
def test_archive_port_refuses_foreign_scope(archive: AgentDesignArchive, foreign: dict[str, str]) -> None:
    _seed(archive)
    assert archive.get_latest_candidate_snapshot("cand-1", **foreign) is None
    assert archive.get_candidate_history("cand-1", **foreign) == []
    assert (
        archive.list_candidates_for_objective(
            "obj-1", tenant_id=foreign["tenant_id"], workspace_id=foreign["workspace_id"]
        )
        == []
    )
    assert archive.get_child_candidates("cand-1", **foreign) == []
    assert archive.get_parent_candidate("cand-1", **foreign) is None
    assert archive.get_deployment_history("cand-1", **foreign) == []
    assert archive.get_sealed_evidence_bundle(_BUNDLE_ID, **foreign) is None
    with pytest.raises(AgentDesignArchiveScopeError):
        archive.append_candidate_snapshot(sample_record(sequence=2), **foreign)
    takeover = sample_record(snapshot_id="snap-takeover").model_copy(
        update={**foreign, "envelope": sample_record().envelope.model_copy(update=foreign)}
    )
    with pytest.raises(AgentDesignArchiveScopeError):
        archive.append_candidate_snapshot(takeover, **foreign)
    state = AgentCandidateDeploymentState(
        candidate_id="cand-1", status=AgentCandidateStatus.SHADOW, operation_id="op-1", recorded_at=_NOW, **foreign
    )
    with pytest.raises(AgentDesignArchiveError):
        archive.append_deployment_state(state)
    assert len(archive.get_candidate_history("cand-1", **_OWN)) == 2


def test_archive_port_requires_a_complete_scope(archive: AgentDesignArchive) -> None:
    with pytest.raises(AgentDesignArchiveScopeError):
        archive.list_candidates_for_objective("obj-1", tenant_id="tenant-a", workspace_id=" ")


@pytest.mark.parametrize("durable", [False, True])
@pytest.mark.parametrize("foreign", _FOREIGN)
def test_search_store_refuses_foreign_scope(tmp_path: Path, durable: bool, foreign: dict[str, str]) -> None:
    store = SQLiteW2Store(tmp_path / "w2.db") if durable else InMemoryW2Store()
    store.append_search_result(
        W2SearchResult(
            search_run_id="run-1",
            objective_id="obj-1",
            status="completed",
            selection_outcome=SearchSelectionOutcome.RETAIN_BASELINE,
            stop_reason="done",
            resource_accounting=W2ResourceAccounting(
                tokens_consumed=None, monetary_consumed=None, root_executions_consumed=0
            ),
            tenant_id="tenant-a",
            workspace_id="ws-a",
        )
    )
    assert store.get_search_result("run-1", **foreign) is None
    assert store.get_composite("cand-1", **foreign) is None
    with pytest.raises(AgentDesignArchiveScopeError):
        store.get_search_result("run-1", **_BLANK)


@pytest.mark.parametrize(
    "foreign",
    [
        AdasExperimentScope("tenant-b", "ws-a", "scope/lab"),
        AdasExperimentScope("tenant-a", "ws-b", "scope/lab"),
        AdasExperimentScope("tenant-a", "ws-a", "scope/not-accepted"),
    ],
)
def test_budget_store_refuses_foreign_scope(tmp_path: Path, foreign: AdasExperimentScope) -> None:
    store = SQLiteAdasSearchBudgetStore(tmp_path / "budget.db")
    own = AdasExperimentScope("tenant-a", "ws-a", "scope/lab")
    envelope = AdasSearchEnvelope(
        tokens=10.0,
        cost=1.0,
        deadline_at=_NOW + timedelta(hours=1),
        parallelism=1,
        executions=2,
        candidates=1,
    )
    store.declare(own, "run-1", envelope, now=_NOW)
    report = build_search_budget_report(
        envelope,
        records=None,
        bound_limits=None,
        usage=None,
        now=_NOW,
        candidates_admitted=None,
        peak_parallelism=None,
        dispatched=0,
        stops=(),
        search_run_id="run-1",
    )
    assert store.read(foreign, "run-1", accounting=object(), now=_NOW) is None  # type: ignore[arg-type]
    with pytest.raises(AdasSearchBudgetStoreError):
        store.save_report(foreign, "run-1", report, now=_NOW)
    with pytest.raises(AdasSearchBudgetStoreError):
        store.read(AdasExperimentScope("tenant-a", "ws-a", " "), "run-1", accounting=object(), now=_NOW)  # type: ignore[arg-type]


@pytest.mark.parametrize("durable", [False, True])
@pytest.mark.parametrize("foreign", _FOREIGN)
def test_stage_records_refuse_foreign_scope(tmp_path: Path, durable: bool, foreign: dict[str, str]) -> None:
    store = SQLiteAdasStageRecordStore(tmp_path / "stages.db") if durable else InMemoryAdasStageRecordStore()
    store.append(
        AdasStageRecord(
            search_run_id="run-1",
            objective_id="obj-1",
            stage="selection",
            occurrence=0,
            status=AdasStageStatus.STARTED,
            input_digest="d",
            started_at=_NOW,
            tenant_id="tenant-a",
            workspace_id="ws-a",
        )
    )
    assert store.records(search_run_id="run-1", **foreign) == ()
    with pytest.raises(AdasStageRecordError):
        store.records(search_run_id="run-1", **_BLANK)


@pytest.mark.parametrize("durable", [False, True])
@pytest.mark.parametrize("foreign", _FOREIGN)
def test_run_reports_refuse_foreign_scope(tmp_path: Path, durable: bool, foreign: dict[str, str]) -> None:
    store = SQLiteSelectionReportStore(tmp_path / "r.db") if durable else InMemorySelectionReportStore()
    store.put_run(_run_report())
    assert store.get_run(search_run_id="run-1", **foreign) is None


def test_selection_report_refuses_another_tenant() -> None:
    _, report = _selection_report()
    store = InMemorySelectionReportStore()
    store.put(report)
    assert store.get("tenant-b", "ws-a", report.search_run_id) is None
    assert store.get(TENANT, "ws-a", report.search_run_id) == report


@pytest.mark.parametrize("durable", [False, True])
def test_selection_report_is_bound_to_a_workspace(tmp_path: Path, durable: bool) -> None:
    _, report = _selection_report()
    store = SQLiteSelectionReportStore(tmp_path / "r.db") if durable else InMemorySelectionReportStore()
    store.put(report)
    assert store.get(TENANT, "ws-b", report.search_run_id) is None
    assert store.get(TENANT, "ws-a", report.search_run_id) == report


@pytest.mark.parametrize(
    "foreign",
    [
        AdasExperimentScope("tenant-b", "ws-a", "scope/lab"),
        AdasExperimentScope("tenant-a", "ws-b", "scope/lab"),
        AdasExperimentScope("tenant-a", "ws-a", "scope/not-accepted"),
    ],
)
def test_trial_journal_refuses_foreign_scope(tmp_path: Path, foreign: AdasExperimentScope) -> None:
    own = AdasExperimentScope("tenant-a", "ws-a", "scope/lab")
    with SQLiteAdasTrialJournal(tmp_path / "trials.db") as journal:
        journal.record(own, AdasTrialObservation(candidate_id="cand-1", gate_passed=True))
        journal.record_economics(own, "run-1", AdasEconomicReport(1, 0, None, None, None, "unknown", ()))
        journal.record_allocation(own, "run-1", AdasAllocation(justifications=()))
        assert journal.history(foreign) == ()
        assert journal.economics(foreign) == ()
        assert journal.allocations(foreign, "run-1") == ()
        assert journal.economic_evaluation(foreign, "run-1") is None
        assert len(journal.history(own)) == 1


@pytest.mark.parametrize("foreign", _FOREIGN)
def test_experience_usage_journal_refuses_foreign_scope(foreign: dict[str, str]) -> None:
    journal = InMemoryExperienceUsageJournal()
    journal.record(
        ExperienceUsageRecord("tenant-a", "ws-a", "obj-1", "run-1", "cand-1", ("e1",), ("e1",), (), False, _NOW)
    )
    assert journal.for_search(search_run_id="run-1", **foreign) == ()


async def test_experience_publication_needs_own_scope_and_a_grant(tmp_path: Path) -> None:
    memory, port, objective, candidate_id = await _setup(tmp_path, grant=False)
    publish = {"candidate_id": candidate_id, "retention": _RETENTION}
    with pytest.raises(ExperienceError):
        memory.publish(RequestIdentity(tenant_id="tenant-b", user_id="user-a"), objective=objective, **publish)
    with pytest.raises(ExperienceQualificationError):
        memory.publish(_IDENTITY, objective=objective.model_copy(update={"workspace_id": "ws-b"}), **publish)
    with pytest.raises(ExperiencePublicationDenied):
        memory.publish(RequestIdentity(tenant_id="tenant-a"), objective=objective, **publish)
    with pytest.raises(ExperiencePublicationDenied):
        memory.publish(_IDENTITY, objective=objective, **publish)
    query = _q()
    assert (
        port.retrieve(
            ExperienceRetrievalQuery(
                scope=_SCOPE, task_class=query.task_class, domain=query.domain, reference_time=query.reference_time
            ),
            caller_id="user-a",
        )
        == ()
    )
    port.close()


async def test_experience_retrieval_returns_nothing_across_scopes(tmp_path: Path) -> None:
    memory, port, objective, candidate_id = await _setup(tmp_path)
    memory.publish(_IDENTITY, objective=objective, candidate_id=candidate_id, retention=_RETENTION)
    query = _q()
    assert memory.recall(RequestIdentity(tenant_id="tenant-b", user_id="user-a"), query).experiences == ()
    for scope in (ExperienceScope("tenant-b", "ws-a"), ExperienceScope("tenant-a", "ws-b")):
        foreign_query = ExperienceRetrievalQuery(
            scope=scope, task_class=query.task_class, domain=query.domain, reference_time=query.reference_time
        )
        # No grant in a foreign scope: refused, not merely empty.
        with pytest.raises(ExperienceAuthorizationDenied):
            port.retrieve(foreign_query, caller_id="user-a")
    port.close()


async def test_experience_retrieval_needs_a_grant(tmp_path: Path) -> None:
    memory, port, objective, candidate_id = await _setup(tmp_path)
    memory.publish(_IDENTITY, objective=objective, candidate_id=candidate_id, retention=_RETENTION)
    stranger = RequestIdentity(tenant_id="tenant-a", user_id="no-grant")
    assert memory.recall(stranger, _q()).experiences == ()


def test_evidence_export_is_scoped_and_digest_bound(archive: AgentDesignArchive) -> None:
    _seed(archive)
    request = {"objective_id": "obj-1", "search_run_id": "run-1", "archive": archive, **permitted_export()}
    export = export_search_evidence(_IDENTITY, **_OWN, **request)
    assert export.verify()
    assert [item["candidate_id"] for item in export.candidates] == ["cand-1"]
    assert export.candidates[0]["sealed_bundle"]["bundle_id"] == _BUNDLE_ID
    assert export.stage_records is None and export.run_report is None
    assert not export.model_copy(update={"search_run_id": "run-2"}).verify()
    for foreign in _FOREIGN:
        identity = RequestIdentity(tenant_id=foreign["tenant_id"], user_id="user-a")
        with pytest.raises(AdasEvidenceExportError):
            export_search_evidence(identity, **foreign, **request)
    with pytest.raises(AdasEvidenceExportError):
        export_search_evidence(RequestIdentity(tenant_id="tenant-b"), **_OWN, **request)
