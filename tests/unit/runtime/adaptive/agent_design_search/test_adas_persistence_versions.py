# © Artur Czarnecki. All rights reserved.

"""AFS-W3-22-P69: archive, promotion stores and the relational accounting file check a stored version."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from intergrax.runtime.adaptive.agent_design_search.archive import (
    AgentCandidateDeploymentState,
    AgentDesignArchiveError,
)
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AgentCandidateEvidenceBundle,
    AgentCandidateStatus,
    W1TerminalEvidenceOutcome,
    compute_evidence_bundle_digest,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import AdasExperimentScope
from intergrax.runtime.adaptive.agent_design_search.promotion_approvals import (
    SCHEMA_ADAS_PROMOTION_APPROVAL_V1,
    SQLitePromotionApprovalStore,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_contracts import (
    AgentCandidatePromotionRequest,
    PromotionApproval,
    PromotionApprovalError,
    PromotionConflictError,
    PromotionOperation,
    PromotionOperationState,
    PromotionStage,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_journal import (
    SCHEMA_ADAS_PROMOTION_OPERATION_V1,
    SQLitePromotionOperationJournal,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_registration import (
    SCHEMA_ADAS_ACTIVE_REGISTRATION_V1,
    AgentActiveRegistration,
    SQLiteAgentRegistrationStore,
)
from intergrax.runtime.adaptive.agent_design_search.sqlite_aggregate_accounting import (
    SCHEMA_ADAS_AGGREGATE_ACCOUNTING_STORE_VERSION,
    AdasAccountingError,
    SQLiteAdasAggregateAccounting,
)
from intergrax.runtime.adaptive.agent_design_search.sqlite_archive import (
    SCHEMA_ADAS_DEPLOYMENT_STATE_V1,
    SQLiteAgentDesignArchive,
)
from intergrax.runtime.adaptive.contracts import ProfileArtifactType
from tests.unit.runtime.adaptive.agent_design_search.test_contracts import sample_evaluation_mapping, sample_record

pytestmark = pytest.mark.unit

_T, _W = "tenant-a", "ws-a"


def _sql(db: Path, statement: str, *args: object) -> list[tuple[object, ...]]:
    conn = sqlite3.connect(db)
    try:
        rows = conn.execute(statement, args).fetchall()
        conn.commit()
        return rows
    finally:
        conn.close()


def _rewrite(db: Path, table: str, column: str, change) -> None:  # type: ignore[no-untyped-def]
    for rowid, payload in _sql(db, f"SELECT rowid, {column} FROM {table}"):
        data = json.loads(str(payload))
        change(data)
        _sql(db, f"UPDATE {table} SET {column} = ? WHERE rowid = ?", json.dumps(data), rowid)


def _strip(data: dict) -> None:  # type: ignore[type-arg]
    data.pop("schema_version")


def _other(data: dict) -> None:  # type: ignore[type-arg]
    data["schema_version"] = "other.v9"


# ---- candidate record: the version it carries is envelope.schema_version ----


def test_record_with_an_unknown_envelope_version_is_refused_on_write_and_read(tmp_path: Path) -> None:
    db = tmp_path / "a.db"
    record = sample_record()
    future = record.model_copy(update={"envelope": record.envelope.model_copy(update={"schema_version": "2.0"})})
    with SQLiteAgentDesignArchive(db) as archive:
        with pytest.raises(AgentDesignArchiveError, match="unsupported candidate record schema version"):
            archive.append_candidate_snapshot(future, tenant_id=_T, workspace_id=_W)
        archive.append_candidate_snapshot(record, tenant_id=_T, workspace_id=_W)

    def bump(data: dict) -> None:  # type: ignore[type-arg]
        data["envelope"]["schema_version"] = "2.0"

    _rewrite(db, "adas_candidate_snapshots", "payload_json", bump)
    with SQLiteAgentDesignArchive(db) as archive:
        with pytest.raises(AgentDesignArchiveError, match="unsupported candidate record schema version"):
            archive.get_latest_candidate_snapshot(record.candidate_id, tenant_id=_T, workspace_id=_W)


# ---- evidence bundle ----


def _bundle(**changes: object) -> AgentCandidateEvidenceBundle:
    record = sample_record(
        sequence=1,
        status=AgentCandidateStatus.STATIC_GATE_FAILED,
        static_gate_result={"passed": False},
        rejection_reason="static",
    )
    bundle = AgentCandidateEvidenceBundle(
        bundle_id="bundle-1",
        candidate_id=record.candidate_id,
        objective_id=record.objective_id,
        tenant_id=record.tenant_id,
        workspace_id=record.workspace_id,
        created_at=datetime.now(UTC),
        created_by="operator",
        baseline_configuration_digest="a" * 64,
        candidate_configuration_digest=record.candidate_configuration_digest,
        candidate_record=record,
        static_gate_result={"passed": False},
        terminal_evidence_outcome=W1TerminalEvidenceOutcome.STATIC_PRE_EXECUTION_REJECTION,
        assembled_at=datetime.now(UTC),
        sealed=True,
        **changes,
    )
    return bundle.model_copy(update={"bundle_digest": compute_evidence_bundle_digest(bundle)})


def test_bundle_with_an_unknown_version_is_refused_even_when_its_digest_matches(tmp_path: Path) -> None:
    db = tmp_path / "b.db"
    bundle = _bundle()
    prior = sample_record(status=AgentCandidateStatus.DRAFT)
    with SQLiteAgentDesignArchive(db) as archive:
        archive.append_candidate_snapshot(prior, tenant_id=bundle.tenant_id, workspace_id=bundle.workspace_id)
        archive.append_candidate_snapshot(
            bundle.candidate_record, tenant_id=bundle.tenant_id, workspace_id=bundle.workspace_id
        )
        with pytest.raises(AgentDesignArchiveError, match="unsupported evidence bundle schema version"):
            archive.append_sealed_evidence_bundle(
                _bundle(schema_version="2.0"), tenant_id=bundle.tenant_id, workspace_id=bundle.workspace_id
            )
        archive.append_sealed_evidence_bundle(bundle, tenant_id=bundle.tenant_id, workspace_id=bundle.workspace_id)
        assert archive.get_sealed_evidence_bundle(
            bundle.bundle_id, tenant_id=bundle.tenant_id, workspace_id=bundle.workspace_id
        )

    def reseal(data: dict) -> None:  # type: ignore[type-arg]
        data["schema_version"] = "2.0"
        data["bundle_digest"] = None
        stored = AgentCandidateEvidenceBundle.model_validate(data)
        data["bundle_digest"] = compute_evidence_bundle_digest(stored)

    _rewrite(db, "adas_evidence_bundles", "payload_json", reseal)
    with SQLiteAgentDesignArchive(db) as archive:
        with pytest.raises(AgentDesignArchiveError, match="unsupported evidence bundle schema version"):
            archive.get_sealed_evidence_bundle(
                bundle.bundle_id, tenant_id=bundle.tenant_id, workspace_id=bundle.workspace_id
            )


# ---- deployment state ----


def _state() -> AgentCandidateDeploymentState:
    return AgentCandidateDeploymentState(
        candidate_id="cand-1",
        tenant_id=_T,
        workspace_id=_W,
        status=AgentCandidateStatus.SHADOW,
        operation_id="op-1",
        recorded_at=datetime.now(UTC),
    )


def test_deployment_state_version_unknown_refused_and_legacy_read_unchanged(tmp_path: Path) -> None:
    db = tmp_path / "d.db"
    state = _state()
    with SQLiteAgentDesignArchive(db) as archive:
        for record in (
            sample_record(status=AgentCandidateStatus.DRAFT, snapshot_id="s0"),
            sample_record(
                sequence=1,
                status=AgentCandidateStatus.STATIC_GATE_PASSED,
                snapshot_id="s1",
                static_gate_result={"passed": True},
            ),
            sample_record(
                sequence=2,
                status=AgentCandidateStatus.EVALUATED,
                snapshot_id="s2",
                static_gate_result={"passed": True},
                evaluation_result=sample_evaluation_mapping(passed=True),
            ),
        ):
            archive.append_candidate_snapshot(record, tenant_id=_T, workspace_id=_W)
        archive.append_deployment_state(state)
        stored = json.loads(str(_sql(db, "SELECT payload_json FROM adas_deployment_states")[0][0]))
        assert stored["schema_version"] == SCHEMA_ADAS_DEPLOYMENT_STATE_V1
        assert archive.get_deployment_history("cand-1", tenant_id=_T, workspace_id=_W) == [state]
    _rewrite(db, "adas_deployment_states", "payload_json", _strip)
    before = _sql(db, "SELECT payload_json FROM adas_deployment_states")
    with SQLiteAgentDesignArchive(db) as archive:
        assert archive.get_deployment_history("cand-1", tenant_id=_T, workspace_id=_W) == [state]
        assert archive.append_deployment_state(state) == state  # idempotent over the legacy row
    assert _sql(db, "SELECT payload_json FROM adas_deployment_states") == before
    _rewrite(db, "adas_deployment_states", "payload_json", _other)
    with SQLiteAgentDesignArchive(db) as archive:
        with pytest.raises(AgentDesignArchiveError, match="unsupported deployment state schema version"):
            archive.get_deployment_history("cand-1", tenant_id=_T, workspace_id=_W)


# ---- promotion stores ----


def _approval() -> PromotionApproval:
    return PromotionApproval(
        approval_id="gov-1",
        operation_id="op-1",
        tenant_id=_T,
        workspace_id=_W,
        approver_id="approver-a",
        expires_at=datetime.now(UTC) + timedelta(hours=1),
    )


def _request() -> AgentCandidatePromotionRequest:
    return AgentCandidatePromotionRequest(
        stage=PromotionStage.SHADOW,
        tenant_id=_T,
        workspace_id=_W,
        task_class="t",
        artifact_type=ProfileArtifactType.ORCHESTRATION,
        objective_id="obj",
        candidate_id="cand-1",
        evidence_bundle_id="bundle-1",
        evidence_bundle_digest="b" * 64,
        candidate_configuration_digest="c" * 64,
        baseline_version_id="v0",
        target_version_id="v1",
        requested_by="op",
    )


def test_approval_store_version_unknown_refused_and_legacy_idempotent(tmp_path: Path) -> None:
    db = tmp_path / "ap.db"
    approval = _approval()
    store = SQLitePromotionApprovalStore(db)
    store.record(approval)
    stored = json.loads(str(_sql(db, "SELECT payload_json FROM adas_promotion_approvals")[0][0]))
    assert stored["schema_version"] == SCHEMA_ADAS_PROMOTION_APPROVAL_V1
    _rewrite(db, "adas_promotion_approvals", "payload_json", _strip)
    before = _sql(db, "SELECT payload_json FROM adas_promotion_approvals")
    store.record(approval)
    with pytest.raises(PromotionApprovalError, match="reused"):
        store.record(approval.model_copy(update={"approver_id": "approver-b"}))
    assert _sql(db, "SELECT payload_json FROM adas_promotion_approvals") == before
    _rewrite(db, "adas_promotion_approvals", "payload_json", _other)
    with pytest.raises(PromotionApprovalError, match="unsupported promotion approval schema version"):
        store.record(approval)


def _operation(state: PromotionOperationState = PromotionOperationState.PENDING) -> PromotionOperation:
    request = _request()
    return PromotionOperation(
        operation_id=request.operation_id,
        request=request,
        state=state,
        approval_id="gov-1",
        approver_id="approver-a",
        recorded_at=datetime.now(UTC),
    )


def test_operation_journal_version_unknown_refused_and_legacy_commit_works(tmp_path: Path) -> None:
    db = tmp_path / "j.db"
    journal = SQLitePromotionOperationJournal(db)
    operation = _operation()
    journal.begin(operation)
    stored = json.loads(str(_sql(db, "SELECT payload_json FROM adas_promotion_operations")[0][0]))
    assert stored["schema_version"] == SCHEMA_ADAS_PROMOTION_OPERATION_V1
    _rewrite(db, "adas_promotion_operations", "payload_json", _strip)
    assert journal.get(operation.operation_id, tenant_id=_T, workspace_id=_W) == operation
    assert journal.begin(operation) == operation  # idempotent over the legacy row
    committed = journal.commit(operation.operation_id, tenant_id=_T, workspace_id=_W)
    assert committed.state is PromotionOperationState.COMMITTED
    _rewrite(db, "adas_promotion_operations", "payload_json", _other)
    with pytest.raises(PromotionConflictError, match="unsupported promotion operation schema version"):
        journal.get(operation.operation_id, tenant_id=_T, workspace_id=_W)


def test_registration_store_version_unknown_refused_and_legacy_read_unchanged(tmp_path: Path) -> None:
    db = tmp_path / "r.db"
    store = SQLiteAgentRegistrationStore(db)
    entry = AgentActiveRegistration(
        tenant_id=_T,
        workspace_id=_W,
        application_id="app",
        objective_id="obj",
        task_class="t",
        candidate_id="cand-1",
        version_id="v1",
        operation_id="op-1",
    )
    store.record(entry)
    stored = json.loads(str(_sql(db, "SELECT payload_json FROM adas_active_registrations")[0][0]))
    assert stored["schema_version"] == SCHEMA_ADAS_ACTIVE_REGISTRATION_V1
    scope = (_T, _W, "app", "obj")
    _rewrite(db, "adas_active_registrations", "payload_json", _strip)
    before = _sql(db, "SELECT payload_json FROM adas_active_registrations")
    assert store.history(scope) == [entry]
    store.record(entry)
    assert _sql(db, "SELECT payload_json FROM adas_active_registrations") == before
    _rewrite(db, "adas_active_registrations", "payload_json", _other)
    with pytest.raises(PromotionConflictError, match="unsupported active registration schema version"):
        store.history(scope)


# ---- relational aggregate accounting: the file version ----

_SCOPE = AdasExperimentScope("tenant-a", "ws-a", "scope")


def test_accounting_file_carries_a_version_adopts_version_zero_and_refuses_others(tmp_path: Path) -> None:
    db = tmp_path / "acc.db"
    with SQLiteAdasAggregateAccounting(db) as store:
        store._connect()
    assert _sql(db, "PRAGMA user_version") == [(SCHEMA_ADAS_AGGREGATE_ACCOUNTING_STORE_VERSION,)]
    _sql(db, "PRAGMA user_version = 0")  # a database written before the version existed
    with SQLiteAdasAggregateAccounting(db) as store:
        store._connect()
    assert _sql(db, "PRAGMA user_version") == [(SCHEMA_ADAS_AGGREGATE_ACCOUNTING_STORE_VERSION,)]
    _sql(db, "PRAGMA user_version = 9")
    with pytest.raises(AdasAccountingError, match="unsupported aggregate accounting store version"):
        SQLiteAdasAggregateAccounting(db)._connect()
    assert _sql(db, "PRAGMA user_version") == [(9,)]
