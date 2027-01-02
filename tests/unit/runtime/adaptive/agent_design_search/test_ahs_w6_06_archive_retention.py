# © Artur Czarnecki. All rights reserved.

"""AHS-W6-06 / ADAS-90.1-90.5, 90.8: secret refusal, retention, legal hold, purge, report scope, export budget.

Every "secret" here is an obviously fake value assembled at run time.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from intergrax.contracts.agent_run import RequestIdentity
from intergrax.runtime.adaptive.agent_design_search.archive import (
    AdasRetentionPolicy,
    AgentCandidateDeploymentState,
    AgentDesignArchive,
    AgentDesignArchiveError,
    InMemoryAgentDesignArchive,
    plan_archive_removal,
)
from intergrax.runtime.adaptive.agent_design_search.contracts import AgentCandidateRecord, AgentCandidateStatus
from intergrax.runtime.adaptive.agent_design_search.data_authorization import AdasDataAction
from intergrax.runtime.adaptive.agent_design_search.evidence_export import export_search_evidence
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import AdasExperimentScope
from intergrax.runtime.adaptive.agent_design_search.search_budget_store import SQLiteAdasSearchBudgetStore
from intergrax.runtime.adaptive.agent_design_search.search_envelope import AdasSearchEnvelope
from intergrax.runtime.adaptive.agent_design_search.selection_report import (
    InMemorySelectionReportStore,
    SQLiteSelectionReportStore,
)
from intergrax.runtime.adaptive.agent_design_search.sqlite_archive import SQLiteAgentDesignArchive
from tests.unit.runtime.adaptive.agent_design_search.test_ahs_w3_04_selection_robustness import TENANT, _report
from tests.unit.runtime.adaptive.agent_design_search.test_ahs_w6_06_data_lifecycle import issued
from tests.unit.runtime.adaptive.agent_design_search.test_ahs_w6_06_export_authorisation import permitted_export
from tests.unit.runtime.adaptive.agent_design_search.test_ahs_w6_06_isolation import _BUNDLE_ID, _seed
from tests.unit.runtime.adaptive.agent_design_search.test_contracts import sample_record

pytestmark = pytest.mark.unit

_OWN = {"tenant_id": "tenant-a", "workspace_id": "ws-a"}
_OTHER = {"tenant_id": "tenant-a", "workspace_id": "ws-b"}
_WRITTEN = datetime(2026, 1, 1, tzinfo=UTC)
_LATER = _WRITTEN + timedelta(days=31)
_POLICY = AdasRetentionPolicy(maximum_age={"keep-30d": timedelta(days=30)})


def _fake_key() -> str:
    return "sk-" + "FAKE" * 8


def _record(
    candidate_id: str,
    *,
    retention: str = "keep-30d",
    parent: str | None = None,
    created_at: datetime = _WRITTEN,
    scope: dict[str, str] = _OWN,
) -> AgentCandidateRecord:
    record = sample_record(candidate_id=candidate_id)
    return record.model_copy(
        update={
            **scope,
            "envelope": record.envelope.model_copy(update={**scope, "retention_policy": retention}),
            "parent_candidate_id": parent,
            "created_at": created_at,
        }
    )


@pytest.fixture(params=["memory", "sqlite"])
def archive(request: pytest.FixtureRequest, tmp_path: Path):
    if request.param == "memory":
        return InMemoryAgentDesignArchive()
    return SQLiteAgentDesignArchive(tmp_path / "archive.db")


def _compact(archive, now: datetime = _LATER):
    return archive.compact(authorization=issued(AdasDataAction.COMPACT), policy=_POLICY, now=now, **_OWN)


def _purge(archive):
    return archive.purge_scope(authorization=issued(AdasDataAction.PURGE), **_OWN)


def _hold(archive, candidate_id: str, scope: dict[str, str] = _OWN) -> bool:
    value = issued(AdasDataAction.PLACE_LEGAL_HOLD, candidate_id=candidate_id, **scope)
    return archive.place_legal_hold(candidate_id, authorization=value, **scope)


def _release(archive, candidate_id: str, scope: dict[str, str] = _OWN) -> bool:
    value = issued(AdasDataAction.RELEASE_LEGAL_HOLD, candidate_id=candidate_id, **scope)
    return archive.release_legal_hold(candidate_id, authorization=value, **scope)


def _ids(archive: AgentDesignArchive, scope: dict[str, str] = _OWN) -> set[str]:
    found = archive.list_candidates_for_objective(
        "obj-1", tenant_id=scope["tenant_id"], workspace_id=scope["workspace_id"]
    )
    return {item.candidate_id for item in found}


def test_snapshot_with_a_secret_is_refused_and_the_error_names_the_location_only(archive) -> None:
    with pytest.raises(AgentDesignArchiveError, match="rejection_reason") as refused:
        archive.append_candidate_snapshot(sample_record(rejection_reason=f"saw {_fake_key()}"), **_OWN)
    assert _fake_key() not in str(refused.value)
    assert archive.get_candidate_history("cand-1", **_OWN) == []


def test_deployment_state_with_a_secret_is_refused(archive) -> None:
    state = AgentCandidateDeploymentState(
        candidate_id="cand-1",
        status=AgentCandidateStatus.SHADOW,
        operation_id=_fake_key(),
        recorded_at=_WRITTEN,
        **_OWN,
    )
    with pytest.raises(AgentDesignArchiveError, match="operation_id") as refused:
        archive.append_deployment_state(state)
    assert _fake_key() not in str(refused.value)
    assert archive.get_deployment_history("cand-1", **_OWN) == []


def test_sealed_bundle_with_a_secret_is_refused(archive) -> None:
    source = InMemoryAgentDesignArchive()
    _seed(source)
    bundle = source.get_sealed_evidence_bundle(_BUNDLE_ID, **_OWN)
    assert bundle is not None
    with pytest.raises(AgentDesignArchiveError, match="created_by") as refused:
        archive.append_sealed_evidence_bundle(bundle.model_copy(update={"created_by": _fake_key()}), **_OWN)
    assert _fake_key() not in str(refused.value)
    assert archive.get_sealed_evidence_bundle(_BUNDLE_ID, **_OWN) is None


def test_compaction_removes_only_due_candidates_under_a_known_policy(archive) -> None:
    for record in (
        _record("due"),
        _record("unknown", retention="no-such-policy"),
        _record("young", created_at=_LATER),
        _record("parent"),
        _record("child", parent="parent", created_at=_LATER),
    ):
        archive.append_candidate_snapshot(record, **_OWN)

    report = _compact(archive)

    assert report.removed_ids == ("due",)
    assert _ids(archive) == {"unknown", "young", "parent", "child"}


def test_compaction_needs_an_aware_time(archive) -> None:
    with pytest.raises(AgentDesignArchiveError):
        _compact(archive, datetime(2027, 1, 1))


def test_legal_hold_blocks_expiry_and_purge_until_released(archive) -> None:
    archive.append_candidate_snapshot(_record("parent"), **_OWN)
    archive.append_candidate_snapshot(_record("held", parent="parent"), **_OWN)
    assert not _hold(archive, "held", _OTHER)
    assert _hold(archive, "held")

    for report in (_compact(archive), _purge(archive)):
        assert report.removed_ids == ()
        assert report.held_ids == ("held", "parent")
        assert report.held_search_run_ids == ("run-1",)

    assert not _release(archive, "held", _OTHER)
    assert _release(archive, "held")
    assert _purge(archive).removed_ids == ("held", "parent")
    assert _ids(archive) == set()


def test_purge_removes_bundles_completely_and_refuses_a_rewrite(archive) -> None:
    _seed(archive)
    other = _record("cand-other", scope=_OTHER)
    archive.append_candidate_snapshot(other, **_OTHER)

    assert _purge(archive).removed_ids == ("cand-1",)

    assert archive.get_candidate_history("cand-1", **_OWN) == []
    assert archive.get_sealed_evidence_bundle(_BUNDLE_ID, **_OWN) is None
    assert archive.get_deployment_history("cand-1", **_OWN) == []
    assert _ids(archive, _OTHER) == {"cand-other"}
    with pytest.raises(AgentDesignArchiveError, match="removed by retention or purge"):
        archive.append_candidate_snapshot(sample_record(), **_OWN)


def test_purge_and_hold_survive_a_restart(tmp_path: Path) -> None:
    db = tmp_path / "archive.db"
    with SQLiteAgentDesignArchive(db) as first:
        first.append_candidate_snapshot(_record("held"), **_OWN)
        first.append_candidate_snapshot(_record("gone"), **_OWN)
        _hold(first, "held")
    with SQLiteAgentDesignArchive(db) as second:
        assert _purge(second).removed_ids == ("gone",)
        assert _ids(second) == {"held"}
        with pytest.raises(AgentDesignArchiveError):
            second.append_candidate_snapshot(_record("gone"), **_OWN)


@pytest.mark.parametrize(
    ("status", "kept"), [("shadow", True), ("canary", True), ("promoted", True), ("retired", False)]
)
def test_an_active_deployment_is_not_expired(status: str, kept: bool) -> None:
    report = plan_archive_removal(
        records=[_record("cand-1").model_dump(mode="json")],
        bundles=[],
        deployments=[
            {
                **_OWN,
                "candidate_id": "cand-1",
                "status": status,
                "operation_id": "op-1",
                "recorded_at": _WRITTEN.isoformat(),
            }
        ],
        held=(),
        policy=_POLICY,
        now=_LATER,
    )
    assert report.removed_ids == (() if kept else ("cand-1",))


def test_report_purge_is_scoped_and_keeps_held_runs(tmp_path: Path) -> None:
    _, report = _report()
    for store in (InMemorySelectionReportStore(), SQLiteSelectionReportStore(tmp_path / "r.db")):
        store.put(report)
        own = {"authorization": issued(AdasDataAction.PURGE, TENANT)}
        other = issued(AdasDataAction.PURGE, TENANT, "ws-b")
        assert store.purge_scope(TENANT, "ws-b", authorization=other) == 0
        assert store.purge_scope(TENANT, "ws-a", held_search_run_ids=frozenset({"run-1"}), **own) == 0
        assert store.purge_scope(TENANT, "ws-a", only_search_run_ids=frozenset(), **own) == 0
        assert store.purge_scope(TENANT, "ws-a", only_search_run_ids=frozenset({"run-9"}), **own) == 0
        assert store.purge_scope(TENANT, "ws-a", **own) == 1
        assert store.get(TENANT, "ws-a", "run-1") is None
        with pytest.raises(ValueError, match="needs a tenant and a workspace"):
            store.purge_scope(TENANT, " ", **own)


def test_report_rows_without_a_workspace_are_migrated_and_never_served(tmp_path: Path) -> None:
    db = tmp_path / "r.db"
    _, report = _report()
    old = report.model_dump(mode="json")
    old.pop("workspace_id")
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE adas_selection_reports (tenant_id TEXT NOT NULL, search_run_id TEXT NOT NULL, "
        "payload TEXT NOT NULL, PRIMARY KEY (tenant_id, search_run_id))"
    )
    conn.execute("INSERT INTO adas_selection_reports VALUES (?, ?, ?)", (TENANT, "run-1", json.dumps(old)))
    conn.commit()
    conn.close()

    store = SQLiteSelectionReportStore(db)

    assert store.get(TENANT, "ws-a", "run-1") is None
    assert store.get(TENANT, "", "run-1") is None
    store.put(report)
    assert store.get(TENANT, "ws-a", "run-1") == report
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM adas_selection_reports").fetchone() == (2,)
    conn.close()


def test_export_states_the_budget_section(tmp_path: Path) -> None:
    archive = InMemoryAgentDesignArchive()
    _seed(archive)
    request = {"objective_id": "obj-1", "search_run_id": "run-1", "archive": archive, **_OWN, **permitted_export()}
    identity = RequestIdentity(tenant_id="tenant-a", user_id="user-a")

    absent = export_search_evidence(identity, **request)
    assert absent.budget == {"exported": False, "reason": "budget_read_not_supplied"}

    budget_store = SQLiteAdasSearchBudgetStore(tmp_path / "budget.db")
    envelope = AdasSearchEnvelope(tokens=10.0, cost=1.0, deadline_at=_LATER, parallelism=1, executions=2, candidates=1)
    budget_store.declare(AdasExperimentScope("tenant-a", "ws-a", "scope/lab"), "run-1", envelope, now=_WRITTEN)
    read = {"budget_store": budget_store, "accounting": object(), "now": _WRITTEN}

    exported = export_search_evidence(identity, accepted_scope_ref="scope/lab", **read, **request)
    assert exported.verify()
    assert exported.budget["exported"] is True
    assert exported.budget["report"]["envelope"]["tokens"] == 10.0
    other = export_search_evidence(identity, accepted_scope_ref="scope/other", **read, **request)
    assert other.budget == {"exported": False, "reason": "no_budget_record"}
