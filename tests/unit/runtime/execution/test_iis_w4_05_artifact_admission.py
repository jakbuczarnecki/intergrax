# © Artur Czarnecki. All rights reserved.

"""Council evidence admission over the run's own artifacts (IIS-W4-05)."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.artifact_ref import ArtifactClass, ArtifactLineage, ArtifactProvenance
from intergrax.contracts.decision_identity import (
    DecisionExecutionLineage,
    DecisionIdentity,
    DecisionScope,
    initial_decision_version,
    mint_decision_id,
)
from intergrax.contracts.decision_verification_stage import VerificationStageUnavailableError
from intergrax.contracts.evidence_claims import validate_evidence_reference_id
from intergrax.contracts.execution_identity import mint_attempt_id, mint_execution_id
from intergrax.runtime.execution.artifact_receipt_composition import (
    ArtifactStoreReceiptDigestResolver,
    artifact_evidence_admission,
)
from intergrax.runtime.nexus.artifacts.context_reference import ArtifactReferenceToken
from intergrax.runtime.nexus.artifacts.models import Artifact
from intergrax.runtime.nexus.artifacts.sqlite_artifact_store import SQLiteArtifactStore
from intergrax.runtime.nexus.orchestration.graph_runner import agent_result_evidence_refs
from testing_support.builder import (
    canonical_run_id_for_tests,
    canonical_task_id_for_tests,
)

pytestmark = pytest.mark.unit

_EXECUTION = DecisionExecutionLineage(
    task_id=canonical_task_id_for_tests("w4-05-admission"),
    run_id=canonical_run_id_for_tests("w4-05-admission"),
    attempt_id=mint_attempt_id(),
    execution_id=mint_execution_id(),
)


def _identity(tenant: str = "t1") -> DecisionIdentity:
    return DecisionIdentity(
        decision_id=mint_decision_id(),
        version=initial_decision_version(),
        scope=DecisionScope(namespace="test", subject="council"),
        tenant_id=tenant,
        execution=_EXECUTION,
    )


def _stored_token(store: SQLiteArtifactStore, *, run: str | None = None) -> ArtifactReferenceToken:
    run = run or str(_EXECUTION.run_id)
    stored = store.put(
        Artifact(
            tenant_id="t1",
            artifact_id="a1",
            run_id=run,
            step_id=None,
            kind="tool_output",
            mime_type="text/plain",
            created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
            data=b"ledger",
            size_bytes=6,
            artifact_class=ArtifactClass.TOOL_OUTPUT,
            producer=ArtifactProvenance(created_by_agent_id="producer", created_by_tool_id="report.build"),
            lineage=ArtifactLineage(
                run_id=run,
                task_id=str(_EXECUTION.task_id),
                attempt_id=str(_EXECUTION.attempt_id),
            ),
        )
    )
    return ArtifactReferenceToken(
        tenant_id=stored.tenant_id,
        artifact_class=stored.artifact_class,
        artifact_id=stored.artifact_id,
        version=stored.version,
        content_digest=stored.content_digest,
    )


def _result(*evidence: dict[str, object]) -> AgentExecutionResult:
    return AgentExecutionResult(
        agent_id="producer",
        run_id=str(_EXECUTION.run_id),
        status=AgentExecutionStatus.COMPLETED,
        evidence=list(evidence),
    )


def test_a_cited_artifact_of_the_run_reaches_the_council_and_is_admitted(tmp_path: Path) -> None:
    store = SQLiteArtifactStore(tmp_path / "artifacts.sqlite")
    token = _stored_token(store)

    refs = agent_result_evidence_refs(
        _result({"artifact_ref": token.model_dump(mode="json")}, {"artifact_ref": {"tenant_id": "t1"}})
    )

    assert refs == (token.content_digest,)
    assert artifact_evidence_admission(store)(_identity(), refs[0]) is None


@pytest.mark.parametrize("case", ["unknown", "other-tenant", "other-run", "forged-digest"])
def test_anything_else_stays_excluded(tmp_path: Path, case: str) -> None:
    store = SQLiteArtifactStore(tmp_path / "artifacts.sqlite")
    other_run = str(canonical_run_id_for_tests("elsewhere")) if case == "other-run" else None
    token = _stored_token(store, run=other_run)
    reference = token.content_digest
    if case == "unknown":
        reference = "ledger-row-7"
    if case == "forged-digest":
        reference = "sha256:" + "0" * 64

    reason = artifact_evidence_admission(store)(
        _identity("t2" if case == "other-tenant" else "t1"),
        validate_evidence_reference_id(reference),
    )

    assert reason == "unknown_evidence_reference"


class _LockedStore(SQLiteArtifactStore):
    def list_for_run(self, tenant_id: str, run_id: str):
        raise sqlite3.OperationalError("database is locked")

    def get_version(self, tenant_id: str, artifact_id: str, version: int):
        raise sqlite3.OperationalError("database is locked")


def test_a_locked_store_admits_nothing_and_makes_the_receipt_stage_unavailable(tmp_path: Path) -> None:
    token = _stored_token(SQLiteArtifactStore(tmp_path / "artifacts.sqlite"))
    locked = _LockedStore(tmp_path / "artifacts.sqlite")

    reason = artifact_evidence_admission(locked)(_identity(), validate_evidence_reference_id(token.content_digest))

    assert reason == "evidence_store_unavailable"
    with pytest.raises(VerificationStageUnavailableError):
        ArtifactStoreReceiptDigestResolver(locked).digest_of(token.to_marker(), tenant_id="t1", execution=_EXECUTION)
