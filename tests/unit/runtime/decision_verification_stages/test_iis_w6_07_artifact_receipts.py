# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Receipt stage over the artifact store: only the store proves a cited artifact (IIS-W6-07)."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import UTC, datetime
from types import SimpleNamespace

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
from intergrax.contracts.decision_record import candidate_decision
from intergrax.contracts.decision_verification import VerificationStageOutcome
from intergrax.contracts.decision_verification_stage import VerificationStageUnavailableError
from intergrax.contracts.execution_identity import (
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    reset_active_execution_identity,
)
from intergrax.runtime.execution.agent_runtime_context import RuntimeContext
from intergrax.runtime.execution.artifact_receipt_composition import compose_artifact_receipt_stage
from intergrax.runtime.nexus.artifacts.context_reference import ArtifactReferenceToken
from intergrax.runtime.nexus.artifacts.models import Artifact
from intergrax.runtime.nexus.artifacts.sqlite_artifact_store import SQLiteArtifactStore
from intergrax.runtime.nexus.orchestration.goal_completion import GOAL_CRITERION_ARTIFACT_KIND
from intergrax.runtime.nexus.tools.plan_context_invocation import _spill_large_tool_output
from testing_support.builder import canonical_run_id_for_tests, canonical_task_id_for_tests

pytestmark = pytest.mark.unit

_EXECUTION = DecisionExecutionLineage(
    task_id=canonical_task_id_for_tests("w6-07-receipt"),
    run_id=canonical_run_id_for_tests("w6-07-receipt"),
    attempt_id=mint_attempt_id(),
    execution_id=mint_execution_id(),
)


def _artifact(*, tenant="t1", run=None, task=None, attempt=None, tool="report.build") -> Artifact:
    run = run or str(_EXECUTION.run_id)
    return Artifact(
        tenant_id=tenant,
        artifact_id="a1",
        run_id=run,
        step_id=None,
        kind="tool_output",
        mime_type="text/plain",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        data=b"ledger",
        size_bytes=6,
        artifact_class=ArtifactClass.TOOL_OUTPUT,
        producer=ArtifactProvenance(created_by_agent_id="producer", created_by_tool_id=tool),
        lineage=ArtifactLineage(
            run_id=run,
            task_id=task or str(_EXECUTION.task_id),
            attempt_id=str(_EXECUTION.attempt_id) if attempt is None else attempt or None,
        ),
    )


def _token(artifact: Artifact, **changes) -> dict:
    token = ArtifactReferenceToken(
        tenant_id=artifact.tenant_id,
        artifact_class=artifact.artifact_class,
        artifact_id=artifact.artifact_id,
        version=artifact.version,
        content_digest=artifact.content_digest,
    )
    return {"artifact_ref": {**token.model_dump(mode="json"), **changes}}


async def _verify(store, evidence, *, tenant="t1"):
    candidate = candidate_decision(
        identity=DecisionIdentity(
            decision_id=mint_decision_id(),
            version=initial_decision_version(),
            scope=DecisionScope(namespace="test", subject="receipt"),
            tenant_id=tenant,
            execution=_EXECUTION,
        ),
        artifact_kind=GOAL_CRITERION_ARTIFACT_KIND,
        payload=AgentExecutionResult(
            agent_id="producer",
            run_id=str(_EXECUTION.run_id),
            status=AgentExecutionStatus.COMPLETED,
            evidence=evidence,
        ),
    )
    return await compose_artifact_receipt_stage(store).stage.verify(candidate)


async def test_a_tool_artifact_of_this_attempt_satisfies_the_stage(tmp_path):
    store = SQLiteArtifactStore(tmp_path / "artifacts.sqlite")
    stored = store.put(_artifact())

    record = await _verify(store, [_token(stored)])

    assert record.outcome is VerificationStageOutcome.PASSED


@pytest.mark.parametrize(
    "overrides",
    [
        {"tenant": "t2"},
        {"run": str(canonical_run_id_for_tests("other-run"))},
        {"task": str(canonical_task_id_for_tests("other-task"))},
        {"attempt": str(mint_attempt_id())},
        {"attempt": ""},
        {"tool": None},
    ],
    ids=["foreign-tenant", "other-run", "other-task", "other-attempt", "no-attempt", "not-tool-produced"],
)
async def test_an_artifact_that_is_not_proof_of_this_attempt_is_refused(tmp_path, overrides):
    store = SQLiteArtifactStore(tmp_path / "artifacts.sqlite")
    stored = store.put(_artifact(**overrides))

    record = await _verify(store, [_token(stored)])

    assert record.outcome is VerificationStageOutcome.CHALLENGED
    assert record.challenge.requirement_code == "verification.receipt.unresolved"


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        ({"content_digest": "sha256:" + "0" * 64}, "verification.receipt.digest_mismatch"),
        ({"artifact_id": "absent"}, "verification.receipt.unresolved"),
        ({"version": 2}, "verification.receipt.unresolved"),
        ({"version": 0}, "verification.receipt.unresolved"),
    ],
    ids=["digest", "absent", "absent-version", "malformed"],
)
async def test_a_fabricated_citation_is_refused(tmp_path, changes, code):
    store = SQLiteArtifactStore(tmp_path / "artifacts.sqlite")
    stored = store.put(_artifact())

    record = await _verify(store, [_token(stored, **changes)])

    assert record.challenge.requirement_code == code


async def test_a_result_without_a_citation_is_refused(tmp_path):
    record = await _verify(SQLiteArtifactStore(tmp_path / "artifacts.sqlite"), [{"claim": "done"}])

    assert record.challenge.requirement_code == "verification.receipt.missing"


async def test_an_unreadable_store_makes_the_stage_unavailable(tmp_path):
    store = SQLiteArtifactStore(tmp_path / "artifacts.sqlite")
    cited = _token(store.put(_artifact()))

    class _Broken(SQLiteArtifactStore):
        def get_version(self, tenant_id, artifact_id, version):
            raise OSError("unreadable")

    with pytest.raises(VerificationStageUnavailableError):
        await _verify(_Broken(tmp_path / "artifacts.sqlite"), [cited])


@contextmanager
def _active_execution(*, attempt=None):
    token = bind_active_execution_identity(
        run_id=_EXECUTION.run_id,
        attempt_id=attempt or _EXECUTION.attempt_id,
        execution_id=_EXECUTION.execution_id,
        task_id=_EXECUTION.task_id,
    )
    try:
        yield
    finally:
        reset_active_execution_identity(token)


def _state(store, *, run=None, tenant="t1"):
    return SimpleNamespace(
        context=SimpleNamespace(artifact_store=store),
        tenant_id=tenant,
        run_id=run or str(_EXECUTION.run_id),
        request=SimpleNamespace(agent_id="producer", task_id=_EXECUTION.task_id),
        add_artifact=lambda ref: None,
        trace_event=lambda **_: None,
    )


def _spilled_citation(store, **state) -> list:
    visible = _spill_large_tool_output(_state(store, **state), "ledger row\n" * 4000, tool_id="report.build")
    marker = visible[visible.index("artifact://") :].rstrip("]")
    return [{"artifact_ref": ArtifactReferenceToken.from_marker(marker).model_dump(mode="json")}]


async def test_spilled_tool_output_is_proof_of_its_own_attempt(tmp_path):
    store = SQLiteArtifactStore(tmp_path / "artifacts.sqlite")
    with _active_execution():
        evidence = _spilled_citation(store)

    record = await _verify(store, evidence)

    assert record.outcome is VerificationStageOutcome.PASSED


@pytest.mark.parametrize(
    "writer",
    [
        {"attempt": mint_attempt_id()},
        {"run": str(canonical_run_id_for_tests("other-run"))},
        {"tenant": "t2"},
        {"bound": False},
    ],
    ids=["other-attempt", "other-run", "other-tenant", "no-active-identity"],
)
async def test_spilled_tool_output_of_another_execution_is_refused(tmp_path, writer):
    store = SQLiteArtifactStore(tmp_path / "artifacts.sqlite")
    state = {key: writer[key] for key in ("run", "tenant") if key in writer}
    if writer.get("bound", True):
        with _active_execution(attempt=writer.get("attempt")):
            evidence = _spilled_citation(store, **state)
    else:
        evidence = _spilled_citation(store, **state)

    record = await _verify(store, evidence)

    assert record.challenge.requirement_code == "verification.receipt.unresolved"


def test_the_artifact_gateway_stamps_the_active_identity_and_invents_none(tmp_path):
    store = SQLiteArtifactStore(tmp_path / "artifacts.sqlite")
    context = SimpleNamespace(artifact_store=store)

    def written():
        ref = RuntimeContext.create_artifact(
            context, state=_state(store), kind="report", mime_type="text/plain", data=b"ledger"
        )
        return store.get_version("t1", ref.artifact_id, 1).lineage

    with _active_execution():
        stamped = written()
    unbound = written()

    assert (stamped.task_id, stamped.attempt_id) == (str(_EXECUTION.task_id), str(_EXECUTION.attempt_id))
    assert unbound.attempt_id is None and unbound.execution_id is None
