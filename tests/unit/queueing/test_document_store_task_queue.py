# © Artur Czarnecki. All rights reserved.

"""Unit tests for DocumentStore-backed durable TaskQueue."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
from intergrax.contracts.attempt_lifecycle import AttemptTransitionReason
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
)
from intergrax.contracts.execution_terminal import ExecutionTerminalOutcome
from intergrax.queueing.contracts.task_queue import TaskExecutionIdentity, TaskRequest, TaskStatus
from intergrax.queueing.providers.document_store import DocumentStoreTaskQueue
from intergrax.queueing.providers.document_store.colocated_worker import DocumentStoreTaskWorker
from intergrax.queueing.worker.registry import (
    TaskExecutionRegistry,
    mark_background_task_without_external_side_effects,
)
from intergrax.queueing.worker.result_codec import decode_host_task_result_payload
from intergrax.runtime.background_execution.admission_wiring import (
    wire_background_execution_admission_dependencies,
)
from intergrax.runtime.background_execution.bootstrap import BackgroundExecutionIdentity
from intergrax.runtime.background_execution.transport_ref import BackgroundTransportExecutionRef
from intergrax.runtime.execution.identity_authority import BackgroundTransportIdentity
from intergrax.runtime.observability.document_store_causal_evidence_persistence import (
    wire_causal_evidence_persistence,
)
from intergrax.runtime.task.nexus_worker_execution import NexusTaskWorkerOutput
from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore
from intergrax.tools.execution_models import ToolExecutionResult
from intergrax.utils.attribute_access import optional
from pydantic import BaseModel
from testing_support.cross_process_spine.durable_document_store import SqliteFileDocumentStore
from testing_support.uca6c_process_restart_durable_document_store import (
    ProcessRestartQualificationDocumentStore,
)

pytestmark = [pytest.mark.unit, pytest.mark.obs_coverage_p1]


class _Out(BaseModel):
    ok: bool = True


def test_enqueue_persists_pending_and_claim_runs() -> None:
    store = ProcessRestartQualificationDocumentStore()
    queue = DocumentStoreTaskQueue(store)
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="t1",
            run_id="r1",
            task_name="demo.task",
            payload=b'{"x":1}',
            idempotency_key="idem-1",
        )
    )
    assert queue.get_status(handle) is TaskStatus.PENDING
    claimed = queue.claim_pending(limit=1)
    assert len(claimed) == 1
    assert queue.get_status(handle) is TaskStatus.RUNNING
    queue.mark_succeeded(handle, output=b"{}")
    assert queue.get_status(handle) is TaskStatus.SUCCEEDED


def test_idempotent_enqueue_reuses_task_id() -> None:
    store = ProcessRestartQualificationDocumentStore()
    queue = DocumentStoreTaskQueue(store)
    first = queue.enqueue(
        TaskRequest(
            tenant_id="t1",
            run_id="r1",
            task_name="demo.task",
            payload=b"{}",
            idempotency_key="same",
        )
    )
    second = queue.enqueue(
        TaskRequest(
            tenant_id="t1",
            run_id="r2",
            task_name="demo.task",
            payload=b"{}",
            idempotency_key="same",
        )
    )
    assert first.task_id == second.task_id


def test_recover_interrupted_running_fail_closed() -> None:
    store = ProcessRestartQualificationDocumentStore()
    queue = DocumentStoreTaskQueue(store)
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="t1",
            run_id="r1",
            task_name="demo.task",
            payload=b"{}",
        )
    )
    queue.claim_pending(limit=1)
    interrupted = queue.recover_interrupted_running()
    assert len(interrupted) == 1
    assert queue.get_status(handle) is TaskStatus.FAILED


def test_worker_executes_registered_handler() -> None:
    store = ProcessRestartQualificationDocumentStore()
    queue = DocumentStoreTaskQueue(store)
    registry = TaskExecutionRegistry()

    @mark_background_task_without_external_side_effects
    def handler(
        *,
        tenant_id: str,
        run_id: str,
        payload: bytes,
        idempotency_key=None,
        execution_identity: BackgroundExecutionIdentity,
    ):
        _ = tenant_id, run_id, payload, idempotency_key, execution_identity
        return ToolExecutionResult.ok(_Out())

    registry.register("demo.task", handler)
    queue.enqueue(
        TaskRequest(
            tenant_id="t1",
            run_id="r1",
            task_name="demo.task",
            payload=b"{}",
        )
    )
    admission = wire_background_execution_admission_dependencies(document_store=store)
    worker = DocumentStoreTaskWorker(
        queue,
        registry,
        identity_persistence=admission.identity_persistence,
        attempt_lifecycle=admission.attempt_lifecycle,
        execution_terminal=admission.execution_terminal,
        causal_evidence_persistence=wire_causal_evidence_persistence(
            document_store=store,
        ),
    )
    assert worker.drain_once() == 1
    rows = queue.list_tasks("t1")
    assert rows
    assert rows[0].status is TaskStatus.SUCCEEDED


_CANONICAL_DOC_PAYLOAD = {"answer": "doc-af0005", "state": "completed"}


def test_document_worker_persists_canonical_host_result(tmp_path: Path) -> None:
    secret = b"af-0005-doc-worker-canonical-32b"
    store = SqliteFileDocumentStore(tmp_path / "tasks.db", cursor_secret=secret)
    queue = DocumentStoreTaskQueue(store, idempotency_store=InMemoryIdempotencyStore())
    registry = TaskExecutionRegistry()
    calls = {"n": 0}

    @mark_background_task_without_external_side_effects
    def handler(
        *,
        tenant_id: str,
        run_id: str,
        payload: bytes,
        idempotency_key=None,
        execution_identity: BackgroundExecutionIdentity,
    ):
        _ = tenant_id, run_id, payload, idempotency_key, execution_identity
        calls["n"] += 1
        return ToolExecutionResult.ok(
            NexusTaskWorkerOutput(result_payload=_CANONICAL_DOC_PAYLOAD),
        )

    registry.register("demo.task", handler)
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="t1",
            run_id="r1",
            task_name="demo.task",
            payload=b"{}",
        ),
    )
    admission = wire_background_execution_admission_dependencies(document_store=store)
    worker = DocumentStoreTaskWorker(
        queue,
        registry,
        identity_persistence=admission.identity_persistence,
        attempt_lifecycle=admission.attempt_lifecycle,
        execution_terminal=admission.execution_terminal,
        causal_evidence_persistence=wire_causal_evidence_persistence(document_store=store),
    )
    assert worker.drain_once() == 1
    durable = queue.get_result(handle)
    assert durable is not None
    assert durable.status is TaskStatus.SUCCEEDED
    assert decode_host_task_result_payload(durable.output) == _CANONICAL_DOC_PAYLOAD
    assert calls["n"] == 1

    store2 = SqliteFileDocumentStore(tmp_path / "tasks.db", cursor_secret=secret)
    queue2 = DocumentStoreTaskQueue(store2, idempotency_store=InMemoryIdempotencyStore())
    reopened = queue2.get_result(handle)
    assert reopened is not None
    assert reopened.output == durable.output
    assert decode_host_task_result_payload(reopened.output) == _CANONICAL_DOC_PAYLOAD


def test_document_worker_failed_result_remains_failed(tmp_path: Path) -> None:
    secret = b"af-0005-doc-worker-failed--32b"
    store = SqliteFileDocumentStore(tmp_path / "tasks.db", cursor_secret=secret)
    queue = DocumentStoreTaskQueue(store, idempotency_store=InMemoryIdempotencyStore())
    registry = TaskExecutionRegistry()
    calls = {"n": 0}

    @mark_background_task_without_external_side_effects
    def handler(
        *,
        tenant_id: str,
        run_id: str,
        payload: bytes,
        idempotency_key=None,
        execution_identity: BackgroundExecutionIdentity,
    ):
        _ = tenant_id, run_id, payload, idempotency_key, execution_identity
        calls["n"] += 1
        return ToolExecutionResult.fail("doc_fail", "document_worker_failed")

    registry.register("demo.task", handler)
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="t1",
            run_id="r1",
            task_name="demo.task",
            payload=b"{}",
        ),
    )
    admission = wire_background_execution_admission_dependencies(document_store=store)
    worker = DocumentStoreTaskWorker(
        queue,
        registry,
        identity_persistence=admission.identity_persistence,
        attempt_lifecycle=admission.attempt_lifecycle,
        execution_terminal=admission.execution_terminal,
        causal_evidence_persistence=wire_causal_evidence_persistence(document_store=store),
    )
    assert worker.drain_once() == 1
    durable = queue.get_result(handle)
    assert durable is not None
    assert durable.status is TaskStatus.FAILED
    assert durable.error_message == "document_worker_failed"
    assert durable.output is None
    assert calls["n"] == 1


def _af0006_doc_carried_identity() -> TaskExecutionIdentity:
    return TaskExecutionIdentity(
        task_id=mint_task_id(),
        run_id=mint_run_id(),
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
    )


def _af0006_doc_alternate_identity() -> TaskExecutionIdentity:
    return TaskExecutionIdentity(
        task_id=mint_task_id(),
        run_id=mint_run_id(),
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
    )


def _af0006_doc_worker(tmp_path: Path, secret: bytes) -> tuple:
    store = SqliteFileDocumentStore(tmp_path / "tasks.db", cursor_secret=secret)
    queue = DocumentStoreTaskQueue(store, idempotency_store=InMemoryIdempotencyStore())
    admission = wire_background_execution_admission_dependencies(document_store=store)
    worker = DocumentStoreTaskWorker(
        queue,
        TaskExecutionRegistry(),
        identity_persistence=admission.identity_persistence,
        attempt_lifecycle=admission.attempt_lifecycle,
        execution_terminal=admission.execution_terminal,
        causal_evidence_persistence=wire_causal_evidence_persistence(document_store=store),
    )
    return store, queue, admission, worker


def test_document_worker_preserves_carried_canonical_identity(tmp_path: Path) -> None:
    secret = b"af0006-doc-worker-preserve-carried-32"
    store, queue, admission, worker = _af0006_doc_worker(tmp_path, secret)
    carried = _af0006_doc_carried_identity()
    recorder: dict = {}

    @mark_background_task_without_external_side_effects
    def handler(
        *,
        tenant_id: str,
        run_id: str,
        payload: bytes,
        idempotency_key=None,
        execution_identity: BackgroundExecutionIdentity,
    ):
        _ = run_id, payload, idempotency_key
        recorder["tenant"] = tenant_id
        recorder["task_id"] = str(execution_identity.task_id)
        recorder["run_id"] = str(execution_identity.run_id)
        recorder["attempt_id"] = str(execution_identity.attempt_id)
        recorder["execution_id"] = str(execution_identity.execution_id)
        return ToolExecutionResult.ok(_Out())

    worker._registry.register("demo.task", handler)
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="t1",
            run_id="transport-r1",
            task_name="demo.task",
            payload=b"{}",
            identity=carried,
        ),
    )
    assert worker.drain_once() == 1
    assert recorder["tenant"] == "t1"
    assert recorder["task_id"] == carried.task_id
    assert recorder["run_id"] == carried.run_id
    assert recorder["attempt_id"] == carried.attempt_id
    assert recorder["execution_id"] == carried.execution_id
    durable = queue.get_result(handle)
    assert durable is not None
    assert durable.status is TaskStatus.SUCCEEDED
    store2 = SqliteFileDocumentStore(tmp_path / "tasks.db", cursor_secret=secret)
    queue2 = DocumentStoreTaskQueue(store2, idempotency_store=InMemoryIdempotencyStore())
    reopened = queue2.get_result(handle)
    assert reopened is not None
    assert reopened.status is TaskStatus.SUCCEEDED


@pytest.mark.parametrize("conflict_field", ["task_id", "run_id", "attempt_id", "execution_id"])
def test_document_worker_refuses_conflicting_carried_identity(
    tmp_path: Path,
    conflict_field: str,
) -> None:
    secret = f"af0006-doc-conflict-{conflict_field}-32".encode()[:32].ljust(32, b"0")
    store, queue, admission, worker = _af0006_doc_worker(tmp_path, secret)
    carried = _af0006_doc_carried_identity()
    alternate = _af0006_doc_alternate_identity()
    preexisting = replace(carried, **{conflict_field: optional(alternate, conflict_field)})
    calls = {"n": 0}

    @mark_background_task_without_external_side_effects
    def handler(**_kwargs):
        calls["n"] += 1
        return ToolExecutionResult.ok(_Out())

    worker._registry.register("demo.task", handler)
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="t1",
            run_id="transport-r1",
            task_name="demo.task",
            payload=b"{}",
            identity=carried,
        ),
    )
    transport_ref = BackgroundTransportExecutionRef(
        tenant_id="t1",
        provider=handle.provider,
        transport_task_id=handle.task_id,
    )
    admission.identity_persistence.store_if_absent(
        transport_ref,
        BackgroundTransportIdentity(
            task_id=preexisting.task_id,
            run_id=preexisting.run_id,
            attempt_id=preexisting.attempt_id,
            execution_id=preexisting.execution_id,
        ),
    )
    assert worker.drain_once() == 1
    assert calls["n"] == 0
    assert queue.get_status(handle) is not TaskStatus.SUCCEEDED


@pytest.mark.parametrize(
    "tamper",
    [
        "foreign_tenant",
        "missing_identity",
        "task_id",
        "run_id",
        "attempt_id",
        "execution_id",
    ],
)
def test_document_worker_refuses_claimed_identity_mismatch(tmp_path: Path, tamper: str) -> None:
    secret = f"af0006-doc-claim-tamper-{tamper}--32".encode()[:32].ljust(32, b"0")
    store, queue, admission, worker = _af0006_doc_worker(tmp_path, secret)
    carried = _af0006_doc_carried_identity()
    calls = {"n": 0}

    @mark_background_task_without_external_side_effects
    def handler(**_kwargs):
        calls["n"] += 1
        return ToolExecutionResult.ok(_Out())

    worker._registry.register("demo.task", handler)
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="t1",
            run_id="transport-r1",
            task_name="demo.task",
            payload=b"{}",
            identity=carried,
        ),
    )
    real_claim = queue.claim_pending

    def _tampered_claim(*args, **kwargs):
        claimed = real_claim(*args, **kwargs)
        if not claimed:
            return claimed
        out = []
        for h, request in claimed:
            if tamper == "foreign_tenant":
                request = replace(request, tenant_id="tenant-foreign")
            elif tamper == "missing_identity":
                request = replace(request, identity=None)
            else:
                alt = _af0006_doc_alternate_identity()
                request = replace(request, identity=replace(carried, **{tamper: optional(alt, tamper)}))
            out.append((h, request))
        return out

    with patch.object(queue, "claim_pending", side_effect=_tampered_claim):
        assert worker.drain_once() == 1
    assert calls["n"] == 0
    row = store.get("intergrax.task_queue.v1:t1", handle.task_id)
    assert row is not None
    assert row.data.get("identity", {}).get("task_id") == carried.task_id


def test_document_worker_refuses_claimed_identity_mismatch_matching_control(tmp_path: Path) -> None:
    secret = b"af0006-doc-claim-match-control--32b"
    store, queue, admission, worker = _af0006_doc_worker(tmp_path, secret)
    carried = _af0006_doc_carried_identity()
    calls = {"n": 0}

    @mark_background_task_without_external_side_effects
    def handler(**_kwargs):
        calls["n"] += 1
        return ToolExecutionResult.ok(_Out())

    worker._registry.register("demo.task", handler)
    queue.enqueue(
        TaskRequest(
            tenant_id="t1",
            run_id="transport-r1",
            task_name="demo.task",
            payload=b"{}",
            identity=carried,
        ),
    )
    assert worker.drain_once() == 1
    assert calls["n"] == 1


def test_document_worker_uses_active_attempt_for_carried_identity(tmp_path: Path) -> None:
    secret = b"af0006-doc-active-attempt-a2-------32"
    store, queue, admission, worker = _af0006_doc_worker(tmp_path, secret)
    carried = _af0006_doc_carried_identity()
    recorder: dict = {}

    @mark_background_task_without_external_side_effects
    def handler(
        *,
        tenant_id: str,
        run_id: str,
        payload: bytes,
        idempotency_key=None,
        execution_identity: BackgroundExecutionIdentity,
    ):
        _ = tenant_id, run_id, payload, idempotency_key
        recorder["attempts"] = recorder.get("attempts", [])
        recorder["attempts"].append(str(execution_identity.attempt_id))
        return ToolExecutionResult.ok(_Out())

    worker._registry.register("demo.task", handler)
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="t1",
            run_id="transport-r1",
            task_name="demo.task",
            payload=b"{}",
            identity=carried,
        ),
    )
    transport_ref = BackgroundTransportExecutionRef(
        tenant_id="t1",
        provider=handle.provider,
        transport_task_id=handle.task_id,
    )
    admission.identity_persistence.store_if_absent(
        transport_ref,
        BackgroundTransportIdentity(
            task_id=carried.task_id,
            run_id=carried.run_id,
            attempt_id=carried.attempt_id,
            execution_id=carried.execution_id,
        ),
    )
    admission.attempt_lifecycle.record_initial_attempt(
        tenant_id="t1",
        run_id=carried.run_id,
        attempt_id=carried.attempt_id,
    )
    a2 = admission.attempt_lifecycle.transition_to_next_attempt(
        tenant_id="t1",
        run_id=carried.run_id,
        expected_attempt_id=carried.attempt_id,
        reason=AttemptTransitionReason.RETRY,
    ).active_attempt_id
    assert worker.drain_once() == 1
    assert recorder["attempts"] == [a2]
    loaded = admission.identity_persistence.load(transport_ref)
    assert loaded is not None
    assert str(loaded.attempt_id) == carried.attempt_id


def _af0007_doc_commit_terminal(
    admission,
    carried: TaskExecutionIdentity,
    outcome: ExecutionTerminalOutcome,
    tenant_id: str = "t1",
) -> None:
    transport_ref = BackgroundTransportExecutionRef(
        tenant_id=tenant_id,
        provider="document_store",
        transport_task_id="doc-af0007-transport",
    )
    admission.identity_persistence.store_if_absent(
        transport_ref,
        BackgroundTransportIdentity(
            task_id=carried.task_id,
            run_id=carried.run_id,
            attempt_id=carried.attempt_id,
            execution_id=carried.execution_id,
        ),
    )
    admission.execution_terminal.commit_terminal_outcome(
        tenant_id=tenant_id,
        task_id=carried.task_id,
        run_id=carried.run_id,
        outcome=outcome,
        reason="af0007",
    )


@pytest.mark.parametrize(
    "tamper",
    [
        "foreign_tenant",
        "missing_identity",
        "task_id",
        "principal_id",
        "trace_id",
        "task_name",
        "payload",
        "run_id",
        "idempotency_key",
    ],
)
def test_document_worker_refuses_non_authoritative_claim(tmp_path: Path, tamper: str) -> None:
    secret = f"af0007-doc-claim-{tamper}-32bytes".encode()[:32].ljust(32, b"0")
    store, queue, _admission, worker = _af0006_doc_worker(tmp_path, secret)
    carried = _af0006_doc_carried_identity()
    calls = {"n": 0}

    @mark_background_task_without_external_side_effects
    def handler(**_kwargs):
        calls["n"] += 1
        return ToolExecutionResult.ok(_Out())

    worker._registry.register("demo.task", handler)
    idem = "idem" if tamper == "idempotency_key" else None
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="t1",
            run_id="transport-r1",
            task_name="demo.task",
            payload=b"{}",
            identity=carried,
            idempotency_key=idem,
        ),
    )
    real_claim = queue.claim_pending

    def _tampered_claim(*args, **kwargs):
        claimed = real_claim(*args, **kwargs)
        if not claimed:
            return claimed
        out = []
        for h, request in claimed:
            if tamper == "foreign_tenant":
                request = replace(request, tenant_id="tenant-foreign")
            elif tamper == "missing_identity":
                request = replace(request, identity=None)
            elif tamper == "task_name":
                request = replace(request, task_name="other.task")
            elif tamper == "payload":
                request = replace(request, payload=b"X")
            elif tamper == "run_id":
                request = replace(request, run_id="other-run")
            elif tamper == "idempotency_key":
                request = replace(request, idempotency_key="other")
            else:
                alt = _af0006_doc_alternate_identity()
                if tamper in ("principal_id", "trace_id"):
                    request = replace(request, identity=replace(carried, **{tamper: f"tamper-{tamper}"}))
                else:
                    request = replace(request, identity=replace(carried, **{tamper: optional(alt, tamper)}))
            out.append((h, request))
        return out

    with patch.object(queue, "claim_pending", side_effect=_tampered_claim):
        assert worker.drain_once() == 1
    assert calls["n"] == 0
    row = store.get("intergrax.task_queue.v1:t1", handle.task_id)
    assert row is not None


@pytest.mark.parametrize("outcome", [ExecutionTerminalOutcome.FAILED, ExecutionTerminalOutcome.CANCELLED])
def test_document_worker_reconciles_unsuccessful_terminal(tmp_path: Path, outcome: ExecutionTerminalOutcome) -> None:
    secret = f"af0007-doc-terminal-{outcome.value}-32b".encode()[:32].ljust(32, b"0")
    store, queue, admission, worker = _af0006_doc_worker(tmp_path, secret)
    carried = _af0006_doc_carried_identity()
    calls = {"n": 0}

    @mark_background_task_without_external_side_effects
    def handler(**_kwargs):
        calls["n"] += 1
        return ToolExecutionResult.ok(_Out())

    worker._registry.register("demo.task", handler)
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="t1",
            run_id="transport-r1",
            task_name="demo.task",
            payload=b"{}",
            identity=carried,
        ),
    )
    _af0007_doc_commit_terminal(admission, carried, outcome)
    row = store.get("intergrax.task_queue.v1:t1", handle.task_id)
    assert row is not None
    # provider on document worker is handle.provider; reentry uses transport_ref tied to document task id
    transport_ref = BackgroundTransportExecutionRef(
        tenant_id="t1",
        provider=handle.provider,
        transport_task_id=handle.task_id,
    )
    admission.identity_persistence.store_if_absent(
        transport_ref,
        BackgroundTransportIdentity(
            task_id=carried.task_id,
            run_id=carried.run_id,
            attempt_id=carried.attempt_id,
            execution_id=carried.execution_id,
        ),
    )
    admission.execution_terminal.commit_terminal_outcome(
        tenant_id="t1",
        task_id=carried.task_id,
        run_id=carried.run_id,
        outcome=outcome,
        reason="af0007-doc",
    )
    assert worker.drain_once() == 1
    assert calls["n"] == 0
    result = queue.get_result(handle)
    assert result is not None and result.status is TaskStatus.FAILED


def test_document_worker_terminal_reentry_identity_mismatch(tmp_path: Path) -> None:
    from intergrax.runtime.background_execution.reentry_admission import (
        BackgroundExecutionReentry,
        BackgroundExecutionReentryDisposition,
        admit_background_execution_reentry,
    )

    secret = b"af0007-doc-terminal-id-mismatch-32b0"
    store, queue, admission, worker = _af0006_doc_worker(tmp_path, secret)
    carried = _af0006_doc_carried_identity()
    calls = {"n": 0}

    @mark_background_task_without_external_side_effects
    def handler(**_kwargs):
        calls["n"] += 1
        return ToolExecutionResult.ok(_Out())

    worker._registry.register("demo.task", handler)
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="t1",
            run_id="transport-r1",
            task_name="demo.task",
            payload=b"{}",
            identity=carried,
        ),
    )
    transport_ref = BackgroundTransportExecutionRef(
        tenant_id="t1",
        provider=handle.provider,
        transport_task_id=handle.task_id,
    )
    admission.identity_persistence.store_if_absent(
        transport_ref,
        BackgroundTransportIdentity(
            task_id=carried.task_id,
            run_id=carried.run_id,
            attempt_id=carried.attempt_id,
            execution_id=carried.execution_id,
        ),
    )
    admission.execution_terminal.commit_terminal_outcome(
        tenant_id="t1",
        task_id=carried.task_id,
        run_id=carried.run_id,
        outcome=ExecutionTerminalOutcome.FAILED,
        reason="af0007-doc",
    )
    real = admit_background_execution_reentry

    def _mismatch_reentry(**kwargs):
        reentry = real(**kwargs)
        if reentry.disposition is BackgroundExecutionReentryDisposition.TERMINAL_ALREADY_RECORDED:
            bad = BackgroundExecutionIdentity(
                tenant_id=reentry.identity.tenant_id,
                task_id=reentry.identity.task_id,
                run_id=reentry.identity.run_id,
                attempt_id=reentry.identity.attempt_id,
                execution_id=mint_execution_id(),
            )
            return BackgroundExecutionReentry(identity=bad, disposition=reentry.disposition)
        return reentry

    with patch(
        "intergrax.queueing.providers.document_store.colocated_worker.admit_background_execution_reentry",
        side_effect=_mismatch_reentry,
    ):
        assert worker.drain_once() == 1
    assert calls["n"] == 0
    assert queue.get_status(handle) is TaskStatus.RUNNING


def test_document_worker_refuses_unresolved_terminal(tmp_path: Path) -> None:
    secret = b"af0007-doc-unresolved-terminal-32b0"
    store, queue, admission, worker = _af0006_doc_worker(tmp_path, secret)
    carried = _af0006_doc_carried_identity()
    calls = {"n": 0}

    @mark_background_task_without_external_side_effects
    def handler(**_kwargs):
        calls["n"] += 1
        return ToolExecutionResult.ok(_Out())

    worker._registry.register("demo.task", handler)
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="t1",
            run_id="transport-r1",
            task_name="demo.task",
            payload=b"{}",
            identity=carried,
        ),
    )
    transport_ref = BackgroundTransportExecutionRef(
        tenant_id="t1",
        provider=handle.provider,
        transport_task_id=handle.task_id,
    )
    admission.identity_persistence.store_if_absent(
        transport_ref,
        BackgroundTransportIdentity(
            task_id=carried.task_id,
            run_id=carried.run_id,
            attempt_id=carried.attempt_id,
            execution_id=carried.execution_id,
        ),
    )
    admission.execution_terminal.commit_terminal_outcome(
        tenant_id="t1",
        task_id=carried.task_id,
        run_id=carried.run_id,
        outcome=ExecutionTerminalOutcome.COMPLETED,
        reason="af0007-doc",
    )
    assert worker.drain_once() == 1
    assert calls["n"] == 0
    assert queue.get_status(handle) is TaskStatus.RUNNING
