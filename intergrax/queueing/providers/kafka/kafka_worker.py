# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

import hashlib
import json
import logging

from intergrax.background_tasks.events import TaskEvent, TaskEventEmitter, TaskEventName
from intergrax.contracts.idempotency_store import (
    IdempotencyLedgerSchemaError,
    IdempotencyOperationConflictError,
    IdempotencyStoredRecordUnreadableError,
    InvocationUncertaintyError,
)
from intergrax.integrations.providers.message_bus.kafka.config import KafkaIntegrationConfig
from intergrax.integrations.providers.message_bus.kafka.lifecycle import KafkaTaskLifecycleEmitter
from intergrax.queueing.contracts.message_consumer import MessageConsumer
from intergrax.queueing.contracts.message_producer import MessageRejectedError
from intergrax.queueing.contracts.task_queue import TERMINAL_TASK_STATUSES, TaskStatus
from intergrax.queueing.providers.broker_worker_base import BrokerWorkerBase
from intergrax.queueing.providers.kafka.kafka_delivery import (
    KafkaEnvelope,
    KafkaTenantCoverage,
    PositionedMessageConsumer,
    find_authority_record_fault,
    parse_envelope,
)
from intergrax.queueing.task_index import record_task_index
from intergrax.queueing.worker.registry import UnknownTaskError
from intergrax.runtime.background_execution.identity_persistence import (
    BackgroundExecutionIdentityPersistence,
)
from intergrax.runtime.execution.attempt_lifecycle.service import AttemptLifecycleService
from intergrax.runtime.execution.execution_terminal.service import ExecutionTerminalService
from intergrax.runtime.observability.causal_evidence_persistence import (
    CausalEvidencePersistence,
)

_LOGGER = logging.getLogger(__name__)
_TERMINAL_STATUS_VALUES = frozenset(status.value.encode("utf-8") for status in TERMINAL_TASK_STATUSES)
# A ledger row that exists but cannot be used stays so on every redelivery. An unavailable
# ledger raises the client's own error instead and is not listed. Membership is by exact type:
# a subclass may name a condition of the deployment (RedisClusterLegacyGuardError does), so it
# holds the message until it is listed here on purpose.
_UNUSABLE_LEDGER_ENTRY_ERRORS = (
    IdempotencyStoredRecordUnreadableError,
    IdempotencyLedgerSchemaError,
    IdempotencyOperationConflictError,
)


class _FailureTrackingEmitter(TaskEventEmitter):
    """Remember that a FAILED event went out: the last step of recording a failure."""

    def __init__(self, inner: TaskEventEmitter | None) -> None:
        self._inner = inner
        self.failure_published = False

    def emit(self, event: TaskEvent) -> None:
        if self._inner is not None:
            try:
                self._inner.emit(event)
            except MessageRejectedError as exc:
                # The broker will refuse it on every redelivery: stopping would loop forever.
                # The outcome is in the status store, so the event is given up and logged.
                _LOGGER.error(
                    "Kafka lifecycle event %s is lost, rejected by the broker: task_id=%s topic=%s: %s",
                    event.name.value,
                    event.task_id,
                    exc.topic,
                    exc,
                )
        if event.name is TaskEventName.FAILED:
            self.failure_published = True


class KafkaWorker(BrokerWorkerBase):
    """
    Thin Kafka worker adapter.

    Responsibilities:
    - Poll transport via MessageConsumer
    - Delegate raw payload to BrokerWorkerBase.process_message()
    - Commit the Kafka offset only after the message's terminal outcome is recorded;
      otherwise raise without committing, so a restart redelivers it

    A commit without a status row is a message that cannot be decoded or names no usable
    tenant and task, or, with ``tenant_coverage``, a tenant the worker does not cover.
    """

    def __init__(
        self,
        *,
        consumer: MessageConsumer,
        registry,
        kv_store,
        config: KafkaIntegrationConfig,
        lifecycle_emitter: KafkaTaskLifecycleEmitter | None = None,
        idempotency_store=None,
        identity_persistence: BackgroundExecutionIdentityPersistence,
        causal_evidence_persistence: CausalEvidencePersistence,
        attempt_lifecycle: AttemptLifecycleService,
        execution_terminal: ExecutionTerminalService,
        poll_timeout_seconds: float = 1.0,
        tenant_coverage: KafkaTenantCoverage | None = None,
    ) -> None:
        self._tenant_coverage = tenant_coverage
        self._lifecycle = _FailureTrackingEmitter(lifecycle_emitter)
        super().__init__(
            registry=registry,
            kv_store=kv_store,
            idempotency_store=idempotency_store,
            event_emitter=self._lifecycle,
            provider_name="kafka",
            identity_persistence=identity_persistence,
            causal_evidence_persistence=causal_evidence_persistence,
            attempt_lifecycle=attempt_lifecycle,
            execution_terminal=execution_terminal,
        )
        self._consumer: MessageConsumer = consumer
        self._config = config
        self._poll_timeout_seconds = poll_timeout_seconds

    _checks_result_shape = True
    _writes_status_last = True

    def _records_failure(self, error: Exception, *, from_handler: bool) -> bool:
        """Only the handler or the message itself can fail a task; anything else is redelivered."""
        return from_handler or type(error) in (
            UnknownTaskError,
            InvocationUncertaintyError,
            *_UNUSABLE_LEDGER_ENTRY_ERRORS,
        )

    def _failure_message(self, error: Exception) -> str:
        if type(error) in _UNUSABLE_LEDGER_ENTRY_ERRORS:
            return f"Invocation outcome uncertain, ledger entry unusable: {error}"
        return str(error)

    def _emit_acknowledged(
        self,
        *,
        task_id: str,
        tenant_id: str,
        run_id: str,
        task_name: str,
        idempotency_key: str | None,
        correlation_id: str | None,
    ) -> None:
        if self._event_emitter is None:
            return
        self._event_emitter.emit(
            TaskEvent(
                name=TaskEventName.ACKNOWLEDGED,
                task_id=task_id,
                tenant_id=tenant_id,
                run_id=run_id,
                task_name=task_name,
                provider=self._provider_name,
                correlation_id=correlation_id,
                idempotency_key=idempotency_key,
            )
        )

    def start(self) -> None:
        """
        Start infinite polling loop. This is a blocking call.

        Raises when a message's outcome could not be recorded. Polling on would let a
        later commit cover the failed offset.
        """

        while True:
            payload = self._consumer.poll(timeout_seconds=self._poll_timeout_seconds)

            if payload is None:
                continue

            handled = False
            cause = "interrupted"
            try:
                self._handle(payload)
                handled = True
            except Exception as exc:
                cause = type(exc).__name__
                raise
            finally:
                if not handled:
                    _LOGGER.error("Kafka worker stops without committing %s: %s", self._position(), cause)

    def _handle(self, payload: bytes) -> None:
        envelope = parse_envelope(payload)
        if envelope is None:
            _LOGGER.error("Kafka worker skips an unusable message at %s", self._position())
            self._commit()
            return

        coverage = self._tenant_coverage
        if coverage is not None and envelope.tenant_id not in coverage.tenant_ids:
            self._refuse_uncovered_tenant(envelope, host_tenant_id=coverage.host_tenant_id)
            return

        # A redelivery of a settled task must neither run nor overwrite it.
        status = self._kv_store.get(envelope.tenant_id, self._status_key(envelope.task_id))
        if status not in _TERMINAL_STATUS_VALUES:
            invalid_field = envelope.invalid_field()
            if invalid_field is not None:
                self._record_message_fault(envelope, f"invalid_message: field {invalid_field}")
                return
            fault = find_authority_record_fault(
                envelope,
                identity_persistence=self._identity_persistence,
                attempt_lifecycle=self._attempt_lifecycle,
                execution_terminal=self._execution_terminal,
            )
            if fault is not None:
                self._record_message_fault(envelope, f"invalid_authority_record: outcome uncertain: {fault}")
                return

            self._lifecycle.failure_published = False
            try:
                self.process_message(raw_payload=payload)
            except Exception:
                # Fully recorded as FAILED: settled. Anything else stays uncommitted.
                if not self._lifecycle.failure_published:
                    raise
                self._commit()
                return

        self._emit_acknowledged(
            task_id=envelope.task_id,
            tenant_id=envelope.tenant_id,
            run_id=envelope.text("run_id"),
            task_name=envelope.text("task_name"),
            idempotency_key=envelope.text("idempotency_key") or None,
            correlation_id=envelope.text("correlation_id") or None,
        )
        self._commit()

    def _refuse_uncovered_tenant(self, envelope: KafkaEnvelope, *, host_tenant_id: str) -> None:
        """
        Commit a record of a tenant this worker does not cover, without touching that tenant.

        A status row there would settle the tenant's own pending task. The refusal is logged and
        recorded under the host tenant. A failed write raises.
        """
        position = self._position()
        _LOGGER.error(
            "Kafka worker refuses a record of a tenant it does not cover at %s: tenant_id=%r task_id=%r",
            position,
            envelope.tenant_id,
            envelope.task_id,
        )
        # The task id is the sender's text, so only its digest goes into the key.
        digest = hashlib.sha256(envelope.task_id.encode("utf-8")).hexdigest()[:32]
        refusal = {
            "reason": "tenant_not_covered",
            "tenant_id": envelope.tenant_id,
            "task_id": envelope.task_id,
            "task_name": envelope.text("task_name"),
            "position": position,
        }
        self._kv_store.set(
            tenant_id=host_tenant_id,
            key=f"refused-record:{position}:{digest}",
            value=json.dumps(refusal).encode("utf-8"),
        )
        self._commit()

    def _record_message_fault(self, envelope: KafkaEnvelope, error_message: str) -> None:
        """Record FAILED for a fault of the message itself, then commit. A failed write raises."""
        _LOGGER.error("Kafka worker records FAILED for an invalid message at %s", self._position())
        error_message = error_message.replace("|", "/")
        self._kv_store.set(
            tenant_id=envelope.tenant_id,
            key=self._result_key(envelope.task_id),
            value=f"{TaskStatus.FAILED.value}|1|{error_message}|".encode(),
        )
        record_task_index(
            self._kv_store,
            tenant_id=envelope.tenant_id,
            task_id=envelope.task_id,
            task_name=envelope.text("task_name"),
            provider=envelope.provider,
            status=TaskStatus.FAILED,
        )
        self._kv_store.set(
            tenant_id=envelope.tenant_id,
            key=self._status_key(envelope.task_id),
            value=TaskStatus.FAILED.value.encode("utf-8"),
        )
        self._emit_event(
            TaskEventName.FAILED,
            task_id=envelope.task_id,
            tenant_id=envelope.tenant_id,
            run_id=envelope.text("run_id"),
            task_name=envelope.text("task_name"),
            idempotency_key=envelope.text("idempotency_key") or None,
            correlation_id=envelope.text("correlation_id") or None,
            status=TaskStatus.FAILED.value,
            metadata={"error": error_message},
        )
        self._commit()

    def _commit(self) -> None:
        if hasattr(self._consumer, "commit"):
            self._consumer.commit()

    def _position(self) -> str:
        consumer = self._consumer
        position = consumer.last_message_position() if isinstance(consumer, PositionedMessageConsumer) else None
        if position is None:
            return "an unknown position"
        return f"{position.topic} partition={position.partition} offset={position.offset}"
