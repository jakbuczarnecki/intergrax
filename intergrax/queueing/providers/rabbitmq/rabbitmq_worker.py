# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

import hashlib
import logging
import socket
import time
from collections.abc import Callable

from intergrax.queueing.contracts.message_consumer import (
    MessageConsumer,
    ReceivedMessage,
    SettlingMessageConsumer,
)
from intergrax.queueing.contracts.task_queue import TERMINAL_TASK_STATUSES, TaskStatus
from intergrax.queueing.providers.broker_worker_base import (
    BrokerWorkerBase,
    is_handler_or_message_fault,
    redelivery_failure_message,
)
from intergrax.queueing.providers.kafka.kafka_delivery import KafkaEnvelope, parse_named_task
from intergrax.queueing.providers.tenant_coverage import TenantCoverage, record_refused_record
from intergrax.queueing.worker.execution import IdempotencyLockConflictError
from intergrax.runtime.background_execution.identity_persistence import (
    BackgroundExecutionIdentityPersistence,
)
from intergrax.runtime.execution.attempt_lifecycle.service import AttemptLifecycleService
from intergrax.runtime.execution.execution_terminal.service import ExecutionTerminalService
from intergrax.runtime.observability.causal_evidence_persistence import (
    CausalEvidencePersistence,
)

_LOGGER = logging.getLogger(__name__)
_FIRST_POLL_PAUSE_SECONDS = 1.0
_MAX_POLL_PAUSE_SECONDS = 30.0
# A message that came back this often is given up. With the growing pause an error that returns it
# is tried for about eight minutes.
_MAX_REDELIVERIES = 20
_REDELIVERY_COUNT_TTL_SECONDS = 30 * 24 * 60 * 60
_TERMINAL_STATUS_VALUES = frozenset(status.value.encode("utf-8") for status in TERMINAL_TASK_STATUSES)
# AMQP reply codes that name a fault of the setup (access, precondition, protocol use).
_PERMANENT_REPLY_CODES = frozenset({402, 403, 406, 502, 503, 504, 505, 506, 530, 540})


def _has_name_resolution_failure(error: BaseException) -> bool:
    """True when the error, or one in its shown chain (cause, or unsuppressed context), is ``socket.gaierror``."""
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        if isinstance(current, socket.gaierror):
            return True
        seen.add(id(current))
        current = current.__cause__ or (None if current.__suppress_context__ else current.__context__)
    return False


def _is_transient_poll_error(error: Exception) -> bool:
    """True for a lost or refused connection or a failed name resolution; anything unknown is not."""
    # The consumer wraps a failed reopening; the cause says why it failed.
    reason = error
    if type(error) is RuntimeError and isinstance(error.__cause__, Exception):
        reason = error.__cause__
    # A permanent error stays permanent whatever was being handled when it was raised.
    if _is_permanent_broker_error(reason):
        return False
    if _has_name_resolution_failure(error) or isinstance(reason, (ConnectionError, TimeoutError)):
        return True
    try:
        from pika import exceptions
    except ImportError:
        return False
    if isinstance(reason, (exceptions.ConnectionClosed, exceptions.ChannelClosed)):
        return True
    return isinstance(reason, (exceptions.AMQPConnectionError, exceptions.ChannelWrongStateError))


def _is_permanent_broker_error(error: BaseException) -> bool:
    """True for a refused login, protocol or access; these need a changed setup."""
    try:
        from pika import exceptions
    except ImportError:
        return False
    if isinstance(
        error,
        (
            exceptions.AuthenticationError,
            exceptions.ProbableAuthenticationError,
            exceptions.ProbableAccessDeniedError,
            exceptions.IncompatibleProtocolError,
        ),
    ):
        return True
    if isinstance(error, (exceptions.ConnectionClosed, exceptions.ChannelClosed)):
        return error.reply_code in _PERMANENT_REPLY_CODES
    return False


class RabbitMQWorker(BrokerWorkerBase):
    """
    Thin RabbitMQ worker adapter.

    Responsibilities:
    - Poll transport via MessageConsumer
    - Delegate raw payload to BrokerWorkerBase.process_message()
    - Poll again after a transient transport error, with a bounded, growing pause
    - With ``tenant_coverage``, drop a message the coverage does not admit
    - With a ``SettlingMessageConsumer``, acknowledge a message only once it is settled: its
      terminal status is stored, its refusal is recorded, or it names no task. Anything else
      returns it to the queue (at least once), at most ``_MAX_REDELIVERIES`` times.

    All workers reading one queue need the same ``tenant_coverage``: a worker refuses and removes
    a message it does not cover, so a worker that would run it never gets it.

    With another consumer a message is taken as that consumer's ``poll`` gives it.

    Does NOT:
    - Implement execution logic
    - Retry a task
    - Implement DLQ
    - Expose vendor API
    """

    def __init__(
        self,
        *,
        consumer: MessageConsumer,
        registry,
        kv_store,
        idempotency_store=None,
        identity_persistence: BackgroundExecutionIdentityPersistence,
        causal_evidence_persistence: CausalEvidencePersistence,
        attempt_lifecycle: AttemptLifecycleService,
        execution_terminal: ExecutionTerminalService,
        poll_timeout_seconds: float = 1.0,
        tenant_coverage: TenantCoverage | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(
            registry=registry,
            kv_store=kv_store,
            idempotency_store=idempotency_store,
            identity_persistence=identity_persistence,
            causal_evidence_persistence=causal_evidence_persistence,
            attempt_lifecycle=attempt_lifecycle,
            execution_terminal=execution_terminal,
        )
        self._consumer: MessageConsumer = consumer
        self._poll_timeout_seconds = poll_timeout_seconds
        self._tenant_coverage = tenant_coverage
        self._sleep = sleep
        # The received message needs no redelivery whatever happens next.
        self._settled = False
        # With redelivery the status goes last, so a terminal status always has its result.
        self._writes_status_last = isinstance(consumer, SettlingMessageConsumer)

    def _records_failure(self, error: Exception, *, from_handler: bool) -> bool:
        """With redelivery an error that is not the task's fault leaves the task open."""
        if not isinstance(self._consumer, SettlingMessageConsumer):
            return True
        return is_handler_or_message_fault(error, from_handler=from_handler)

    def _failure_message(self, error: Exception) -> str:
        return redelivery_failure_message(error)

    def _store_outcome(self, **outcome) -> None:
        super()._store_outcome(**outcome)
        self._settled = True

    def start(self) -> None:
        """
        Start infinite polling loop.

        This is a blocking call.

        An error that was recorded as the task's failure ends the loop after the message is
        acknowledged. With redelivery, any other error of a message returns it to the queue and
        the loop goes on.
        """

        consumer = self._consumer
        settling = consumer if isinstance(consumer, SettlingMessageConsumer) else None
        pause = _FIRST_POLL_PAUSE_SECONDS
        redelivery_pause = _FIRST_POLL_PAUSE_SECONDS
        while True:
            try:
                if settling is None:
                    message = consumer.poll(timeout_seconds=self._poll_timeout_seconds)
                else:
                    message = settling.receive(timeout_seconds=self._poll_timeout_seconds)
            except Exception as exc:
                if not _is_transient_poll_error(exc):
                    raise
                _LOGGER.warning(
                    "RabbitMQ worker could not poll (%s), polls again in %.0f s",
                    type(exc.__cause__ or exc).__name__,
                    pause,
                )
                self._sleep(pause)
                pause = min(pause * 2, _MAX_POLL_PAUSE_SECONDS)
                continue
            pause = _FIRST_POLL_PAUSE_SECONDS

            if message is None:
                continue

            if settling is None:
                self._handle(message)
            elif self._deliver(settling, message):
                redelivery_pause = _FIRST_POLL_PAUSE_SECONDS
            else:
                self._sleep(redelivery_pause)
                redelivery_pause = min(redelivery_pause * 2, _MAX_POLL_PAUSE_SECONDS)

    def _deliver(self, consumer: SettlingMessageConsumer, message: ReceivedMessage) -> bool:
        """Process one message and settle it. False: it went back to the queue."""
        self._settled = False
        try:
            self._process_received(message)
            self._settled = True
        except Exception as exc:
            if self._settled:
                raise
            _LOGGER.error("RabbitMQ worker returns a message to the queue: %s", type(exc).__name__)
            return False
        finally:
            if self._settled:
                consumer.acknowledge()
            else:
                consumer.release()
        return True

    def _process_received(self, message: ReceivedMessage) -> None:
        """Return when the message is settled; raise while it is not."""
        payload = message.payload
        envelope = parse_named_task(payload)
        coverage = self._tenant_coverage
        if envelope is None:
            # No status row can name it, so it is not delivered again whatever happens.
            self._settled = True
            if coverage is not None:
                _LOGGER.error("RabbitMQ worker drops an unusable message")
                return
            self.process_message(raw_payload=payload)
            return

        # A covered tenant in another spelling is not another tenant: its task ends FAILED below.
        if coverage is not None and not coverage.admits(envelope.tenant_id.strip(), envelope.text("task_name")):
            self._refuse(envelope, coverage, payload)
            return

        count_key = f"rabbitmq-redelivery:{_digest(payload)}"
        # A redelivery of a settled task must neither run nor overwrite it.
        status = self._kv_store.get(envelope.tenant_id, self._status_key(envelope.task_id))
        if status not in _TERMINAL_STATUS_VALUES:
            # A blank tenant can never run. With a coverage only its own spelling of a tenant is run.
            unusable_tenant = not envelope.tenant_id.strip() or (coverage is not None and not envelope.tenant_is_usable)
            invalid_field = "tenant_id" if unusable_tenant else envelope.invalid_field()
            if invalid_field is not None:
                self._record_given_up(envelope, f"invalid_message: field {invalid_field}")
                return
            before = 0
            if message.redelivered:
                before = int(self._kv_store.get(envelope.tenant_id, count_key) or 0)
                if before >= _MAX_REDELIVERIES:
                    self._record_given_up(
                        envelope,
                        f"redelivery_limit_exceeded: outcome uncertain after {before} redeliveries",
                    )
                    self._kv_store.delete(envelope.tenant_id, count_key)
                    return
                # Counted before the run, so a run that ends the process is counted too.
                self._count_redeliveries(envelope.tenant_id, count_key, before + 1)
            try:
                self.process_message(raw_payload=payload)
            except IdempotencyLockConflictError:
                # Another delivery still holds the claim: waiting for it is not a failed attempt.
                if message.redelivered:
                    self._count_redeliveries(envelope.tenant_id, count_key, before)
                raise

        if message.redelivered:
            self._kv_store.delete(envelope.tenant_id, count_key)

    def _count_redeliveries(self, tenant_id: str, key: str, count: int) -> None:
        self._kv_store.set(
            tenant_id=tenant_id,
            key=key,
            value=str(count).encode("ascii"),
            ttl_seconds=_REDELIVERY_COUNT_TTL_SECONDS,
        )

    def _record_given_up(self, envelope: KafkaEnvelope, error_message: str) -> None:
        """Store FAILED for a message that will not be run. A failed write raises."""
        error_message = error_message.replace("|", "/")
        _LOGGER.error("RabbitMQ worker records FAILED: task_id=%r %s", envelope.task_id, error_message)
        self._store_outcome(
            tenant_id=envelope.tenant_id,
            task_id=envelope.task_id,
            task_name=envelope.text("task_name"),
            provider=envelope.text("provider").strip() or "rabbitmq",
            status=TaskStatus.FAILED,
            result_record=f"{TaskStatus.FAILED.value}|1|{error_message}|",
        )

    def _refuse(self, envelope: KafkaEnvelope, coverage: TenantCoverage, payload: bytes) -> None:
        """Record a refused message under the host tenant. A failed write raises."""
        _LOGGER.error(
            "RabbitMQ worker refuses a record it does not cover: tenant_id=%r task_id=%r",
            envelope.tenant_id,
            envelope.task_id,
        )
        record_refused_record(
            self._kv_store,
            coverage=coverage,
            entry_id=f"rabbitmq:{_digest(payload)}",
            tenant_id=envelope.tenant_id,
            task_id=envelope.task_id,
            task_name=envelope.text("task_name"),
            position="rabbitmq",
        )

    def _handle(self, payload: bytes) -> None:
        """A message of a consumer without a settle step: it will not come back."""
        coverage = self._tenant_coverage
        if coverage is not None:
            envelope = parse_named_task(payload)
            if envelope is None:
                _LOGGER.error("RabbitMQ worker drops an unusable message")
                return
            if not coverage.admits(envelope.tenant_id.strip(), envelope.text("task_name")):
                self._refuse(envelope, coverage, payload)
                return
            if not envelope.tenant_is_usable:
                self._record_given_up(envelope, "invalid_message: field tenant_id")
                return

        self.process_message(raw_payload=payload)


def _digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()[:32]
