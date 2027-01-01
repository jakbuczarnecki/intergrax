# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Callable

from intergrax.queueing.contracts.message_consumer import MessageConsumer
from intergrax.queueing.providers.broker_worker_base import BrokerWorkerBase
from intergrax.queueing.providers.kafka.kafka_delivery import parse_envelope
from intergrax.queueing.providers.tenant_coverage import TenantCoverage, record_refused_record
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
# AMQP reply codes that name a fault of the setup (access, precondition, protocol use).
_PERMANENT_REPLY_CODES = frozenset({402, 403, 406, 502, 503, 504, 505, 506, 530, 540})


def _is_transient_poll_error(error: Exception) -> bool:
    """True for a lost or refused connection; anything unknown is not."""
    # The consumer wraps a failed reopening; the cause says why it failed.
    if type(error) is RuntimeError and isinstance(error.__cause__, Exception):
        error = error.__cause__
    if isinstance(error, (ConnectionError, TimeoutError)):
        return True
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
        return False
    if isinstance(error, (exceptions.ConnectionClosed, exceptions.ChannelClosed)):
        return error.reply_code not in _PERMANENT_REPLY_CODES
    return isinstance(error, (exceptions.AMQPConnectionError, exceptions.ChannelWrongStateError))


class RabbitMQWorker(BrokerWorkerBase):
    """
    Thin RabbitMQ worker adapter.

    Responsibilities:
    - Poll transport via MessageConsumer
    - Delegate raw payload to BrokerWorkerBase.process_message()
    - Poll again after a transient transport error, with a bounded, growing pause
    - With ``tenant_coverage``, drop a message the coverage does not admit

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

    def start(self) -> None:
        """
        Start infinite polling loop.

        This is a blocking call.
        """

        pause = _FIRST_POLL_PAUSE_SECONDS
        while True:
            try:
                payload = self._consumer.poll(timeout_seconds=self._poll_timeout_seconds)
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

            if payload is None:
                continue

            self._handle(payload)

    def _handle(self, payload: bytes) -> None:
        coverage = self._tenant_coverage
        if coverage is not None:
            # The consumer acknowledges on receipt, so a message that is not processed does not return.
            envelope = parse_envelope(payload)
            if envelope is None:
                _LOGGER.error("RabbitMQ worker drops an unusable message")
                return
            if not coverage.admits(envelope.tenant_id, envelope.text("task_name")):
                _LOGGER.error(
                    "RabbitMQ worker refuses a record it does not cover: tenant_id=%r task_id=%r",
                    envelope.tenant_id,
                    envelope.task_id,
                )
                record_refused_record(
                    self._kv_store,
                    coverage=coverage,
                    entry_id=f"rabbitmq:{hashlib.sha256(payload).hexdigest()[:32]}",
                    tenant_id=envelope.tenant_id,
                    task_id=envelope.task_id,
                    task_name=envelope.text("task_name"),
                    position="rabbitmq",
                )
                return

        self.process_message(raw_payload=payload)
