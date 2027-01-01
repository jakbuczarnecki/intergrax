# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

"""Per-delivery decisions of the Kafka worker: envelope, position and message faults."""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from intergrax.contracts.attempt_lifecycle import AttemptLifecycleError
from intergrax.contracts.execution_terminal import ExecutionTerminalError
from intergrax.contracts.npsc5f_compatibility import Npsc5fCompatibilityError
from intergrax.queueing.providers.tenant_coverage import TenantCoverage
from intergrax.runtime.background_execution.identity_persistence import (
    BackgroundExecutionIdentityPersistence,
)
from intergrax.runtime.background_execution.transport_ref import (
    BackgroundTransportExecutionRef,
)
from intergrax.runtime.execution.attempt_lifecycle.service import AttemptLifecycleService
from intergrax.runtime.execution.execution_terminal.persistence import (
    validate_terminal_run_id_consistency,
)
from intergrax.runtime.execution.execution_terminal.service import ExecutionTerminalService


@dataclass(frozen=True, slots=True)
class KafkaMessagePosition:
    topic: str
    partition: int
    offset: int


@runtime_checkable
class PositionedMessageConsumer(Protocol):
    def last_message_position(self) -> KafkaMessagePosition | None: ...


# The coverage is the same for every broker worker; the Kafka name stays importable.
KafkaTenantCoverage = TenantCoverage


@dataclass(frozen=True, slots=True)
class KafkaEnvelope:
    """A decoded message that names a tenant and a task, so it can have a status row."""

    task_id: str
    tenant_id: str
    message: dict[str, object]

    def text(self, field: str) -> str:
        """The field as usable text, or "" when it is missing or unusable."""
        value = self.message.get(field)
        return value if isinstance(value, str) and _is_encodable(value) else ""

    @property
    def tenant_is_usable(self) -> bool:
        """False for a blank or padded tenant: later checks would strip it and split its rows."""
        return bool(self.tenant_id) and self.tenant_id == self.tenant_id.strip()

    @property
    def provider(self) -> str:
        return self.text("provider").strip() or "kafka"

    def invalid_field(self) -> str | None:
        """Name the first field the worker cannot process, or None."""
        message = self.message
        for field in ("run_id", "task_name", "idempotency_key", "correlation_id", "provider"):
            value = message.get(field)
            if value is None and field not in ("run_id", "task_name"):
                continue
            if not isinstance(value, str) or not _is_encodable(value):
                return field
        provider = message.get("provider")
        if provider and not str(provider).strip():
            return "provider"
        payload = message.get("payload") or message.get("payload_base64", "")
        if not isinstance(payload, str):
            return "payload"
        try:
            base64.b64decode(payload.encode("ascii"))
        except ValueError:  # binascii.Error and UnicodeEncodeError
            return "payload"
        return None


def _is_encodable(text: str) -> bool:
    """JSON can carry lone surrogates, which no store or topic can take."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def parse_envelope(payload: bytes) -> KafkaEnvelope | None:
    """Return None for bytes that can never be decoded or name no usable tenant and task."""
    envelope = parse_named_task(payload)
    return envelope if envelope is not None and envelope.tenant_is_usable else None


def parse_named_task(payload: bytes) -> KafkaEnvelope | None:
    """
    Return None for bytes that can never be decoded or name no task.

    A task is named by a task id and a tenant text, so its status row can be found. The tenant is
    taken as sent, also when it is blank or padded (``tenant_is_usable``).
    """
    try:
        message = json.loads(payload.decode("utf-8"))
    except (ValueError, RecursionError):  # ValueError: bad encoding or JSON, oversized number
        return None
    if not isinstance(message, dict):
        return None
    task_id = message.get("task_id")
    tenant_id = message.get("tenant_id")
    if not isinstance(task_id, str) or not task_id.strip() or not _is_encodable(task_id):
        return None
    if not isinstance(tenant_id, str) or not _is_encodable(tenant_id):
        return None
    return KafkaEnvelope(task_id=task_id, tenant_id=tenant_id, message=message)


def find_authority_record_fault(
    envelope: KafkaEnvelope,
    *,
    identity_persistence: BackgroundExecutionIdentityPersistence,
    attempt_lifecycle: AttemptLifecycleService,
    execution_terminal: ExecutionTerminalService,
) -> Exception | None:
    """
    Read the message's durable authority records and return the error of an invalid one.

    Read only. An error that does not clearly come from stored data propagates: the caller
    must then treat it as an infrastructure fault.
    """
    try:
        persisted = identity_persistence.load(
            BackgroundTransportExecutionRef(
                tenant_id=envelope.tenant_id,
                provider=envelope.provider,
                transport_task_id=envelope.task_id,
            )
        )
        if persisted is None:
            return None
        terminal = execution_terminal.get_terminal_record(
            tenant_id=envelope.tenant_id.strip(),
            task_id=str(persisted.task_id),
        )
        if terminal is not None:
            validate_terminal_run_id_consistency(terminal, persisted.run_id)
        try:
            attempt_lifecycle.get_active_attempt_id(
                tenant_id=envelope.tenant_id.strip(),
                run_id=persisted.run_id,
            )
        except (TypeError, ValueError) as exc:
            # The service wraps store failures, so these come from decoding the record.
            return exc
    except (Npsc5fCompatibilityError, ExecutionTerminalError) as exc:
        return exc
    except AttemptLifecycleError as exc:
        # The service chains a store failure as the cause. An invalid record has none,
        # or the decode error of its bytes.
        if exc.__cause__ is None or isinstance(exc.__cause__, (UnicodeDecodeError, json.JSONDecodeError)):
            return exc
        raise
    except RuntimeError as exc:
        # Identity persistence wraps an undecodable record as RuntimeError from ValueError.
        if isinstance(exc.__cause__, ValueError):
            return exc
        raise
    return None
