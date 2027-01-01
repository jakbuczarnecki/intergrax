# © Artur Czarnecki. All rights reserved.

"""Governance audit event recording."""

from __future__ import annotations

import threading
from collections import deque
from datetime import UTC, datetime

from intergrax.contracts.agent_runtime_governance import (
    GovernanceAuditEvent,
    GovernanceAuditSinkPort,
    ToolAuthorizationDecision,
    ToolAuthorizationRequest,
    mint_governance_audit_event_id,
)
from intergrax.logging import IntergraxLogging

DEFAULT_IN_MEMORY_AUDIT_CAPACITY = 10_000


class InMemoryGovernanceAuditSink:
    """Process-local audit sink that keeps the newest ``capacity`` events.

    A full sink drops the oldest event; ``dropped_event_count`` says how many are gone.
    """

    def __init__(self, capacity: int = DEFAULT_IN_MEMORY_AUDIT_CAPACITY) -> None:
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self._capacity = capacity
        self._events: deque[GovernanceAuditEvent] = deque(maxlen=capacity)
        self._dropped_event_count = 0
        self._lock = threading.Lock()

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def dropped_event_count(self) -> int:
        """Events no longer in ``events``; above zero the view is incomplete."""
        with self._lock:
            return self._dropped_event_count

    @property
    def events(self) -> tuple[GovernanceAuditEvent, ...]:
        with self._lock:
            return tuple(self._events)

    def record(self, event: GovernanceAuditEvent) -> None:
        with self._lock:
            full = len(self._events) == self._capacity
            first_drop = full and self._dropped_event_count == 0
            if full:
                self._dropped_event_count += 1
            self._events.append(event)
        if first_drop:
            IntergraxLogging.get_logger(__name__, component="governance").warning(
                "in-memory governance audit sink is full (capacity=%d); oldest events are now dropped",
                self._capacity,
            )


class GovernanceAuditRecorder:
    """Builds and emits governance audit events for every decision."""

    def __init__(self, sink: GovernanceAuditSinkPort) -> None:
        self._sink = sink

    def record_decision(
        self,
        request: ToolAuthorizationRequest,
        decision: ToolAuthorizationDecision,
        *,
        timestamp: datetime | None = None,
    ) -> GovernanceAuditEvent:
        event = GovernanceAuditEvent(
            event_id=mint_governance_audit_event_id(),
            tenant_id=request.agent.tenant_id,
            execution_id=request.execution_id,
            run_id=request.run_id,
            attempt_id=request.attempt_id,
            task_id=request.task_id,
            agent_id=request.agent.agent_id,
            capability=request.capability,
            tool_id=request.tool_id,
            decision=decision.decision,
            policy_results=decision.policy_results,
            timestamp=timestamp or datetime.now(UTC),
        )
        self._sink.record(event)
        return event
