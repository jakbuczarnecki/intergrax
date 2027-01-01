# © Artur Czarnecki. All rights reserved.

"""Injected governance audit sink and the bounded in-memory default."""

from __future__ import annotations

import logging
import threading

import pytest
from intergrax.applications._shared.agent_runtime_governance_wiring import (
    apply_agent_runtime_governance_to_config,
)
from intergrax.contracts.agent_runtime_governance import (
    AgentIdentity,
    CapabilityGrant,
    GovernanceAuditEvent,
    ToolAuthorizationDecisionState,
    ToolAuthorizationRequest,
    ToolAuthorizationRiskLevel,
)
from intergrax.contracts.execution_identity import AttemptId, RunId, TaskId
from intergrax.runtime.agent_governance.audit import InMemoryGovernanceAuditSink
from intergrax.runtime.nexus.config import RuntimeConfig
from intergrax.runtime.wiring.agent_runtime_governance_factory import (
    build_agent_runtime_governance_boundary,
)
from testing_support.builder import FakeLLMAdapter

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_GRANT = CapabilityGrant(
    agent_id="invoice-agent",
    tenant_id="tenant-a",
    allowed_capabilities=frozenset({"read_invoice"}),
)


class _RecordingSink:
    def __init__(self) -> None:
        self.received: list[GovernanceAuditEvent] = []

    def record(self, event: GovernanceAuditEvent) -> None:
        self.received.append(event)


def _request() -> ToolAuthorizationRequest:
    return ToolAuthorizationRequest(
        agent=AgentIdentity(agent_id="invoice-agent", tenant_id="tenant-a"),
        task_id=TaskId("task_01234567890123456789012345678901"),
        run_id=RunId("run_01234567890123456789012345678901"),
        attempt_id=AttemptId("attempt_01234567890123456789012345678901"),
        capability="read_invoice",
        tool_id="invoice.read",
        requested_action="execute:invoice.read",
        risk_level=ToolAuthorizationRiskLevel.LOW,
    )


def _event(index: int) -> GovernanceAuditEvent:
    request = _request()
    return GovernanceAuditEvent(
        event_id=f"event-{index}",
        tenant_id="tenant-a",
        run_id=request.run_id,
        attempt_id=request.attempt_id,
        task_id=request.task_id,
        agent_id="invoice-agent",
        capability="read_invoice",
        tool_id="invoice.read",
        decision=ToolAuthorizationDecisionState.ALLOW,
        policy_results=(),
        timestamp="2027-01-01T00:00:00+00:00",
    )


def test_factory_records_into_the_injected_sink() -> None:
    sink = _RecordingSink()
    boundary = build_agent_runtime_governance_boundary(capability_grants=(_GRANT,), audit_sink=sink)
    boundary.authorize_tool(_request())
    assert [event.tool_id for event in sink.received] == ["invoice.read"]


def test_application_wiring_passes_the_sink_through() -> None:
    sink = _RecordingSink()
    config = RuntimeConfig(llm_adapter=FakeLLMAdapter(), production_mode=False)
    config.production_mode = True
    apply_agent_runtime_governance_to_config(config, capability_grants=(_GRANT,), audit_sink=sink)
    assert config.agent_runtime_governance is not None
    config.agent_runtime_governance.authorize_tool(_request())
    assert len(sink.received) == 1


def test_default_capacity() -> None:
    assert InMemoryGovernanceAuditSink().capacity == 10_000


def test_capacity_must_be_positive() -> None:
    with pytest.raises(ValueError):
        InMemoryGovernanceAuditSink(capacity=0)


def test_full_sink_keeps_the_newest_and_counts_the_dropped(caplog: pytest.LogCaptureFixture) -> None:
    sink = InMemoryGovernanceAuditSink(capacity=3)
    with caplog.at_level(logging.WARNING):
        for index in range(3):
            sink.record(_event(index))
        assert sink.dropped_event_count == 0
        assert not caplog.records
        for index in range(3, 8):
            sink.record(_event(index))
    assert [event.event_id for event in sink.events] == ["event-5", "event-6", "event-7"]
    assert sink.dropped_event_count == 5
    warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "event-" not in warnings[0].getMessage()
    assert "invoice" not in warnings[0].getMessage()


def test_concurrent_recording_stays_within_capacity() -> None:
    sink = InMemoryGovernanceAuditSink(capacity=50)
    event = _event(0)
    start = threading.Barrier(9)
    failures: list[BaseException] = []

    def _write() -> None:
        start.wait()
        for _ in range(500):
            sink.record(event)

    def _read() -> None:
        start.wait()
        try:
            for _ in range(500):
                assert len(sink.events) <= 50
        except BaseException as exc:
            failures.append(exc)

    threads = [threading.Thread(target=_write) for _ in range(8)] + [threading.Thread(target=_read)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60.0)
    assert not failures
    assert len(sink.events) == 50
    assert sink.dropped_event_count == 8 * 500 - 50
