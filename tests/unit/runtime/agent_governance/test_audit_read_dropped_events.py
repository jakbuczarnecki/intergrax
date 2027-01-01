# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42 FIXX: an audit trail that dropped events is never presented as complete."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from intergrax.contracts.agent_runtime_governance import (
    GovernanceAuditEvent,
    ToolAuthorizationDecisionState,
    mint_governance_audit_event_id,
)
from intergrax.contracts.execution_identity import mint_attempt_id, mint_execution_id, mint_run_id, mint_task_id
from intergrax.contracts.governance_audit_read import GovernanceAuditReadIntegrityError
from intergrax.runtime.agent_governance.audit import InMemoryGovernanceAuditSink
from intergrax.runtime.agent_governance.audit_read import InMemoryGovernanceAuditReadAdapter

pytestmark = pytest.mark.unit

_TENANT = "tenant-a"
_EXECUTION = mint_execution_id()


def _event() -> GovernanceAuditEvent:
    return GovernanceAuditEvent(
        event_id=mint_governance_audit_event_id(),
        tenant_id=_TENANT,
        execution_id=_EXECUTION,
        run_id=mint_run_id(),
        attempt_id=mint_attempt_id(),
        task_id=mint_task_id(),
        agent_id="agent-1",
        capability="tool.invoke",
        tool_id="rag.retrieve",
        decision=ToolAuthorizationDecisionState.ALLOW,
        policy_results=(),
        timestamp=datetime(2026, 1, 1, tzinfo=UTC),
    )


def _read(sink: InMemoryGovernanceAuditSink) -> tuple[GovernanceAuditEvent, ...]:
    return InMemoryGovernanceAuditReadAdapter(sink).list_audit_events_for_execution(
        tenant_id=_TENANT, execution_id=_EXECUTION, limit=10
    )


def test_a_full_sink_without_a_drop_is_read() -> None:
    sink = InMemoryGovernanceAuditSink(capacity=2)
    sink.record(_event())
    sink.record(_event())

    assert len(_read(sink)) == 2


def test_a_sink_that_dropped_an_event_is_refused() -> None:
    sink = InMemoryGovernanceAuditSink(capacity=2)
    for _ in range(3):
        sink.record(_event())

    with pytest.raises(GovernanceAuditReadIntegrityError, match="incomplete"):
        _read(sink)
