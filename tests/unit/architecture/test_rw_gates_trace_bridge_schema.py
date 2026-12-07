# © Artur Czarnecki. All rights reserved.

"""NT-RW-GATES-BRIDGE — every trace-bridged event passes the canonical write guard (EX-L-13)."""

from __future__ import annotations

import pytest
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
)
from intergrax.contracts.tracing import TraceComponent, TraceLevel
from intergrax.contracts.tracing.events import TraceEvent
from intergrax.runtime.events import trace_bridge
from intergrax.runtime.events.runtime_event import RuntimeEvent, RuntimeEventType
from intergrax.runtime.events.schema_guard import assert_runtime_event_schema

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def _bridge(
    step: str,
    *,
    message: str = "m",
    schema_id: str | None = None,
    payload: dict[str, object] | None = None,
) -> RuntimeEvent:
    run_id = mint_run_id()
    trace = TraceEvent(
        event_id="trace-1",
        run_id=run_id,
        seq=1,
        ts_utc="2026-06-07T10:00:00Z",
        level=TraceLevel.INFO,
        component=TraceComponent.RUNTIME,
        step=step,
        message=message,
        tags={},
    )
    subject = trace_bridge.trace_bridge_subject_from_tags(tenant_id="t1", task_id=mint_task_id())
    return trace_bridge.trace_event_to_runtime_event(
        trace,
        subject,
        run_id=run_id,
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
        payload_schema_id=schema_id,
        payload_dict=payload,
    )


_CASES = [
    ("evaluator_loop.model_attempt", {}),
    ("completion.reconciliation_phase", {"payload": {"phase": "entered"}}),
    ("critic.l0_failed", {}),
    ("critic.l1_judge", {"payload": {"model": "m", "total_tokens": 3}}),
    ("critic.trajectory", {}),
    ("critic.evaluator_loop", {"payload": {"passed": True}}),
    ("critic.evaluator_loop", {"payload": {"passed": False}}),
    ("critic.final_verdict", {}),
    ("core_llm", {"payload": {"finish_reason": "stop", "model": "m"}}),
    ("core_llm", {"schema_id": "intergrax.diag.engine.core_llm.call_recorded"}),
    ("retry", {"message": "retry attempt 1"}),
    ("runtime_step", {"schema_id": "intergrax.diag.runtime.step_failed"}),
]


@pytest.mark.parametrize(("step", "kwargs"), _CASES)
def test_bridged_event_passes_canonical_write_guard(step: str, kwargs: dict) -> None:
    assert_runtime_event_schema(_bridge(step, **kwargs))


def test_unclassified_diagnostic_is_a_platform_signal_not_a_step_start() -> None:
    event = _bridge(
        "evaluator_loop.model_attempt",
        schema_id="diag.v1",
        payload={"attempt_index": 1},
    )
    assert event.event_type == RuntimeEventType.DOMAIN_SIGNAL
    assert event.event_kind == "platform.diagnostic.trace"
    assert event.payload["payload_schema_id"] == "trace_bridge.v1"
    assert event.payload["data"]["trace_step"] == "evaluator_loop.model_attempt"
    assert event.payload["data"]["diagnostic_data"] == {"attempt_index": 1}
