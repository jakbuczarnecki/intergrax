# © Artur Czarnecki. All rights reserved.

"""NT-RW-GATES-BRIDGE — every trace-bridged event passes the canonical write guard (EX-L-13)."""

from __future__ import annotations

import pytest
from intergrax.contracts.execution_event_position import ExecutionEventPosition
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
)
from intergrax.contracts.execution_reconstruction_models import (
    ExecutionReconstruction,
    RuntimeHistoryCompleteness,
)
from intergrax.contracts.positioned_runtime_event import PositionedRuntimeEvent
from intergrax.contracts.tracing import TraceComponent, TraceLevel
from intergrax.contracts.tracing.events import TraceEvent
from intergrax.runtime.events import trace_bridge
from intergrax.runtime.events.runtime_event import RuntimeEvent, RuntimeEventType
from intergrax.runtime.events.schema_guard import assert_runtime_event_schema
from intergrax.runtime.runtime_inspection.model_projection import (
    project_model_invocations_from_reconstruction,
)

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


_NON_MODEL_CALL_CASES = [
    (
        "llm_routing_rule",
        {"schema_id": "intergrax.diag.engine.core_llm.routing_rule", "payload": {"model": "m1"}},
    ),
    (
        "llm_routing_attempt",
        {"schema_id": "intergrax.diag.engine.core_llm.routing_attempt", "payload": {"model": "m1"}},
    ),
    (
        "llm_catalog_miss",
        {"schema_id": "intergrax.diag.engine.core_llm.catalog_miss", "payload": {"model_id": "m1"}},
    ),
    ("critic.l1_judge", {"payload": {"passed": True}}),
    (
        "core_llm",
        {"schema_id": "intergrax.diag.engine.core_llm.call_recorded", "payload": {"model": "m1"}},
    ),
    (
        "core_llm",
        {"schema_id": "intergrax.diag.engine.core_llm.adapter_returned", "payload": {"model": "m1"}},
    ),
    ("core_llm", {"payload": {"finish_reason": "stop"}}),
]

# Model-call evidence (llm_call.v3) is written only by the model-call recorder. Trace diagnostics,
# including call_recorded and adapter_returned, never bridge to LLM_CALL.
_CASES = [
    *_NON_MODEL_CALL_CASES,
    ("evaluator_loop.model_attempt", {}),
    ("completion.reconciliation_phase", {"payload": {"phase": "entered"}}),
    ("critic.l0_failed", {}),
    ("critic.trajectory", {}),
    ("critic.evaluator_loop", {"payload": {"passed": True}}),
    ("critic.evaluator_loop", {"payload": {"passed": False}}),
    ("critic.final_verdict", {}),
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


@pytest.mark.parametrize(("step", "kwargs"), _NON_MODEL_CALL_CASES)
def test_non_model_call_diagnostic_is_not_counted_as_a_model_invocation(step: str, kwargs: dict) -> None:
    event = _bridge(step, **kwargs)
    assert event.event_type == RuntimeEventType.DOMAIN_SIGNAL
    assert event.event_kind == "platform.diagnostic.trace"
    reconstruction = ExecutionReconstruction(
        tenant_id=event.tenant_id,
        task_id=event.task_id,
        run_id=event.run_id,
        causal_evidence=(),
        positioned_events=(PositionedRuntimeEvent(event=event, position=ExecutionEventPosition(1)),),
        attempts=(),
        runtime_history_completeness=RuntimeHistoryCompleteness.COMPLETE,
    )
    assert project_model_invocations_from_reconstruction(reconstruction, limit=10).records == ()
