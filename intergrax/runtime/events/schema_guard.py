# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Runtime event schema validation (§42.29)."""

from __future__ import annotations

from intergrax.runtime.context_lifecycle.contracts import ModelCallExecutionScope
from intergrax.runtime.events.payload_registry import (
    RuntimeEventPayloadError,
    assert_canonical_production_runtime_event_payload,
    assert_runtime_event_payload,
)
from intergrax.runtime.events.payloads.canonical import LlmCallPayloadV3
from intergrax.runtime.events.phase_coverage import phase_for_event
from intergrax.runtime.events.runtime_event import RuntimeEvent, RuntimeEventType
from intergrax.runtime.schema.registry import validate_schema_version


class RuntimeEventSchemaError(ValueError):
    """Raised when a runtime event violates canonical schema or phase mapping."""


def assert_runtime_event_schema(event: RuntimeEvent) -> None:
    if not validate_schema_version("runtime_event", event.schema_version):
        raise RuntimeEventSchemaError(f"unsupported runtime_event schema_version={event.schema_version!r}")
    expected_phase = phase_for_event(event.event_type)
    if expected_phase is not None and event.phase != expected_phase:
        raise RuntimeEventSchemaError(
            f"phase mismatch for {event.event_type.value}: expected {expected_phase.value}, got {event.phase.value}"
        )
    try:
        assert_canonical_production_runtime_event_payload(event)
        assert_runtime_event_payload(event)
    except (RuntimeEventPayloadError, ValueError) as exc:
        raise RuntimeEventSchemaError(str(exc)) from exc
    _assert_primary_llm_call_has_context_assembly_reference(event)


def _assert_primary_llm_call_has_context_assembly_reference(event: RuntimeEvent) -> None:
    """EX-L-13: a primary ``llm_call.v3`` record without a context assembly reference is rejected."""
    if event.event_type != RuntimeEventType.LLM_CALL:
        return
    if event.payload.get("payload_schema_id") != LlmCallPayloadV3.schema_id:
        return
    data = event.payload.get("data")
    if not isinstance(data, dict):
        return
    if data.get("execution_scope") != ModelCallExecutionScope.PRIMARY_MODEL_CALL.value:
        return
    reference = data.get("context_assembly_event_id")
    if not isinstance(reference, str) or not reference.strip():
        raise RuntimeEventSchemaError("context_assembly_event_id required for PRIMARY_MODEL_CALL LLM_CALL evidence")
