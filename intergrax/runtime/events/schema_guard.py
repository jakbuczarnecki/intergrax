# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Runtime event schema validation (§42.29)."""

from __future__ import annotations

from intergrax.runtime.context_lifecycle.contracts import ModelCallExecutionScope
from intergrax.runtime.events.payload_registry import (
    RuntimeEventPayloadError,
    assert_canonical_production_runtime_event_payload,
    assert_runtime_event_payload,
    validate_payload_envelope,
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
        _assert_primary_llm_call_has_context_assembly_reference(event)
    except (RuntimeEventPayloadError, ValueError) as exc:
        raise RuntimeEventSchemaError(str(exc)) from exc


def _assert_primary_llm_call_has_context_assembly_reference(event: RuntimeEvent) -> None:
    """EX-L-13: a primary ``llm_call.v3`` record without a context assembly reference is rejected.

    Checks the parsed payload, so a defaulted ``execution_scope`` counts as primary.
    """
    if event.event_type != RuntimeEventType.LLM_CALL:
        return
    parsed = validate_payload_envelope(event.payload)
    if not isinstance(parsed, LlmCallPayloadV3):
        return
    if parsed.execution_scope is not ModelCallExecutionScope.PRIMARY_MODEL_CALL:
        return
    if not parsed.context_assembly_event_id.strip():
        raise RuntimeEventSchemaError("context_assembly_event_id required for PRIMARY_MODEL_CALL LLM_CALL evidence")
