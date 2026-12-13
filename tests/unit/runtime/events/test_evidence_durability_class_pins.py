# © Artur Czarnecki. All rights reserved.

"""Pins the durability class of diagnostic trace evidence versus model-call evidence (AFS-W2-08-P19)."""

from __future__ import annotations

from intergrax.contracts.execution_phase import ExecutionPhase
from intergrax.runtime.events.event_taxonomy import RetentionClass
from intergrax.runtime.events.evidence_durability import (
    EvidencePersistenceRequirement,
    evidence_persistence_requirement,
    retention_class_for_runtime_event,
)
from intergrax.runtime.events.runtime_event import RuntimeEvent, RuntimeEventType
from intergrax.runtime.events.spine_consolidation import get_platform_kind_entry
from testing_support.runtime_events import runtime_event_test_identity


def _diagnostic_trace_event() -> RuntimeEvent:
    return RuntimeEvent(
        event_type=RuntimeEventType.DOMAIN_SIGNAL,
        phase=ExecutionPhase.STEP_EXECUTION,
        event_kind="platform.diagnostic.trace",
        **runtime_event_test_identity(),
    )


def _llm_call_event() -> RuntimeEvent:
    return RuntimeEvent(
        event_type=RuntimeEventType.LLM_CALL,
        phase=ExecutionPhase.STEP_EXECUTION,
        **runtime_event_test_identity(),
    )


def test_platform_diagnostic_trace_is_debug_retention_and_best_effort() -> None:
    entry = get_platform_kind_entry("platform.diagnostic.trace")
    assert entry is not None
    assert entry.retention_class is RetentionClass.DEBUG
    event = _diagnostic_trace_event()
    assert retention_class_for_runtime_event(event) is RetentionClass.DEBUG
    assert evidence_persistence_requirement(event) is EvidencePersistenceRequirement.BEST_EFFORT


def test_llm_call_evidence_is_mandatory() -> None:
    event = _llm_call_event()
    assert evidence_persistence_requirement(event) is EvidencePersistenceRequirement.MANDATORY
