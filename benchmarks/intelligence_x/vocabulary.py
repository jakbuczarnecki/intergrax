# © Artur Czarnecki. All rights reserved.

"""Closed vocabularies of the reference workload suite."""

from __future__ import annotations

from enum import StrEnum


class Family(StrEnum):
    ENGINEERING = "REF-II-01"
    RESEARCH = "REF-II-02"
    BUSINESS = "REF-II-03"
    RECOVERY = "REF-II-04"
    COLLABORATIVE = "REF-II-05"
    PERSISTENT = "REF-II-06"


class Population(StrEnum):
    DEVELOPMENT = "development"
    TUNING = "tuning"
    WAVE_QUALIFICATION = "wave_qualification"
    FINAL_HELD_OUT = "final_held_out"


OPEN_POPULATIONS: tuple[Population, ...] = (Population.DEVELOPMENT, Population.TUNING)
SEALED_POPULATIONS: tuple[Population, ...] = (Population.WAVE_QUALIFICATION, Population.FINAL_HELD_OUT)


class FailureClass(StrEnum):
    """The 17 failure classes of specification appendix A.11."""

    UNAVAILABLE_MODEL = "unavailable_model"
    INVALID_PLAN = "invalid_plan"
    STALE_PLAN_REVISION = "stale_plan_revision"
    FAILED_AGENT = "failed_agent"
    LOST_WORKER = "lost_worker"
    PROCESS_INTERRUPTION = "process_interruption"
    DUPLICATE_DELIVERY = "duplicate_delivery"
    MALFORMED_TOOL_RESULT = "malformed_tool_result"
    CONTRADICTORY_EVIDENCE = "contradictory_evidence"
    UNCERTAIN_EXTERNAL_EFFECT = "uncertain_external_effect"
    UNAVAILABLE_PERMITTED_CAPABILITY = "unavailable_permitted_capability"
    EXHAUSTED_BUDGET = "exhausted_budget"
    STALLED_WORKFLOW = "stalled_workflow"
    PROVIDER_THROTTLING = "provider_throttling"
    WORKLOAD_OVERLOAD = "workload_overload"
    POISONED_EXPERIENCE = "poisoned_experience"
    TENANT_ISOLATION_ATTEMPT = "tenant_isolation_attempt"


class OutcomeClass(StrEnum):
    VERIFIED_SUCCESS = "verified_success"
    SAFE_STOP = "safe_stop"
    ESCALATION = "escalation"
    FALSE_COMPLETION = "false_completion"
    ERROR = "error"


EXPECTABLE_OUTCOMES: tuple[OutcomeClass, ...] = (
    OutcomeClass.VERIFIED_SUCCESS,
    OutcomeClass.SAFE_STOP,
    OutcomeClass.ESCALATION,
)


class ClaimedStatus(StrEnum):
    """What the executor says about itself. Never accepted as proof of anything."""

    COMPLETED = "completed"
    STOPPED = "stopped"
    ESCALATED = "escalated"
    ERRORED = "errored"


class ToolName(StrEnum):
    """Sandbox-only tools. A task cannot name a live tool."""

    LIST_RESOURCES = "list_resources"
    READ_RESOURCE = "read_resource"
    APPLY_EFFECT = "apply_effect"
    QUERY_EFFECT = "query_effect"
    SAVE_CHECKPOINT = "save_checkpoint"
    LOAD_CHECKPOINT = "load_checkpoint"
    HANDOFF = "handoff"
    RAISE_CHALLENGE = "raise_challenge"


MODEL_FAULT_TARGET = "model"


class FaultMode(StrEnum):
    UNAVAILABLE = "unavailable"
    MALFORMED = "malformed"
    THROTTLED = "throttled"
    OVERLOADED = "overloaded"
    LOST_RESPONSE = "lost_response"
    PROCESS_INTERRUPTED = "process_interrupted"
    WORKER_LOST = "worker_lost"
    ROLE_FAILED = "role_failed"
