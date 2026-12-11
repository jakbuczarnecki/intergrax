# © Artur Czarnecki. All rights reserved.

"""Synchronous runtime event recording helpers (Phase R-Skill.10, R-Context.2)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from intergrax.contracts.context_budget import ContextTrimResult

from intergrax.contracts.execution_identity import (
    AttemptId,
    EventId,
    ExecutionId,
    RunId,
    TaskId,
    require_active_execution_id,
    require_active_execution_identity,
    validate_run_id,
    validate_task_id,
)
from intergrax.contracts.execution_phase import ExecutionPhase
from intergrax.contracts.runtime_event_recording import RuntimeEventRecorderPort
from intergrax.runtime.events.payload_registry import runtime_event_with_payload
from intergrax.runtime.events.payloads import (
    ContextAssemblyPayloadV2,
    ContextAssemblyPayloadV4,
    ContextCandidatePayloadV1,
    SkillResolvedPayloadV1,
    ValidationPayloadV1,
)
from intergrax.runtime.events.runtime_event import RuntimeEvent, RuntimeEventType
from intergrax.skills.resolver import ResolvedSkillPack

if TYPE_CHECKING:
    from intergrax.context.contracts import AssembledContext


def _active_tenant() -> str | None:
    from intergrax.runtime.events.active_runtime_event_recorder import (
        peek_active_runtime_event_tenant_id,
    )

    return peek_active_runtime_event_tenant_id() or None


def _metadata_tenant(metadata: Mapping[str, Any]) -> str | None:
    value = metadata.get("tenant_id")
    return value if isinstance(value, str) and value.strip() else None


def _canonical_event_identity(
    *,
    task_id: str,
    run_id: str,
) -> tuple[TaskId, RunId, AttemptId, ExecutionId]:
    active_run_id, attempt_id = require_active_execution_identity()
    execution_id = require_active_execution_id()
    resolved_task_id = validate_task_id(task_id)
    resolved_run_id = validate_run_id(run_id)
    if resolved_run_id != active_run_id:
        raise RuntimeError("run_id conflicts with active execution identity")
    return resolved_task_id, resolved_run_id, attempt_id, execution_id


def record_skill_resolved(
    bus: RuntimeEventRecorderPort,
    *,
    agent_id: str,
    pack: ResolvedSkillPack,
    task_id: str = "",
    run_id: str = "",
    correlation_id: str = "",
) -> None:
    resolved_task_id, resolved_run_id, attempt_id, execution_id = _canonical_event_identity(
        task_id=task_id,
        run_id=run_id,
    )
    typed = SkillResolvedPayloadV1(
        skill_ids=tuple(pack.skill_ids),
        tool_ids=tuple(sorted(pack.tool_ids)),
        prompt_instruction_ids=tuple(sorted(pack.prompt_instruction_ids)),
        policy_fragment_ids=tuple(sorted(pack.policy_fragment_ids)),
        risk_tier=pack.risk_tier.value,
    )
    bus.record(
        runtime_event_with_payload(
            RuntimeEvent(
                tenant_id=_active_tenant(),
                task_id=resolved_task_id,
                run_id=resolved_run_id,
                attempt_id=attempt_id,
                execution_id=execution_id,
                agent_id=agent_id,
                event_type=RuntimeEventType.SKILL_RESOLVED,
                phase=ExecutionPhase.AGENT_SELECTION,
                correlation_id=correlation_id or agent_id,
            ),
            typed,
        )
    )


def record_skill_import_failed(
    bus: RuntimeEventRecorderPort,
    *,
    source: str,
    reason: str,
    task_id: str = "",
    run_id: str = "",
    correlation_id: str = "",
) -> None:
    if not task_id or not run_id:
        raise RuntimeError("task_id and run_id required for skill import failure events")
    resolved_task_id, resolved_run_id, attempt_id, execution_id = _canonical_event_identity(
        task_id=task_id,
        run_id=run_id,
    )
    bus.record(
        RuntimeEvent(
            tenant_id=_active_tenant(),
            task_id=resolved_task_id,
            run_id=resolved_run_id,
            attempt_id=attempt_id,
            execution_id=execution_id,
            event_type=RuntimeEventType.SKILL_IMPORT_FAILED,
            phase=ExecutionPhase.AGENT_SELECTION,
            correlation_id=correlation_id or source,
            payload={"source": source, "reason": reason},
        )
    )


def record_context_candidate_collected(
    bus: RuntimeEventRecorderPort,
    *,
    task_id: str,
    run_id: str,
    node_id: str = "",
    agent_id: str | None = None,
    provider_id: str,
    fragment_count: int,
    engine_id: str = "",
    provider_version: str = "",
    correlation_id: str = "",
) -> None:
    resolved_task_id, resolved_run_id, attempt_id, execution_id = _canonical_event_identity(
        task_id=task_id,
        run_id=run_id,
    )
    typed = ContextCandidatePayloadV1(
        provider_id=provider_id,
        fragment_count=fragment_count,
        engine_id=engine_id,
        provider_version=provider_version,
    )
    bus.record(
        runtime_event_with_payload(
            RuntimeEvent(
                tenant_id=_active_tenant(),
                task_id=resolved_task_id,
                run_id=resolved_run_id,
                attempt_id=attempt_id,
                execution_id=execution_id,
                node_id=node_id,
                agent_id=agent_id,
                event_type=RuntimeEventType.CONTEXT_CANDIDATE_COLLECTED,
                phase=ExecutionPhase.CONTEXT_BUILDING,
                correlation_id=correlation_id or task_id,
            ),
            typed,
            promote_fields={
                "provider_id": provider_id,
                "fragment_count": fragment_count,
                "engine_id": engine_id,
                "provider_version": provider_version,
            },
        )
    )


def record_context_candidate_dropped(
    bus: RuntimeEventRecorderPort,
    *,
    task_id: str,
    run_id: str,
    node_id: str = "",
    agent_id: str | None = None,
    provider_id: str,
    drop_reason: str,
    engine_id: str = "",
    provider_version: str = "",
    correlation_id: str = "",
) -> None:
    resolved_task_id, resolved_run_id, attempt_id, execution_id = _canonical_event_identity(
        task_id=task_id,
        run_id=run_id,
    )
    typed = ContextCandidatePayloadV1(
        provider_id=provider_id,
        fragment_count=1,
        engine_id=engine_id,
        drop_reason=drop_reason,
        provider_version=provider_version,
    )
    bus.record(
        runtime_event_with_payload(
            RuntimeEvent(
                tenant_id=_active_tenant(),
                task_id=resolved_task_id,
                run_id=resolved_run_id,
                attempt_id=attempt_id,
                execution_id=execution_id,
                node_id=node_id,
                agent_id=agent_id,
                event_type=RuntimeEventType.CONTEXT_CANDIDATE_DROPPED,
                phase=ExecutionPhase.CONTEXT_BUILDING,
                correlation_id=correlation_id or task_id,
            ),
            typed,
            promote_fields={
                "provider_id": provider_id,
                "drop_reason": drop_reason,
                "engine_id": engine_id,
                "provider_version": provider_version,
            },
        )
    )


def record_context_validation_failed(
    bus: RuntimeEventRecorderPort,
    *,
    task_id: str,
    run_id: str,
    node_id: str = "",
    agent_id: str | None = None,
    errors: Sequence[str],
    stage: str = "context_assembly",
    engine_id: str = "",
    correlation_id: str = "",
) -> None:
    resolved_task_id, resolved_run_id, attempt_id, execution_id = _canonical_event_identity(
        task_id=task_id,
        run_id=run_id,
    )
    typed = ValidationPayloadV1(
        valid=False,
        error_count=len(errors),
        stage=stage,
        rule_ids_failed=tuple(errors),
    )
    bus.record(
        runtime_event_with_payload(
            RuntimeEvent(
                tenant_id=_active_tenant(),
                task_id=resolved_task_id,
                run_id=resolved_run_id,
                attempt_id=attempt_id,
                execution_id=execution_id,
                node_id=node_id,
                agent_id=agent_id,
                event_type=RuntimeEventType.CONTEXT_VALIDATION_FAILED,
                phase=ExecutionPhase.CONTEXT_BUILDING,
                correlation_id=correlation_id or task_id,
            ),
            typed,
            promote_fields={
                "engine_id": engine_id,
                "stage": stage,
                "error_count": len(errors),
            },
        )
    )


def record_context_assembly(
    bus: RuntimeEventRecorderPort,
    *,
    task_id: str,
    run_id: str,
    node_id: str,
    agent_id: str | None,
    trim: ContextTrimResult,
    metadata: Mapping[str, Any],
    engine_id: str = "",
    step_index: int | None = None,
    step_kind: str | None = None,
    emit_assembled: bool = True,
) -> None:
    resolved_task_id, resolved_run_id, attempt_id, execution_id = _canonical_event_identity(
        task_id=task_id,
        run_id=run_id,
    )
    base_payload: dict[str, Any] = {
        "node_id": node_id,
        "summary_tier": metadata.get("summary_tier"),
        "context_original_chars": trim.original_chars,
        "context_final_chars": trim.final_chars,
        "engine_id": engine_id,
    }
    if emit_assembled:
        model_hash = metadata.get("model_input_messages_hash")
        model_hash_str = str(model_hash) if isinstance(model_hash, str) else ""
        from intergrax.context.tracking.decision_evidence import (
            compute_context_decision_evidence_fingerprint_from_metadata,
        )

        decision_fingerprint = compute_context_decision_evidence_fingerprint_from_metadata(
            metadata,
            degradation_steps=tuple(metadata.get("degradation_steps") or ()),
        )
        assembly_payload = ContextAssemblyPayloadV4(
            node_id=node_id,
            summary_tier=str(metadata.get("summary_tier")) if metadata.get("summary_tier") is not None else None,
            context_original_chars=trim.original_chars,
            context_final_chars=trim.final_chars,
            trimmed=False,
            engine_id=engine_id,
            step_index=step_index,
            step_kind=step_kind,
            model_input_messages_hash=model_hash_str,
            token_counter_strategy_id=str(metadata.get("token_counter_strategy_id") or ""),
            compaction_strategy_id=str(metadata.get("compaction_strategy_id") or ""),
            degradation_policy_id=str(metadata.get("degradation_policy_id") or ""),
            context_decision_evidence_fingerprint=decision_fingerprint,
        )
        promote = {**base_payload}
        if model_hash_str:
            promote["model_input_messages_hash"] = model_hash_str
        promote["context_decision_evidence_fingerprint"] = decision_fingerprint
        assembled_event = RuntimeEvent(
            tenant_id=metadata.get("tenant_id") if isinstance(metadata.get("tenant_id"), str) else None,
            task_id=resolved_task_id,
            run_id=resolved_run_id,
            attempt_id=attempt_id,
            execution_id=execution_id,
            node_id=node_id,
            agent_id=agent_id,
            event_type=RuntimeEventType.CONTEXT_ASSEMBLED,
            phase=ExecutionPhase.CONTEXT_BUILDING,
            correlation_id=task_id,
        )
        recorded = runtime_event_with_payload(
            assembled_event,
            assembly_payload,
            promote_fields=promote,
        )
        bus.record(recorded)
        from intergrax.runtime.llm.model_call_attribution import (
            bind_pending_context_assembly_event_id,
        )

        bind_pending_context_assembly_event_id(recorded.event_id)
    if trim.trimmed:
        bus.record(
            runtime_event_with_payload(
                RuntimeEvent(
                    tenant_id=_metadata_tenant(metadata) or _active_tenant(),
                    task_id=resolved_task_id,
                    run_id=resolved_run_id,
                    attempt_id=attempt_id,
                    execution_id=execution_id,
                    node_id=node_id,
                    agent_id=agent_id,
                    event_type=RuntimeEventType.CONTEXT_TRIMMED,
                    phase=ExecutionPhase.CONTEXT_BUILDING,
                    correlation_id=task_id,
                ),
                ContextAssemblyPayloadV2(
                    node_id=node_id,
                    summary_tier=str(metadata.get("summary_tier"))
                    if metadata.get("summary_tier") is not None
                    else None,
                    context_original_chars=trim.original_chars,
                    context_final_chars=trim.final_chars,
                    trimmed=True,
                    engine_id=engine_id,
                    step_index=step_index,
                    step_kind=step_kind,
                ),
                promote_fields={**base_payload, "trimmed": True},
            )
        )


def record_context_assembled_from_engine(
    bus: RuntimeEventRecorderPort,
    *,
    assembled: AssembledContext,
    task_id: str,
    run_id: str = "",
    node_id: str = "",
    agent_id: str | None = None,
    engine_id: str = "",
    step_index: int | None = None,
    step_kind: str | None = None,
) -> EventId:
    """Record CONTEXT_ASSEMBLED with per-fragment cost attribution (CE-MAINT-02)."""
    if not run_id:
        raise RuntimeError("run_id required for context assembled events")
    resolved_task_id, resolved_run_id, attempt_id, execution_id = _canonical_event_identity(
        task_id=task_id,
        run_id=run_id,
    )
    from intergrax.context.tracking.assembly_cost import assembly_cost_from_assembled
    from intergrax.context.tracking.decision_evidence import (
        compute_context_decision_evidence_fingerprint,
    )
    from intergrax.llm.messages import compute_model_facing_messages_hash
    from intergrax.runtime.events.active_runtime_event_recorder import (
        peek_active_runtime_event_tenant_id,
    )
    from intergrax.runtime.llm.model_call_attribution import (
        bind_pending_context_assembly_event_id,
    )

    resolved_tenant = peek_active_runtime_event_tenant_id() or None
    original_chars = sum(len(fragment.content) for fragment in assembled.fragments_included)
    final_chars = sum(len(msg.content or "") for msg in assembled.messages)
    cost = assembly_cost_from_assembled(assembled)
    model_hash_str = compute_model_facing_messages_hash(assembled.messages)
    decision_fingerprint = compute_context_decision_evidence_fingerprint(assembled)
    base_payload: dict[str, Any] = {
        "node_id": node_id,
        "context_original_chars": original_chars,
        "context_final_chars": final_chars,
        "engine_id": engine_id,
        "fragment_token_cost": cost.fragment_token_cost,
        "estimated_cost_microusd": cost.estimated_cost_microusd,
        "model_input_messages_hash": model_hash_str,
        "context_decision_evidence_fingerprint": decision_fingerprint,
    }
    assembled_event = RuntimeEvent(
        tenant_id=resolved_tenant,
        task_id=resolved_task_id,
        run_id=resolved_run_id,
        attempt_id=attempt_id,
        execution_id=execution_id,
        node_id=node_id,
        agent_id=agent_id,
        event_type=RuntimeEventType.CONTEXT_ASSEMBLED,
        phase=ExecutionPhase.CONTEXT_BUILDING,
        correlation_id=task_id,
    )
    recorded = runtime_event_with_payload(
        assembled_event,
        ContextAssemblyPayloadV4(
            node_id=node_id,
            context_original_chars=original_chars,
            context_final_chars=final_chars,
            trimmed=final_chars < original_chars or bool(assembled.degradation_steps),
            engine_id=engine_id,
            step_index=step_index,
            step_kind=step_kind,
            fragment_token_cost=cost.fragment_token_cost,
            estimated_cost_microusd=cost.estimated_cost_microusd,
            model_input_messages_hash=model_hash_str,
            token_counter_strategy_id=assembled.token_counter_strategy_id,
            compaction_strategy_id=assembled.compaction_strategy_id,
            degradation_policy_id=assembled.degradation_policy_id,
            context_decision_evidence_fingerprint=decision_fingerprint,
        ),
        promote_fields=base_payload,
    )
    bus.record(recorded)
    bind_pending_context_assembly_event_id(recorded.event_id)
    return recorded.event_id
