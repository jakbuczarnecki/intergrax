# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Standalone FastAPI app for trace inspection and experiment registry (Phase D.2–D.3)."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI

from intergrax.contracts.host_orchestration_application_wiring_target import (
    HostOrchestrationApplicationWiringTarget,
)
from intergrax.contracts.run_trace_store import RunTraceReader
from intergrax.debug.adaptive_debug_router import create_adaptive_debug_router
from intergrax.debug.hitl_service import DebugHitlResumeService
from intergrax.debug.integration_health_debug_router import create_integration_health_debug_router
from intergrax.debug.interaction_service import DebugInteractionIntakeService
from intergrax.debug.router import create_debug_router, debug_intake_tenant_authority
from intergrax.debug.store import (
    open_default_task_checkpoint_persistence,
    open_runtime_event_persistence,
)
from intergrax.fastapi_core.errors.untrusted_task_state import register_untrusted_task_state_handler
from intergrax.fastapi_core.routers.health import health_router
from intergrax.integrations.contracts.base import LabSelectorOptIn
from intergrax.runtime.adaptive.proposal_store import ProposalStore
from intergrax.runtime.adaptive.signal_store import SignalStore
from intergrax.runtime.events.persistence_contract import RuntimeEventPersistence
from intergrax.runtime.execution.debug_lab_nexus_loop import build_debug_minimal_nexus_loop
from intergrax.runtime.execution.host_task import HostTaskExecutionPort
from intergrax.runtime.interactions.task_executor import HostTaskExecutionExecutor
from intergrax.runtime.interactions.verification.factory import InboundVerifierMode, create_inbound_verifier
from intergrax.runtime.long_running.persistence_contract import TaskCheckpointPersistence
from intergrax.runtime.notifications.deliveries.delivery_ledger_protocol import DeliveryLedger
from intergrax.runtime.registry.agent_registry import AgentRegistry

_LAB_DEBUG_INBOUND_VERIFIER_OPT_IN = LabSelectorOptIn(
    selector=InboundVerifierMode.NONE.value,
    reason="laboratory debug API inbound verifier",
)


def _certified_admission(workspace_id: str | None):
    from intergrax.runtime.execution.certified_internal_harness_governance_identity import (
        admit_certified_internal_harness_root_governance_identity,
        bind_certified_internal_harness_workspace,
    )

    if workspace_id is None:
        return admit_certified_internal_harness_root_governance_identity
    return bind_certified_internal_harness_workspace(workspace_id)


def create_debug_app(
    *,
    db_path: Path | None = None,
    experiments_db_path: Path | None = None,
    runtime_events_db_path: Path | None = None,
    checkpoints_db_path: Path | None = None,
    runtime_event_store: RuntimeEventPersistence | None = None,
    checkpoint_store: TaskCheckpointPersistence | None = None,
    trace_store: RunTraceReader | None = None,
    registry: AgentRegistry | None = None,
    hitl_service: DebugHitlResumeService | None = None,
    interaction_service: DebugInteractionIntakeService | None = None,
    host_execution: HostTaskExecutionPort | None = None,
    nexus_loop: HostOrchestrationApplicationWiringTarget | None = None,
    delivery_ledger: DeliveryLedger | None = None,
    adaptive_signal_store: SignalStore | None = None,
    adaptive_proposal_store: ProposalStore | None = None,
    include_adaptive_debug_routes: bool = False,
    include_integration_health_routes: bool = False,
    workspace_id: str | None = None,
) -> FastAPI:
    """
    Laboratory debug API over trace, runtime events, checkpoints, and experiments.

    Persistence backends are injectable (``trace_store``, ``runtime_event_store``, ``checkpoint_store``)
    or resolved from explicit paths / ``INTERGRAX_*`` env vars.

    ``workspace_id`` is the explicit workspace of the certified harness admission built here
    (when no ``host_execution`` is injected). Without it, a task must carry its own
    ``metadata["workspace_id"]``; no workspace is ever invented.
    """
    resolved_checkpoint_store = open_default_task_checkpoint_persistence(
        db_path=checkpoints_db_path,
        implementation=checkpoint_store,
    )
    resolved_runtime_store = open_runtime_event_persistence(
        db_path=runtime_events_db_path,
        implementation=runtime_event_store,
    )
    resolved_loop = nexus_loop
    if resolved_loop is None and registry is not None and host_execution is None:
        resolved_loop = build_debug_minimal_nexus_loop(
            registry,
            checkpoint_store=resolved_checkpoint_store,
            trace_store=trace_store,
            runtime_event_store=resolved_runtime_store,
        )
    resolved_hitl = hitl_service
    if resolved_hitl is None and resolved_checkpoint_store is not None:
        if host_execution is not None:
            resolved_hitl = DebugHitlResumeService(
                host_execution=host_execution,
                checkpoint_store=resolved_checkpoint_store,
            )
        elif registry is not None and resolved_loop is not None:
            from intergrax.runtime.execution.nexus_host_execution import build_host_task_execution
            from intergrax.runtime.governance.execution_admission_composition import (
                build_reference_allowing_root_execution_authority_admission,
            )

            resolved_hitl = DebugHitlResumeService(
                host_execution=build_host_task_execution(
                    resolved_loop,
                    orchestration_triggers=frozenset(),
                    root_authority_admission=build_reference_allowing_root_execution_authority_admission(),
                    admit_root_governance_identity=_certified_admission(workspace_id),
                ),
                checkpoint_store=resolved_checkpoint_store,
            )

    resolved_interaction = interaction_service
    if resolved_interaction is None and registry is not None:
        if host_execution is not None:
            resolved_interaction = DebugInteractionIntakeService(
                task_executor=HostTaskExecutionExecutor(host_execution),
                verifier=create_inbound_verifier(lab_opt_in=_LAB_DEBUG_INBOUND_VERIFIER_OPT_IN),
                tenant_authority=debug_intake_tenant_authority,
            )
        elif resolved_loop is not None:
            from intergrax.runtime.execution.nexus_host_execution import build_host_task_execution
            from intergrax.runtime.governance.execution_admission_composition import (
                build_reference_allowing_root_execution_authority_admission,
            )

            resolved_interaction = DebugInteractionIntakeService(
                task_executor=HostTaskExecutionExecutor(
                    build_host_task_execution(
                        resolved_loop,
                        orchestration_triggers=frozenset(),
                        root_authority_admission=build_reference_allowing_root_execution_authority_admission(),
                        admit_root_governance_identity=_certified_admission(workspace_id),
                    )
                ),
                verifier=create_inbound_verifier(lab_opt_in=_LAB_DEBUG_INBOUND_VERIFIER_OPT_IN),
                tenant_authority=debug_intake_tenant_authority,
            )

    app = FastAPI(
        title="Intergrax Debug API",
        version="0.2.0",
        description=(
            "Inspect Nexus runs/traces, runtime events, checkpoints, and manage experiments (Phase D + G.6, §19, §35)."
        ),
    )
    register_untrusted_task_state_handler(app)
    app.include_router(health_router)
    app.include_router(
        create_debug_router(
            db_path=db_path,
            experiments_db_path=experiments_db_path,
            runtime_events_db_path=runtime_events_db_path,
            checkpoints_db_path=checkpoints_db_path,
            runtime_event_store=resolved_runtime_store,
            checkpoint_store=resolved_checkpoint_store,
            trace_store=trace_store,
            hitl_service=resolved_hitl,
            interaction_service=resolved_interaction,
            delivery_ledger=delivery_ledger,
        )
    )
    if include_adaptive_debug_routes:
        app.include_router(
            create_adaptive_debug_router(
                signal_store=adaptive_signal_store,
                proposal_store=adaptive_proposal_store,
            )
        )
    if include_integration_health_routes:
        app.include_router(create_integration_health_debug_router())
    return app
