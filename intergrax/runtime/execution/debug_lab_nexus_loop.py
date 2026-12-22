# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Minimal NexusLoop materialization for debug/lab harnesses (EE owner zone)."""

from __future__ import annotations

from intergrax.contracts.execution_evidence.persistence_port import EvidencePersistencePort
from intergrax.contracts.host_orchestration_application_wiring_target import (
    HostOrchestrationApplicationWiringTarget,
)
from intergrax.contracts.run_trace_store import RunTraceReader
from intergrax.runtime.long_running.notification import (
    LoggingNotificationAdapter,
    NotificationAdapter,
)
from intergrax.runtime.long_running.persistence_contract import TaskCheckpointPersistence
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.registry.agent_registry import AgentRegistry


def build_debug_minimal_nexus_loop(
    registry: AgentRegistry,
    *,
    checkpoint_store: TaskCheckpointPersistence | None = None,
    trace_store: RunTraceReader | None = None,
    runtime_event_store: EvidencePersistencePort | None = None,
) -> HostOrchestrationApplicationWiringTarget:
    return NexusLoop(
        registry,
        checkpoint_store=checkpoint_store,
        trace_store=trace_store,
        runtime_event_store=runtime_event_store,
        notification_adapter=LoggingNotificationAdapter(),
        production_mode=False,
        lab_first_routable_fallback=True,
    )


def build_lab_organization_nexus_loop(
    registry: AgentRegistry,
    *,
    checkpoint_store: TaskCheckpointPersistence | None = None,
    notification_adapter: NotificationAdapter | None = None,
) -> HostOrchestrationApplicationWiringTarget:
    return NexusLoop(
        registry,
        checkpoint_store=checkpoint_store,
        notification_adapter=notification_adapter,
        production_mode=False,
        lab_first_routable_fallback=True,
    )


__all__ = ["build_debug_minimal_nexus_loop", "build_lab_organization_nexus_loop"]
