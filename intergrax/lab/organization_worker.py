# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Laboratory wiring for §38 Organization Worker demo (Phase H.6)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from intergrax.debug.app import create_debug_app
from intergrax.debug.hitl_service import DebugHitlResumeService
from intergrax.debug.router import debug_intake_tenant_authority
from intergrax.debug.store import open_default_task_checkpoint_persistence
from intergrax.dev_support.agent_registry_bootstrap import (
    build_organization_worker_registry,
)
from intergrax.integrations.contracts.base import LabSelectorOptIn
from intergrax.runtime.execution.certified_internal_harness_governance_identity import (
    admit_certified_internal_harness_root_governance_identity,
    bind_certified_internal_harness_workspace,
)
from intergrax.runtime.execution.debug_lab_nexus_loop import build_lab_organization_nexus_loop
from intergrax.runtime.execution.nexus_host_execution_from_wiring_target import (
    build_host_task_execution_from_wiring_target,
)
from intergrax.runtime.governance.execution_admission_composition import (
    build_reference_allowing_root_execution_authority_admission,
)
from intergrax.runtime.interactions.intake_service import InteractionIntakeService
from intergrax.runtime.interactions.metadata_keys import INTERACTION_CHANNEL_KEY
from intergrax.runtime.interactions.task_executor import HostTaskExecutionExecutor
from intergrax.runtime.interactions.verification.factory import InboundVerifierMode, create_inbound_verifier
from intergrax.runtime.long_running.notification import NotificationAdapter
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task
from intergrax.runtime.task.task_contract import TaskLongRunningOptions

_LAB_ORG_WORKER_INBOUND_VERIFIER_OPT_IN = LabSelectorOptIn(
    selector=InboundVerifierMode.NONE.value,
    reason="laboratory organization worker inbound verifier",
)

ORG_WORKER_CAPABILITY = "org.vendor_report"

_NOTIFY_CHANNEL_BY_INTERACTION = {
    "slack": "slack",
    "slash_command": "slack",
    "teams": "teams",
    "lab": "log",
}


def enrich_organization_worker_task(task: Task) -> Task:
    """
    Enable long-running checkpoints + channel notifications for org.* capabilities.

    Maps interaction surface (Slack slash, Teams activity, lab JSON) to notify_channel.
    """
    capability = task.context.capability or ""
    if not capability.startswith("org."):
        return task

    interaction_channel = str(task.metadata.get(INTERACTION_CHANNEL_KEY) or "lab")
    notify_channel = _NOTIFY_CHANNEL_BY_INTERACTION.get(interaction_channel, "log")
    explicit = task.metadata.get("notify_channel")
    if isinstance(explicit, str) and explicit.strip():
        notify_channel = explicit.strip()

    task.options = task.options.model_copy(
        update={
            "long_running": TaskLongRunningOptions(
                enabled=True,
                checkpoint_on_pause=True,
                notify_channel=notify_channel,
            )
        },
        deep=True,
    )
    task.sync_metadata()
    return task


def create_organization_worker_lab_app(
    *,
    db_path: Path | None = None,
    experiments_db_path: Path | None = None,
    runtime_events_db_path: Path | None = None,
    checkpoints_db_path: Path | None = None,
    registry: AgentRegistry | None = None,
    notification_adapter: NotificationAdapter | None = None,
    task_enricher: Callable[[Task], Task] | None = enrich_organization_worker_task,
    workspace_id: str | None = None,
):
    """
    Debug API pre-wired for Organization Worker (§38).

    Intake → Nexus → HITL pause → notification → ``POST …/human-response`` resume.
    """
    admit_identity = (
        admit_certified_internal_harness_root_governance_identity
        if workspace_id is None
        else bind_certified_internal_harness_workspace(workspace_id)
    )
    resolved_registry = registry or build_organization_worker_registry()
    checkpoint_store = open_default_task_checkpoint_persistence(db_path=checkpoints_db_path)
    nexus_loop = build_lab_organization_nexus_loop(
        resolved_registry,
        checkpoint_store=checkpoint_store,
        notification_adapter=notification_adapter,
    )
    interaction_service = InteractionIntakeService(
        task_executor=HostTaskExecutionExecutor(
            build_host_task_execution_from_wiring_target(
                nexus_loop,
                orchestration_triggers=frozenset({ORG_WORKER_CAPABILITY}),
                root_authority_admission=build_reference_allowing_root_execution_authority_admission(),
                admit_root_governance_identity=admit_identity,
            )
        ),
        verifier=create_inbound_verifier(lab_opt_in=_LAB_ORG_WORKER_INBOUND_VERIFIER_OPT_IN),
        task_enricher=task_enricher,
        tenant_authority=debug_intake_tenant_authority,
    )
    hitl_service = DebugHitlResumeService(
        host_execution=build_host_task_execution_from_wiring_target(
            nexus_loop,
            orchestration_triggers=frozenset({ORG_WORKER_CAPABILITY}),
            root_authority_admission=build_reference_allowing_root_execution_authority_admission(),
            admit_root_governance_identity=admit_identity,
        ),
        checkpoint_store=checkpoint_store,
    )
    return create_debug_app(
        db_path=db_path,
        experiments_db_path=experiments_db_path,
        runtime_events_db_path=runtime_events_db_path,
        checkpoints_db_path=checkpoints_db_path,
        registry=resolved_registry,
        nexus_loop=nexus_loop,
        interaction_service=interaction_service,
        hitl_service=hitl_service,
        checkpoint_store=checkpoint_store,
    )
