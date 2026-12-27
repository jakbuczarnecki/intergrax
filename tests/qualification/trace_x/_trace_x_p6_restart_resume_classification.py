# © Artur Czarnecki. All rights reserved.

"""Deterministic restart/resume path classification for TRACE-X-P6 (fail-closed)."""

from __future__ import annotations

from tests.qualification.trace_x._trace_x_p6_discovery import discover_restart_resume_path_keys
from tests.qualification.trace_x._trace_x_p6_types import (
    RegisteredRestartResumePath,
    RestartResumeParityResult,
    RestartResumePathClass,
)

# Committed, sorted snapshot of the restart/resume paths reviewed as the inventory (A2-049, NT-07).
# It is deliberately NOT computed by discovery: a file added under a canonical prefix must not
# inventory itself. A path discovered but absent here classifies as G_UNCLEAR and fails the
# closed-world gate; a path listed here but no longer discovered fails it as an orphan. There is
# no automatic regeneration: adding or removing a path is a reviewed edit of this list.
_INVENTORIED_RESTART_RESUME_PATHS_SORTED: tuple[str, ...] = (
    "applications/dispute_sim_application/host/factory.py",
    "applications/governed_contractor_application/host/factory.py",
    "applications/governed_contractor_application/host/strict_gca_production_process_composition.py",
    "applications/governed_contractor_application/host/strict_sanctioned_follow_on_http_execution_admission.py",
    "applications/lab_application/host/integration_wiring.py",
    "applications/local_workspace_application/host/background_worker_factory.py",
    "applications/local_workspace_application/host/background_worker_main.py",
    "applications/local_workspace_application/host/continuation_state.py",
    "applications/local_workspace_application/host/host_runtime_composition.py",
    "applications/local_workspace_application/host/source_scope_authority.py",
    "applications/local_workspace_application/scripts/run-lkw-slack-ask-workflow-proof.py",
    "applications/poc_template_application/host/integration_wiring.py",
    "intergrax/agents/persistence/checkpoint_wiring.py",
    "intergrax/applications/_shared/acp_checkpoint_task_enricher.py",
    "intergrax/applications/_shared/checkpoint_introspection_routes.py",
    "intergrax/applications/_shared/colocated_serving_unit_task_execution.py",
    "intergrax/applications/_shared/harness_host_auxiliary_wiring.py",
    "intergrax/applications/_shared/harness_host_composition.py",
    "intergrax/applications/_shared/harness_host_runtime.py",
    "intergrax/applications/_shared/harness_task_routes.py",
    "intergrax/applications/_shared/host_orchestration_backend_spec_builder.py",
    "intergrax/applications/_shared/process_lifecycle_resource_cleanup.py",
    "intergrax/applications/_shared/production_execution_continuation_store.py",
    "intergrax/applications/_shared/production_process_composition.py",
    "intergrax/applications/_shared/production_process_lifecycle.py",
    "intergrax/applications/_shared/profile_resolution/execution_admission.py",
    "intergrax/applications/_shared/profile_resolution/execution_pinning.py",
    # queue_worker_wiring.py: class A (canonical resume). It opens the worker's own client of the host task checkpoint
    # configuration and hands it to the Celery worker app, so a resume reconciles against the checkpoint the API wrote;
    # it holds no resume or restart logic itself. Without a worker_checkpoint_store_opener it opens the default SQLite
    # store, so a host with another checkpoint store must pass the opener. Classified against the code at
    # 58273c334 (after #2034): it also schedules schedule_pending_wake_republish, which republishes a wake lost at
    # publish from the PENDING queue row; the logic lives in intergrax/queueing, the wiring only starts it.
    # Still class A.
    # RE-READ AT S (P14 host checkpoint store may change this file).
    "intergrax/applications/_shared/queue_worker_wiring.py",
    "intergrax/applications/_shared/reference_production_process_lifecycle.py",
    "intergrax/applications/_shared/scenario_runtime_baseline.py",
    "intergrax/applications/_shared/strict_production_serving_launcher.py",
    "intergrax/applications/_shared/strict_production_serving_tenant_authority_task_execution.py",
    "intergrax/applications/_shared/task_control.py",
    "intergrax/applications/_shared/task_control_governance.py",
    "intergrax/applications/_shared/task_control_wiring.py",
    "intergrax/applications/_shared/uca6c_codecraft_qualified_execution_composition.py",
    "intergrax/autonomous_work/__init__.py",
    "intergrax/autonomous_work/in_memory_recovery_episode_repository.py",
    "intergrax/autonomous_work/persistence.py",
    "intergrax/autonomous_work/postgresql_recovery_episode_repository.py",
    "intergrax/autonomous_work/postgresql_repository.py",
    "intergrax/autonomous_work/recovery_episode_serialization.py",
    "intergrax/autonomous_work/worker_capability_fulfillment_composition.py",
    "intergrax/autonomous_work/worker_capability_fulfillment_coordinator.py",
    "intergrax/autonomous_work/worker_capability_fulfillment_ports.py",
    "intergrax/autonomous_work/worker_qualified_capability_resume_composition.py",
    "intergrax/autonomous_work/worker_qualified_capability_resume_coordinator.py",
    "intergrax/autonomous_work/worker_recovery_capability_fulfillment_episode_context_provider.py",
    "intergrax/autonomous_work/worker_recovery_capability_fulfillment_request_builder.py",
    "intergrax/background_tasks/worker_runtime.py",
    "intergrax/contracts/agent_run.py",
    "intergrax/contracts/autonomous_work/worker_capability_fulfillment.py",
    "intergrax/contracts/autonomous_work/worker_qualified_capability_resume.py",
    "intergrax/contracts/decision/integration/execution_continuation.py",
    "intergrax/contracts/delegated_execution_continuation.py",
    "intergrax/contracts/execution/suspended_operation/descriptor.py",
    "intergrax/contracts/execution/suspended_operation/descriptor_persisted.py",
    "intergrax/contracts/execution/suspended_operation/reentry.py",
    "intergrax/contracts/execution/suspended_operation/store.py",
    "intergrax/contracts/execution_continuation.py",
    "intergrax/contracts/execution_continuation_projection.py",
    "intergrax/contracts/execution_continuation_read.py",
    "intergrax/contracts/execution_continuation_state_store.py",
    "intergrax/contracts/runtime_inspection/sections.py",
    "intergrax/contracts/task_metadata_keys.py",
    "intergrax/debug/app.py",
    "intergrax/debug/hitl_service.py",
    "intergrax/debug/models.py",
    "intergrax/debug/progress_service.py",
    "intergrax/debug/router.py",
    "intergrax/debug/store.py",
    "intergrax/integrations/providers/delegated_execution/subprocess/provider.py",
    "intergrax/integrations/providers/relational_store/postgresql/bundle.py",
    "intergrax/platform/enterprise_audit/impact_map.py",
    "intergrax/queueing/providers/broker_worker_base.py",
    "intergrax/queueing/providers/document_store/colocated_worker.py",
    "intergrax/queueing/providers/document_store/document_store_task_queue.py",
    # kafka_delivery.py: class A (canonical resume). Redelivery admission of the Kafka worker: it decodes the
    # envelope and reads the message's identity, terminal and attempt records to tell an invalid record from an
    # infrastructure fault. Read only: it restores, resumes, retries and commits nothing; kafka_worker.py decides
    # and runs. Listed for its ExecutionTerminalService read.
    "intergrax/queueing/providers/kafka/kafka_delivery.py",
    "intergrax/queueing/providers/kafka/kafka_worker.py",
    "intergrax/queueing/providers/rabbitmq/rabbitmq_worker.py",
    "intergrax/queueing/worker/dispatcher.py",
    "intergrax/runtime/background_execution/admission_wiring.py",
    "intergrax/runtime/background_execution/reentry_admission.py",
    "intergrax/runtime/cancellation/coordinator.py",
    "intergrax/runtime/cancellation/resume_admission.py",
    "intergrax/runtime/events/payloads/spine_families.py",
    "intergrax/runtime/events/spine_payload_codec.py",
    "intergrax/runtime/events/trace_bridge.py",
    "intergrax/runtime/execution/active_execution_continuation_store.py",
    "intergrax/runtime/execution/boundary.py",
    "intergrax/runtime/execution/child.py",
    "intergrax/runtime/execution/continuation/__init__.py",
    "intergrax/runtime/execution/continuation/composition.py",
    "intergrax/runtime/execution/continuation/continuation_snapshot_read.py",
    "intergrax/runtime/execution/continuation/durability_policy.py",
    "intergrax/runtime/execution/continuation/durable_restart_identity_correlation.py",
    "intergrax/runtime/execution/continuation/durable_serialized_seal_store.py",
    "intergrax/runtime/execution/continuation/durable_state_file.py",
    "intergrax/runtime/execution/continuation/execution_continuation_identity.py",
    "intergrax/runtime/execution/continuation/lifecycle_driver.py",
    "intergrax/runtime/execution/continuation/persistence.py",
    "intergrax/runtime/execution/continuation/progress_gate.py",
    "intergrax/runtime/execution/continuation/restart_qualification.py",
    "intergrax/runtime/execution/continuation/service.py",
    "intergrax/runtime/execution/debug_lab_nexus_loop.py",
    "intergrax/runtime/execution/delegated_execution/__init__.py",
    "intergrax/runtime/execution/delegated_execution/continuation_service.py",
    "intergrax/runtime/execution/effective_profile_revision_admission.py",
    "intergrax/runtime/execution/execution_bound_catalog_tool_composition.py",
    "intergrax/runtime/execution/execution_terminal/__init__.py",
    "intergrax/runtime/execution/execution_terminal/durability_policy.py",
    "intergrax/runtime/execution/execution_terminal/persistence.py",
    "intergrax/runtime/execution/execution_terminal/service.py",
    "intergrax/runtime/execution/fan_out_partial_recovery.py",
    "intergrax/runtime/execution/harness_host_internal_composition.py",
    "intergrax/runtime/execution/harness_task_execution_port.py",
    "intergrax/runtime/execution/host_orchestration_environment_spec_builder.py",
    "intergrax/runtime/execution/host_orchestration_loop_init_spec.py",
    "intergrax/runtime/execution/host_task.py",
    "intergrax/runtime/execution/nexus_host_execution.py",
    "intergrax/runtime/execution/orchestration.py",
    "intergrax/runtime/execution/runtime.py",
    "intergrax/runtime/execution/suspended_operation/agent_governance_reentry_grant.py",
    "intergrax/runtime/execution/suspended_operation/authority_sequential_pause.py",
    "intergrax/runtime/execution/suspended_operation/authorized_resume_reentry.py",
    "intergrax/runtime/execution/suspended_operation/composition.py",
    "intergrax/runtime/execution/suspended_operation/document_store_suspended_operation_store.py",
    "intergrax/runtime/execution/suspended_operation/governed_request.py",
    "intergrax/runtime/execution/suspended_operation/in_memory_store.py",
    "intergrax/runtime/execution/suspended_operation/reentry_coordinator.py",
    "intergrax/runtime/execution/suspended_operation/store_engine.py",
    "intergrax/runtime/execution/suspended_operation/suspended_work_agent_governance_approval_consumption.py",
    "intergrax/runtime/execution/worker_host_task_execution_composition.py",
    "intergrax/runtime/execution/worker_recovery_governed_fulfillment_composition.py",
    "intergrax/runtime/governance/post_run_governance_binding.py",
    "intergrax/runtime/human/agent_governance_grant_lifecycle.py",
    "intergrax/runtime/human/agent_governance_human_approval_grant.py",
    "intergrax/runtime/human/agent_governance_pause_projection.py",
    "intergrax/runtime/human/governed_continuation_bridge.py",
    "intergrax/runtime/human/pause.py",
    "intergrax/runtime/human/request_contract.py",
    "intergrax/runtime/interactions/models.py",
    "intergrax/runtime/interactions/router.py",
    "intergrax/runtime/long_running/__init__.py",
    "intergrax/runtime/long_running/checkpoint_builder.py",
    "intergrax/runtime/long_running/checkpoint_continuation_identity.py",
    "intergrax/runtime/long_running/checkpoint_resume_validation.py",
    "intergrax/runtime/long_running/coordinator.py",
    "intergrax/runtime/long_running/models.py",
    "intergrax/runtime/long_running/partial_results.py",
    # paused_row_isolation.py: class A. read_paused_checkpoints converts list_paused rows one by one; an unreadable row
    # is logged by identity (checkpoint_id, task_id; no tenant id, no payload) and skipped, it stays in the store and is
    # reported again on every pass, so no paused task is lost or marked processed. Read at 58273c334.
    "intergrax/runtime/long_running/paused_row_isolation.py",
    "intergrax/runtime/long_running/persistence_contract.py",
    "intergrax/runtime/long_running/postgresql_task_checkpoint_store.py",
    "intergrax/runtime/long_running/recurrence.py",
    "intergrax/runtime/long_running/resume_planner.py",
    "intergrax/runtime/long_running/scheduled_resume.py",
    "intergrax/runtime/long_running/scheduler.py",
    "intergrax/runtime/long_running/store.py",
    "intergrax/runtime/long_running/uncertain_reconciler.py",
    "intergrax/runtime/long_running/wiring.py",
    "intergrax/runtime/nexus/nexus_loop.py",
    "intergrax/runtime/nexus/orchestration/governed_consequential_operation.py",
    "intergrax/runtime/nexus/orchestration/graph_runner.py",
    "intergrax/runtime/nexus/orchestration/intake_runner.py",
    "intergrax/runtime/nexus/orchestration/internal_continuation_orchestration.py",
    "intergrax/runtime/nexus/orchestration/long_running_bridge.py",
    "intergrax/runtime/nexus/orchestration/task_finisher.py",
    "intergrax/runtime/nexus/retry/__init__.py",
    "intergrax/runtime/nexus/retry/coordinator.py",
    "intergrax/runtime/nexus/tools/agent_governance_approval_pause_bridge.py",
    "intergrax/runtime/nexus/tools/continuation_aware_catalog_tool_host.py",
    "intergrax/runtime/notifications/formatters.py",
    "intergrax/runtime/notifications/templates/escalation.py",
    "intergrax/runtime/notifications/templates/hitl.py",
    "intergrax/runtime/notifications/templates/partial_result.py",
    "intergrax/runtime/persistence/postgresql_opens.py",
    "intergrax/runtime/persistence/sqlite_composition.py",
    "intergrax/runtime/persistence/sqlite_opens.py",
    "intergrax/runtime/policy/mse_hitl_effect_gate.py",
    "intergrax/runtime/runtime_inspection/adapters/continuation_read.py",
    "intergrax/runtime/task/active_task_registry_fulfillment_task_context_reader.py",
    "intergrax/runtime/task/execution_continuation_projection.py",
    # host_tenant_gate.py: class A. Tenant admission gate in front of host task execution (redelivery included): it
    # refuses a task of another tenant, otherwise forwards resume_checkpoint and restore_existing_execution unchanged
    # to HostTaskExecution.execute. It neither restores nor decides resume and is not a retry (B), a new execution (C)
    # or a non-resumable path (D): canonical-resume plumbing on the restart/resume path.
    "intergrax/runtime/task/host_tenant_gate.py",
    "intergrax/runtime/task/nexus_worker_execution.py",
    "intergrax/runtime/task/task_contract.py",
    "intergrax/runtime/task/task_metadata_bridge.py",
    "intergrax/runtime/task/unified_task_runner.py",
    "intergrax/runtime/task/worker_bootstrap.py",
    "intergrax/skills/skill_execution_recovery.py",
)

_INVENTORIED_RESTART_RESUME_PATHS: frozenset[str] = frozenset(_INVENTORIED_RESTART_RESUME_PATHS_SORTED)

_CLASSIFICATION_OVERRIDES: dict[str, RestartResumePathClass] = {
    "applications/governed_contractor_application/host/offline_demo.py": (RestartResumePathClass.E_TEST_LAB_REFERENCE),
    "applications/governed_contractor_application/host/orchestrator.py": (RestartResumePathClass.E_TEST_LAB_REFERENCE),
    # Only reads resume signals: it never restores or resumes execution, and a resumed run
    # cannot be judged by max_steps (fail-closed).
    "intergrax/runtime/governance/post_run_governance_binding.py": (RestartResumePathClass.D_SANCTIONED_NON_RESUMABLE),
    # Audit impact map: only names module paths as data (a removed worker recovery path matches a
    # marker); it never restores, resumes or retries execution.
    "intergrax/platform/enterprise_audit/impact_map.py": (RestartResumePathClass.D_SANCTIONED_NON_RESUMABLE),
    # LKW host and worker composition: opens and injects the canonical continuation state and
    # task checkpoint stores; resume itself stays in the canonical runtime. Listed file by file
    # so a new LKW surface stays unclassified until reviewed.
    "applications/local_workspace_application/host/background_worker_factory.py": (
        RestartResumePathClass.A_CANONICAL_RESUME
    ),
    "applications/local_workspace_application/host/background_worker_main.py": (
        RestartResumePathClass.A_CANONICAL_RESUME
    ),
    "applications/local_workspace_application/host/continuation_state.py": (RestartResumePathClass.A_CANONICAL_RESUME),
    "applications/local_workspace_application/host/host_runtime_composition.py": (
        RestartResumePathClass.A_CANONICAL_RESUME
    ),
    # Guard in front of host task execution: grants or refuses the source scope, then forwards
    # resume_checkpoint and restore_existing_execution unchanged to the inner host execution
    # (lines 90-105). It neither restores nor decides resume, so it is canonical-resume plumbing
    # like the composition files above, not a retry (B), a new execution (C) or a non-resumable
    # path (D). Per-file on purpose: no prefix for the application.
    "applications/local_workspace_application/host/source_scope_authority.py": (
        RestartResumePathClass.A_CANONICAL_RESUME
    ),
    # Dispute Sim host factory (AFS-W3-23-P17): opens the task checkpoint store and, in STRICT mode,
    # requires and injects the durable execution continuation store; resume itself stays in the
    # canonical runtime. Per-file on purpose: no prefix for the application.
    "applications/dispute_sim_application/host/factory.py": (RestartResumePathClass.A_CANONICAL_RESUME),
}

# Prefix families sharing one restart/resume semantic responsibility (most specific first).
_PREFIX_CLASSIFICATION: tuple[tuple[str, RestartResumePathClass], ...] = (
    ("intergrax/runtime/execution/debug_lab_nexus_loop.py", RestartResumePathClass.E_TEST_LAB_REFERENCE),
    (
        "applications/local_workspace_application/scripts/run-lkw-slack-ask-workflow-proof.py",
        RestartResumePathClass.E_TEST_LAB_REFERENCE,
    ),
    ("applications/lab_application/", RestartResumePathClass.E_TEST_LAB_REFERENCE),
    ("applications/poc_template_application/", RestartResumePathClass.E_TEST_LAB_REFERENCE),
    ("intergrax/debug/", RestartResumePathClass.E_TEST_LAB_REFERENCE),
    ("intergrax/eval/", RestartResumePathClass.E_TEST_LAB_REFERENCE),
    ("intergrax/experiments/", RestartResumePathClass.E_TEST_LAB_REFERENCE),
    ("intergrax/runtime/nexus/retry/", RestartResumePathClass.B_CANONICAL_RETRY),
    ("intergrax/runtime/execution/retry/", RestartResumePathClass.B_CANONICAL_RETRY),
    ("intergrax/contracts/execution_retry.py", RestartResumePathClass.B_CANONICAL_RETRY),
    ("intergrax/runtime/resilience/local_provider_retry_budget.py", RestartResumePathClass.B_CANONICAL_RETRY),
    ("intergrax/runtime/execution/fan_out_partial_recovery.py", RestartResumePathClass.C_NEW_EXECUTION_AFTER_FAILURE),
    ("intergrax/runtime/execution/child.py", RestartResumePathClass.C_NEW_EXECUTION_AFTER_FAILURE),
    ("intergrax/runtime/execution/decision_recovery.py", RestartResumePathClass.D_SANCTIONED_NON_RESUMABLE),
    ("intergrax/runtime/notifications/formatters.py", RestartResumePathClass.D_SANCTIONED_NON_RESUMABLE),
    ("intergrax/runtime/long_running/", RestartResumePathClass.A_CANONICAL_RESUME),
    ("intergrax/runtime/execution/continuation/", RestartResumePathClass.A_CANONICAL_RESUME),
    ("intergrax/runtime/execution/suspended_operation/", RestartResumePathClass.A_CANONICAL_RESUME),
    ("intergrax/contracts/execution/suspended_operation/", RestartResumePathClass.A_CANONICAL_RESUME),
    ("intergrax/contracts/execution_continuation", RestartResumePathClass.A_CANONICAL_RESUME),
    ("intergrax/contracts/delegated_execution_continuation.py", RestartResumePathClass.A_CANONICAL_RESUME),
    ("intergrax/runtime/execution/delegated_execution/", RestartResumePathClass.A_CANONICAL_RESUME),
    ("intergrax/runtime/execution/active_execution_continuation_store.py", RestartResumePathClass.A_CANONICAL_RESUME),
    ("intergrax/runtime/background_execution/", RestartResumePathClass.A_CANONICAL_RESUME),
    ("intergrax/runtime/cancellation/", RestartResumePathClass.A_CANONICAL_RESUME),
    ("intergrax/runtime/human/", RestartResumePathClass.A_CANONICAL_RESUME),
    ("intergrax/autonomous_work/", RestartResumePathClass.A_CANONICAL_RESUME),
    ("intergrax/applications/_shared/", RestartResumePathClass.A_CANONICAL_RESUME),
    ("intergrax/agents/persistence/checkpoint_wiring.py", RestartResumePathClass.A_CANONICAL_RESUME),
    ("intergrax/runtime/task/", RestartResumePathClass.A_CANONICAL_RESUME),
    ("intergrax/runtime/execution/execution_terminal/", RestartResumePathClass.A_CANONICAL_RESUME),
    ("intergrax/runtime/nexus/orchestration/", RestartResumePathClass.A_CANONICAL_RESUME),
    ("intergrax/runtime/nexus/tools/", RestartResumePathClass.A_CANONICAL_RESUME),
    ("intergrax/runtime/nexus/nexus_loop.py", RestartResumePathClass.A_CANONICAL_RESUME),
    ("intergrax/runtime/events/", RestartResumePathClass.A_CANONICAL_RESUME),
    ("intergrax/runtime/persistence/", RestartResumePathClass.A_CANONICAL_RESUME),
    ("intergrax/runtime/policy/", RestartResumePathClass.A_CANONICAL_RESUME),
    ("intergrax/runtime/runtime_inspection/", RestartResumePathClass.A_CANONICAL_RESUME),
    ("intergrax/runtime/interactions/", RestartResumePathClass.A_CANONICAL_RESUME),
    ("intergrax/queueing/", RestartResumePathClass.A_CANONICAL_RESUME),
    ("intergrax/integrations/", RestartResumePathClass.A_CANONICAL_RESUME),
    ("intergrax/contracts/autonomous_work/", RestartResumePathClass.A_CANONICAL_RESUME),
    ("intergrax/contracts/runtime_inspection/", RestartResumePathClass.A_CANONICAL_RESUME),
    ("intergrax/contracts/decision/", RestartResumePathClass.A_CANONICAL_RESUME),
    ("intergrax/contracts/agent_run.py", RestartResumePathClass.A_CANONICAL_RESUME),
    ("intergrax/contracts/task_metadata_keys.py", RestartResumePathClass.A_CANONICAL_RESUME),
    ("intergrax/background_tasks/", RestartResumePathClass.A_CANONICAL_RESUME),
    ("intergrax/runtime/notifications/templates/", RestartResumePathClass.A_CANONICAL_RESUME),
    ("intergrax/runtime/execution/budget/", RestartResumePathClass.A_CANONICAL_RESUME),
    ("intergrax/skills/", RestartResumePathClass.A_CANONICAL_RESUME),
    ("intergrax/runtime/execution/", RestartResumePathClass.A_CANONICAL_RESUME),
    ("applications/governed_contractor_application/", RestartResumePathClass.A_CANONICAL_RESUME),
)


def classify_restart_resume_path(path: str) -> RestartResumePathClass:
    """Positive classification only; unknown surfaces must not default to canonical resume."""
    if path in _CLASSIFICATION_OVERRIDES:
        return _CLASSIFICATION_OVERRIDES[path]
    lowered = path.lower()
    if any(
        token in lowered
        for token in (
            "/debug/",
            "/eval/",
            "/experiments/",
            "/scripts/",
        )
    ):
        return RestartResumePathClass.E_TEST_LAB_REFERENCE
    for prefix, classification in _PREFIX_CLASSIFICATION:
        if path == prefix:
            return classification
        if not path.startswith(prefix):
            continue
        if (
            classification is RestartResumePathClass.A_CANONICAL_RESUME
            and path not in _INVENTORIED_RESTART_RESUME_PATHS
        ):
            continue
        return classification
    return RestartResumePathClass.G_UNCLEAR


def _summary_for(path: str, classification: RestartResumePathClass) -> str:
    return f"{classification.value}: {path}"


def build_restart_resume_registry() -> tuple[RegisteredRestartResumePath, ...]:
    rows: list[RegisteredRestartResumePath] = []
    # Union with the snapshot so a stale snapshot entry surfaces as an orphan (fail-closed).
    snapshot_keys = frozenset((path, "module") for path in _INVENTORIED_RESTART_RESUME_PATHS)
    keys = snapshot_keys | discover_restart_resume_path_keys()
    for path, surface_id in sorted(keys):
        classification = classify_restart_resume_path(path)
        rows.append(
            RegisteredRestartResumePath(
                path=path,
                surface_id=surface_id,
                classification=classification,
                summary=_summary_for(path, classification),
            ),
        )
    return tuple(rows)


RESTART_RESUME_REGISTRY: tuple[RegisteredRestartResumePath, ...] = build_restart_resume_registry()


def compare_restart_resume_registry(
    discovered: frozenset[tuple[str, str]],
    registry: tuple[RegisteredRestartResumePath, ...],
) -> RestartResumeParityResult:
    reg_keys = frozenset((row.path, row.surface_id) for row in registry)
    unknown = discovered - reg_keys
    orphan = reg_keys - discovered
    bypass = frozenset(
        (row.path, row.surface_id)
        for row in registry
        if row.classification is RestartResumePathClass.F_PRODUCTION_BYPASS
    )
    unclassified = frozenset(
        (row.path, row.surface_id) for row in registry if row.classification is RestartResumePathClass.G_UNCLEAR
    )
    ok = not unknown and not orphan and not bypass and not unclassified
    return RestartResumeParityResult(
        unknown=unknown,
        orphan=orphan,
        production_bypass=bypass,
        unclassified=unclassified,
        ok=ok,
    )
