# T-IGX-219-A | ARCH-FREEZE 076-A: remaining partials F3, B7, B4 residual, Weaviate, prompt@N, strict MCP

Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84
Mandate: governance/mandates/M-002.yaml
Base: origin/development 13c8bc1df

## Scope

- F3: every background task handler declares whether it causes external side effects; an undeclared handler is
  refused at registration, a declared effect must go through RuntimeToolInvoker.
- B7: the out-of-process durable worker refuses a process-local identity store and opens its own checkpoint client.
- B4 residual: a wake that cannot claim a non-terminal row is delivered again instead of acknowledged; an expired
  RUNNING row is recovered by its redelivered wake.
- UNCERTAIN wake: a re-claimed row with an unknown ledger outcome is not run again when the handler declares
  external effects; a completed ledger entry is replayed onto the row; `RetryableHandlerError` releases the claim.
- A task without an idempotency key whose handler declares external effects runs under the ledger, keyed by task
  and run; after a dead worker it needs operator reconciliation, and without a ledger it is refused.
- Weaviate: a client open refuses an injected vector store.
- `prompt@N`: a versioned prompt reference binds and pins that version.
- Strict MCP: a fails-closed host cannot compose without a harness auth that requires a principal; hosts pass it.

## Test contract

- `uv run pytest tests/unit/queueing tests/unit/applications/test_arch_freeze_skill_bridge_package_d.py tests/unit/applications/test_mcp_fails_closed_posture_wiring.py tests/unit/integrations/providers/vector_store/test_af_a_milvus_weaviate_no_inner_stub.py`
- Failures that remain in the affected suites are identical on the unmodified base.

## Write set

- `applications/dispute_sim_application/host/factory.py`
- `applications/dispute_sim_application/mcp/server.py`
- `applications/governed_contractor_application/host/factory.py`
- `applications/governed_contractor_application/mcp/server.py`
- `applications/intergrax_assistant_application/host/factory.py`
- `applications/intergrax_assistant_application/mcp/server.py`
- `applications/lab_application/host/factory.py`
- `applications/lab_application/mcp/server.py`
- `applications/legal_application/host/factory.py`
- `applications/legal_application/mcp/server.py`
- `applications/local_workspace_application/background_ingest/worker_handler.py`
- `applications/local_workspace_application/host/factory.py`
- `applications/local_workspace_application/mcp/server.py`
- `applications/local_workspace_application/workspaces/knowledge_ingestion.py`
- `applications/local_workspace_application/workspaces/sync_worker.py`
- `applications/poc_template_application/host/factory.py`
- `applications/poc_template_application/mcp/server.py`
- `applications/research_application/host/factory.py`
- `applications/research_application/mcp/server.py`
- `governance/tickets/T-IGX-219-A.md`
- `intergrax/applications/_shared/identity_wiring.py`
- `intergrax/applications/_shared/mcp_application_server.py`
- `intergrax/applications/_shared/mcp_catalog_invocation_bridge.py`
- `intergrax/applications/_shared/mcp_catalog_tools.py`
- `intergrax/applications/_shared/mcp_harness_principal.py`
- `intergrax/applications/_shared/mcp_nexus_server.py`
- `intergrax/applications/_shared/mcp_server_engine.py`
- `intergrax/applications/_shared/queue_worker_wiring.py`
- `intergrax/applications/_shared/skill_bridge_wiring.py`
- `intergrax/integrations/providers/vector_store/weaviate/opens.py`
- `intergrax/memory/retention_sweep.py`
- `intergrax/queueing/providers/document_store/document_store_task_queue.py`
- `intergrax/queueing/worker/dispatcher.py`
- `intergrax/queueing/worker/execution.py`
- `intergrax/queueing/worker/registry.py`
- `intergrax/runtime/nexus/artifacts/retention.py`
- `intergrax/runtime/task/nexus_worker_execution.py`
- `intergrax/runtime/vendor_knowledge/sync_worker.py`
- `intergrax/scaffold/canonical_host_templates.py`
- `intergrax/scaffold/new_application.py`
- `intergrax/scaffold/new_application_product.py`
- `intergrax/skills/execution_binding.py`
- `intergrax/skills/instruction_policy_pins.py`
- `tests/integration/queueing/providers/test_kafka_worker_integration.py`
- `tests/integration/queueing/providers/test_rabbitmq_worker_integration.py`
- `tests/integration/runtime/test_obs_universal_spine_async_e2e.py`
- `tests/integration/runtime/test_terminal_diagnostic_production_e2e.py`
- `tests/integration/runtime/transport/test_transport_concurrency.py`
- `tests/integration/runtime/transport/test_transport_switch.py`
- `tests/qualification/bg_01/test_bg_01_gates.py`
- `tests/qualification/dist_scale_x/p2_multiprocess_worker.py`
- `tests/qualification/dist_scale_x/p2_rabbit_multiprocess_worker.py`
- `tests/qualification/dist_scale_x/p3_multiprocess_worker.py`
- `tests/qualification/dist_scale_x/p3_rabbit_multiprocess_worker.py`
- `tests/qualification/pdc_x/d7/test_d7_dead_letter.py`
- `tests/qualification/pdc_x/d7/test_d7_enqueue_identity.py`
- `tests/qualification/pdc_x/xd/test_xd_05_host_background.py`
- `tests/qualification/pdc_x/xd/test_xd_06_background_security.py`
- `tests/qualification/pdc_x/xd/test_xd_11_observability.py`
- `tests/unit/applications/test_arch_freeze_skill_bridge_package_d.py`
- `tests/unit/applications/test_mcp_fails_closed_posture_wiring.py`
- `tests/unit/background_tasks/test_worker_runtime.py`
- `tests/unit/hosting/test_rw_recovery_drain_wait_for_idle.py`
- `tests/unit/integrations/providers/vector_store/test_af_a_milvus_weaviate_no_inner_stub.py`
- `tests/unit/queueing/providers/test_broker_worker_base.py`
- `tests/unit/queueing/test_arch_freeze_076_b_celery_wake_dispatcher.py`
- `tests/unit/queueing/test_arch_freeze_076_f_worker_idempotency_topology.py`
- `tests/unit/queueing/test_document_store_task_queue.py`
- `tests/unit/queueing/test_rw_recovery_no_double_execution.py`
- `tests/unit/queueing/test_worker_bootstrap.py`
- `tests/unit/queueing/worker/test_dispatcher_handler_retry.py`
- `tests/unit/queueing/worker/test_dispatcher_identity_retry.py`
- `tests/unit/queueing/worker/test_dispatcher_retry.py`
- `tests/unit/queueing/worker/test_dispatcher_retry_hook.py`
- `tests/unit/queueing/worker/test_execution.py`
- `tests/unit/runtime/architecture/test_diag_foundation_4_entrypoint_consistency.py`
- `tests/unit/runtime/background_execution/test_background_causal_evidence_admission_paths.py`
- `tests/unit/runtime/background_execution/test_background_execution_bootstrap.py`
- `tests/unit/runtime/background_execution/test_background_execution_identity.py`
- `tests/unit/runtime/background_execution/test_background_execution_reentry_admission.py`
- `tests/unit/runtime/background_execution/test_ue_9a_background_identity_redelivery.py`
- `tests/unit/runtime/vendor_knowledge/test_indexed_source_eligibility.py`
- `tests/unit/runtime/vendor_knowledge/test_sync_task.py`

## Out of scope

- Resuming, without operator reconciliation, a task with declared external effects whose worker died.
- No FRZ PASS is claimed; merge.

## Lifecycle state

quality_gate

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.

Review: PASS @ 4112f07ba79ba4170c074a23ef01126215c59ce2
Reviewer session: local_3929cdf0-c485-48f5-b120-4db6cd822ddb
Reviewed PR: #1062 merged as 38a1c5429cd9dfe0b2a979ea70864322e59b9652
