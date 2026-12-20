# AFS-W7-11 surface classification since b233c61b (D record input, FRZ-EXE-07 / FRZ-GOV-09)

**Status:** record only. No row verdict is made here and no FRZ row is claimed PASS; this is input for the W7 re-audit.
**Range:** `git diff --name-status b233c61b aabbddf4 -- intergrax agents applications` (1938 changed paths in total; test files and `__init__.py` excluded below).
**Selection:** production `.py` paths whose path matches a surface-kind keyword (scheduler, worker, MCP ingress, durable store, plugin/extension, skill). The keyword filter is mechanical and can over- or under-select; the re-audit must not treat it as complete.
**Catalogue:** the GX2-18 invariant (`tests/qualification/governance/gov_x2/catalog.py:211-221`) is evidenced by `test_gr12_final_f24_catalogued_surfaces_match_bypass_inventory` (`tests/qualification/governance/gr12/test_gr12_final_control_plane_qualification.py:227`), which iterates `gr12_applicable_surfaces()` over `GR12_CONTROL_PLANE_SURFACES` (`tests/qualification/governance/gr12/catalog.py:821`). It has 31 path_ids and 27 `production_entrypoint` values. "In catalogue = yes" means the module is the module of (or a prefix of) a catalogued `production_entrypoint`, or the dotted module name appears in `gr12/catalog.py`. "no" means no such match (the catalogue is keyed by control-plane mutation entrypoints, so "no" does not by itself state a bypass; it states the surface is not catalogued).

**Counts:** 305 surfaces selected; in catalogue yes = 1, no = 304.

**PLG-07 skill-factory change:** `intergrax/skills/registry/factory.py` is modified in the range (`git log b233c61b..aabbddf4 -- intergrax/skills/registry/factory.py`: `a49ce3dd0f`, `ef188d60bc`, `3bf1fa0afb`); see its row for the catalogue match. PLG-07 gateway history outside the range: `bfd2d6ad96`, `0b0f865479`.

| path | surface kind | in catalogue | note |
| --- | --- | --- | --- |
| `agents/organization_worker/organization_worker_agent.py` | worker | no | git status M |
| `applications/dispute_sim_application/mcp/server.py` | MCP ingress | no | git status M |
| `applications/governed_contractor_application/host/governed_external_work_host_stores.py` | durable store | no | git status A |
| `applications/governed_contractor_application/host/sqlite_governed_external_work_host_store_bundle.py` | durable store | no | git status A |
| `applications/governed_contractor_application/host/stores.py` | durable store | no | git status M |
| `applications/governed_contractor_application/mcp/server.py` | MCP ingress | no | git status M |
| `applications/intergrax_assistant_application/mcp/server.py` | MCP ingress | no | git status M |
| `applications/lab_application/mcp/server.py` | MCP ingress | no | git status M |
| `applications/legal_application/mcp/server.py` | MCP ingress | no | git status M |
| `applications/local_workspace_application/background_ingest/contracts.py` | worker | no | git status M |
| `applications/local_workspace_application/background_ingest/enqueue.py` | worker | no | git status M |
| `applications/local_workspace_application/background_ingest/handler.py` | worker | no | git status M |
| `applications/local_workspace_application/background_ingest/worker_handler.py` | worker | no | git status M |
| `applications/local_workspace_application/host/background_worker_factory.py` | worker | no | git status M |
| `applications/local_workspace_application/host/background_worker_main.py` | worker | no | git status M |
| `applications/local_workspace_application/mcp/server.py` | MCP ingress | no | git status M |
| `applications/local_workspace_application/scripts/run-lkw-background-task-proof.py` | worker | no | git status M |
| `applications/local_workspace_application/serving/background_task_proof_routes.py` | worker | no | git status M |
| `applications/local_workspace_application/workspaces/background_task_failure.py` | worker | no | git status A |
| `applications/local_workspace_application/workspaces/document_store_factory.py` | durable store | no | git status M |
| `applications/local_workspace_application/workspaces/sync_worker.py` | worker | no | git status M |
| `applications/poc_template_application/mcp/server.py` | MCP ingress | no | git status M |
| `applications/research_application/host/skill_wiring.py` | skill/skill-factory | no | git status M |
| `applications/research_application/mcp/server.py` | MCP ingress | no | git status M |
| `intergrax/agent_distribution/in_memory_stores.py` | durable store | no | git status M |
| `intergrax/agent_distribution/sqlite_payload_legacy.py` | durable store | no | git status A |
| `intergrax/agent_distribution/sqlite_stores.py` | durable store | no | git status M |
| `intergrax/agent_distribution/stores.py` | durable store | no | git status M |
| `intergrax/agents/persistence/checkpoint_store.py` | durable store | no | git status M |
| `intergrax/agents/persistence/checkpoint_wiring.py` | durable store | no | git status M |
| `intergrax/agents/persistence/compensation_enqueue.py` | durable store | no | git status M |
| `intergrax/agents/persistence/compensation_queue_store.py` | durable store | no | git status M |
| `intergrax/agents/persistence/compensation_queue_worker.py` | worker/durable store | no | git status M |
| `intergrax/agents/persistence/declarative_tool_executor.py` | durable store | no | git status M |
| `intergrax/agents/persistence/idempotency_ledger_bridge.py` | durable store | no | git status M |
| `intergrax/agents/persistence/session_persistence.py` | durable store | no | git status M |
| `intergrax/agents/persistence/tool_action_validation.py` | durable store | no | git status M |
| `intergrax/applications/_shared/durable_agent_platform_runtime.py` | durable store | no | git status M |
| `intergrax/applications/_shared/durable_registry_projection_input_store.py` | durable store | no | git status A |
| `intergrax/applications/_shared/integrations/persistence.py` | durable store | no | git status A |
| `intergrax/applications/_shared/mcp_application_server.py` | MCP ingress | no | git status A |
| `intergrax/applications/_shared/mcp_catalog_invocation_bridge.py` | MCP ingress | no | git status A |
| `intergrax/applications/_shared/mcp_catalog_side_effect_enforcement.py` | MCP ingress | no | git status A |
| `intergrax/applications/_shared/mcp_catalog_tools.py` | MCP ingress | no | git status M |
| `intergrax/applications/_shared/mcp_developer_api.py` | MCP ingress | no | git status A |
| `intergrax/applications/_shared/mcp_engine_concurrency.py` | MCP ingress | no | git status A |
| `intergrax/applications/_shared/mcp_harness_principal.py` | MCP ingress | no | git status A |
| `intergrax/applications/_shared/mcp_host_execution_transport_cancel.py` | MCP ingress | no | git status A |
| `intergrax/applications/_shared/mcp_host_mount.py` | MCP ingress | no | git status A |
| `intergrax/applications/_shared/mcp_identity_mode.py` | MCP ingress | no | git status A |
| `intergrax/applications/_shared/mcp_import_guard.py` | MCP ingress | no | git status M |
| `intergrax/applications/_shared/mcp_invocation_id.py` | MCP ingress | no | git status A |
| `intergrax/applications/_shared/mcp_nexus_server.py` | MCP ingress | no | git status M |
| `intergrax/applications/_shared/mcp_server_engine.py` | MCP ingress | no | git status A |
| `intergrax/applications/_shared/mcp_task_control_coupling.py` | MCP ingress | no | git status A |
| `intergrax/applications/_shared/mcp_transport_detachment_supervision_coupling.py` | MCP ingress | no | git status A |
| `intergrax/applications/_shared/mcp_wire_errors.py` | MCP ingress | no | git status A |
| `intergrax/applications/_shared/plugin_bootstrap.py` | plugin/extension | no | git status M |
| `intergrax/applications/_shared/production_execution_continuation_store.py` | durable store | no | git status A |
| `intergrax/applications/_shared/production_platform_persistence.py` | durable store | no | git status M |
| `intergrax/applications/_shared/profile_resolution/activation_store.py` | durable store | no | git status M |
| `intergrax/applications/_shared/profile_resolution/persistence.py` | durable store | no | git status M |
| `intergrax/applications/_shared/queue_worker_wiring.py` | worker | no | git status M |
| `intergrax/applications/_shared/registry_projection_descriptor_sqlite.py` | durable store | no | git status A |
| `intergrax/applications/_shared/registry_snapshot_persistence.py` | durable store | no | git status A |
| `intergrax/applications/_shared/registry_snapshot_store.py` | durable store | no | git status M |
| `intergrax/applications/_shared/skill_bridge_wiring.py` | skill/skill-factory | no | git status M |
| `intergrax/applications/_shared/skill_wiring.py` | skill/skill-factory | no | git status M |
| `intergrax/applications/_shared/sqlite_async_task_index.py` | durable store | no | git status M |
| `intergrax/applications/_shared/uca6c_marketplace_qualified_execution_composition.py` | plugin/extension | no | git status A |
| `intergrax/applications/_shared/unwired_queue_worker_refusal.py` | worker | no | git status A |
| `intergrax/autonomous_work/worker_capability_fulfillment_composition.py` | worker | no | git status M |
| `intergrax/autonomous_work/worker_capability_fulfillment_coordinator.py` | worker | no | git status M |
| `intergrax/autonomous_work/worker_capability_fulfillment_ports.py` | worker | no | git status M |
| `intergrax/autonomous_work/worker_configuration_opportunity_discovery_adapter.py` | worker | no | git status A |
| `intergrax/autonomous_work/worker_configured_capability_execution_fulfillment_service.py` | worker | no | git status A |
| `intergrax/autonomous_work/worker_configured_capability_fulfillment_service.py` | worker | no | git status A |
| `intergrax/autonomous_work/worker_qualified_capability_resume_coordinator.py` | worker | no | git status M |
| `intergrax/autonomous_work/worker_recovery_governed_fulfillment_composition.py` | worker | no | git status M |
| `intergrax/background_tasks/active_work.py` | worker | no | git status A |
| `intergrax/background_tasks/worker_runtime.py` | worker | no | git status M |
| `intergrax/contracts/autonomous_work/worker_budget_accounting.py` | worker | no | git status M |
| `intergrax/contracts/autonomous_work/worker_capability_recovery.py` | worker | no | git status M |
| `intergrax/contracts/autonomous_work/worker_configured_capability_execution.py` | worker | no | git status A |
| `intergrax/contracts/autonomous_work/worker_configured_capability_fulfillment.py` | worker | no | git status A |
| `intergrax/contracts/autonomous_work/worker_qualified_capability_resume.py` | worker | no | git status M |
| `intergrax/contracts/background_egress_guard.py` | worker | no | git status A |
| `intergrax/contracts/execution/suspended_operation/descriptor_persisted.py` | durable store | no | git status A |
| `intergrax/contracts/execution_budget_ledger_port.py` | durable store | no | git status M |
| `intergrax/contracts/governed_external_work_host_store_bundle.py` | durable store | no | git status A |
| `intergrax/contracts/governed_external_work_host_store_lifecycle.py` | durable store | no | git status A |
| `intergrax/contracts/idempotency_store.py` | durable store | no | git status M |
| `intergrax/contracts/marketplace/handoff_traceability.py` | plugin/extension | no | git status M |
| `intergrax/contracts/mcp_server_definition.py` | MCP ingress | no | git status A |
| `intergrax/contracts/provider_invocation_store.py` | durable store | no | git status M |
| `intergrax/contracts/tools/marketplace_gap_acquisition_strategy.py` | plugin/extension | no | git status A |
| `intergrax/contracts/tools/marketplace_qualified_capability.py` | plugin/extension | no | git status M |
| `intergrax/contracts/tools/marketplace_tool_execution_intent.py` | plugin/extension | no | git status A |
| `intergrax/contracts/tools/qualified_marketplace_tool_execution_intent.py` | plugin/extension | no | git status M |
| `intergrax/contracts/worker_execution_commit_authority_loss_decision.py` | worker | no | git status A |
| `intergrax/contracts/worker_execution_ownership_revocation.py` | worker | no | git status A |
| `intergrax/core/plugin_env.py` | plugin/extension | no | git status M |
| `intergrax/core/plugins/admission.py` | plugin/extension | no | git status M |
| `intergrax/core/plugins/discovery.py` | plugin/extension | yes (`gr12/catalog.py`: `intergrax.core.plugins.discovery.register_plugins_with_report`) | git status M |
| `intergrax/core/plugins/first_party.py` | plugin/extension | no | git status A |
| `intergrax/core/plugins/installed_digest.py` | plugin/extension | no | git status A |
| `intergrax/core/plugins/selection_ref.py` | plugin/extension | no | git status M |
| `intergrax/distributed/contracts/kv_store.py` | durable store | no | git status M |
| `intergrax/distributed/providers/redis_idempotency_store.py` | durable store | no | git status M |
| `intergrax/distributed/providers/redis_kv_store.py` | durable store | no | git status M |
| `intergrax/distributed/providers/sqlite_kv_store.py` | durable store | no | git status M |
| `intergrax/experiments/persistence_contract.py` | durable store | no | git status M |
| `intergrax/experiments/store.py` | durable store | no | git status M |
| `intergrax/integrations/configured_relational_store_execution_binding.py` | durable store | no | git status A |
| `intergrax/integrations/contracts/configured_relational_store_execution.py` | durable store | no | git status A |
| `intergrax/integrations/contracts/document_store_process_durability.py` | durable store | no | git status M |
| `intergrax/integrations/contracts/relational_store_bounded_query.py` | durable store | no | git status A |
| `intergrax/integrations/credentials/secrets_store_resolver.py` | durable store | no | git status M |
| `intergrax/integrations/execution_bound_configured_relational_store_port.py` | durable store | no | git status A |
| `intergrax/integrations/providers/document_store/cassandra/adapter.py` | durable store | no | git status M |
| `intergrax/integrations/providers/document_store/cassandra/bundle.py` | durable store | no | git status M |
| `intergrax/integrations/providers/document_store/cassandra/client.py` | durable store | no | git status M |
| `intergrax/integrations/providers/document_store/dynamodb/bundle.py` | durable store | no | git status M |
| `intergrax/integrations/providers/document_store/mongodb/adapter.py` | durable store | no | git status M |
| `intergrax/integrations/providers/document_store/mongodb/bundle.py` | durable store | no | git status M |
| `intergrax/integrations/providers/document_store/mongodb/client.py` | durable store | no | git status M |
| `intergrax/integrations/providers/document_store/mongodb/opens.py` | durable store | no | git status M |
| `intergrax/integrations/providers/graph_store/memgraph/bundle.py` | durable store | no | git status M |
| `intergrax/integrations/providers/graph_store/neo4j/bundle.py` | durable store | no | git status M |
| `intergrax/integrations/providers/message_bus/celery/bundle.py` | scheduler | no | git status M |
| `intergrax/integrations/providers/message_bus/celery/config.py` | scheduler | no | git status M |
| `intergrax/integrations/providers/relational_store/postgresql/adapter.py` | durable store | no | git status M |
| `intergrax/integrations/providers/relational_store/postgresql/session.py` | durable store | no | git status M |
| `intergrax/integrations/providers/relational_store/sqlite/adapter.py` | durable store | no | git status M |
| `intergrax/integrations/providers/relational_store/sqlite/configuration_payload_codec.py` | durable store | no | git status A |
| `intergrax/integrations/providers/secrets_store/doppler/bundle.py` | durable store | no | git status M |
| `intergrax/integrations/providers/secrets_store/infisical/bundle.py` | durable store | no | git status M |
| `intergrax/integrations/providers/vector_store/chroma/bundle.py` | durable store | no | git status M |
| `intergrax/integrations/providers/vector_store/chroma/config.py` | durable store | no | git status M |
| `intergrax/integrations/providers/vector_store/chroma/opens.py` | durable store | no | git status M |
| `intergrax/integrations/providers/vector_store/inmemory/bundle.py` | durable store | no | git status M |
| `intergrax/integrations/providers/vector_store/inmemory/integration.py` | durable store | no | git status M |
| `intergrax/integrations/providers/vector_store/inmemory/opens.py` | durable store | no | git status M |
| `intergrax/integrations/providers/vector_store/lancedb/bundle.py` | durable store | no | git status M |
| `intergrax/integrations/providers/vector_store/milvus/opens.py` | durable store | no | git status M |
| `intergrax/integrations/providers/vector_store/milvus/rag_store.py` | durable store | no | git status M |
| `intergrax/integrations/providers/vector_store/pinecone/config.py` | durable store | no | git status M |
| `intergrax/integrations/providers/vector_store/pinecone/opens.py` | durable store | no | git status M |
| `intergrax/integrations/providers/vector_store/qdrant/config.py` | durable store | no | git status M |
| `intergrax/integrations/providers/vector_store/qdrant/index_administration.py` | durable store | no | git status M |
| `intergrax/integrations/providers/vector_store/qdrant/opens.py` | durable store | no | git status M |
| `intergrax/integrations/providers/vector_store/qdrant/rag_store.py` | durable store | no | git status M |
| `intergrax/integrations/providers/vector_store/vespa/config.py` | durable store | no | git status M |
| `intergrax/integrations/providers/vector_store/vespa/opens.py` | durable store | no | git status M |
| `intergrax/integrations/providers/vector_store/weaviate/opens.py` | durable store | no | git status M |
| `intergrax/integrations/providers/vector_store/weaviate/rag_store.py` | durable store | no | git status M |
| `intergrax/integrations/providers/vector_store/weaviate/schema.py` | durable store | no | git status M |
| `intergrax/integrations/relational_store_execution_adapter.py` | durable store | no | git status A |
| `intergrax/lab/organization_worker.py` | worker | no | git status M |
| `intergrax/marketplace/acquisition/uca_acquisition_strategy.py` | plugin/extension | no | git status M |
| `intergrax/memory/contracts/provider_durability_evidence.py` | durable store | no | git status M |
| `intergrax/memory/conversational_memory_persistence.py` | durable store | no | git status A |
| `intergrax/memory/provider_qualification/durable_user_profile.py` | durable store | no | git status A |
| `intergrax/memory/stores/sqlite_conversational_memory_store.py` | durable store | no | git status M |
| `intergrax/memory/stores/sqlite_experience_consent_registry.py` | durable store | no | git status A |
| `intergrax/memory/stores/sqlite_trusted_experience_store.py` | durable store | no | git status A |
| `intergrax/memory/stores/sqlite_user_profile_store.py` | durable store | no | git status M |
| `intergrax/model_inference/workers/task_runner.py` | worker | no | git status M |
| `intergrax/platform/enterprise_audit/schedule.py` | scheduler | no | git status A |
| `intergrax/queueing/providers/document_store/colocated_worker.py` | worker/durable store | no | git status M |
| `intergrax/queueing/providers/document_store/document_store_task_queue.py` | durable store | no | git status M |
| `intergrax/queueing/providers/document_store/durable_wake_task_queue.py` | durable store | no | git status A |
| `intergrax/queueing/providers/document_store/lease_heartbeat.py` | durable store | no | git status A |
| `intergrax/queueing/providers/document_store/task_row_lease.py` | durable store | no | git status A |
| `intergrax/queueing/worker/dispatcher.py` | worker | no | git status M |
| `intergrax/queueing/worker/execution.py` | worker | no | git status M |
| `intergrax/queueing/worker/registry.py` | worker | no | git status M |
| `intergrax/rag/graph/providers/inmemory_graph_store.py` | durable store | no | git status M |
| `intergrax/rag/vectorstore/bootstrap/integration_vectorstore.py` | durable store | no | git status M |
| `intergrax/rag/vectorstore/contracts/vector_store.py` | durable store | no | git status M |
| `intergrax/rag/vectorstore/hybrid/lexical_hybrid.py` | durable store | no | git status M |
| `intergrax/rag/vectorstore/soak/prod_slo.py` | durable store | no | git status M |
| `intergrax/runtime/adaptive/agent_design_search/promotion_journal.py` | durable store | no | git status A |
| `intergrax/runtime/adaptive/agent_design_search/sqlite_aggregate_accounting.py` | durable store | no | git status A |
| `intergrax/runtime/adaptive/agent_design_search/sqlite_archive.py` | durable store | no | git status A |
| `intergrax/runtime/adaptive/agent_design_search/sqlite_experience_store.py` | durable store | no | git status A |
| `intergrax/runtime/adaptive/agent_design_search/sqlite_trial_journal.py` | durable store | no | git status A |
| `intergrax/runtime/adaptive/agent_design_search/w2_store.py` | durable store | no | git status A |
| `intergrax/runtime/adaptive/profile_mutation_store.py` | durable store | no | git status M |
| `intergrax/runtime/adaptive/profile_pointer_store.py` | durable store | no | git status M |
| `intergrax/runtime/agent_governance/document_store_audit_sink.py` | durable store | no | git status A |
| `intergrax/runtime/background_execution/admission_wiring.py` | worker | no | git status M |
| `intergrax/runtime/capacity/scheduler.py` | scheduler | no | git status M |
| `intergrax/runtime/context_lifecycle/sqlite_repository.py` | durable store | no | git status M |
| `intergrax/runtime/decision_plugin_pre_load.py` | plugin/extension | no | git status M |
| `intergrax/runtime/diagnostics/document_store_problem_persistence.py` | durable store | no | git status M |
| `intergrax/runtime/enterprise_reliability/sqlite_provider_invocation_store.py` | durable store | no | git status A |
| `intergrax/runtime/events/context_skill_recording.py` | skill/skill-factory | no | git status M |
| `intergrax/runtime/events/store.py` | durable store | no | git status M |
| `intergrax/runtime/execution/attempt_lifecycle/persistence.py` | durable store | no | git status M |
| `intergrax/runtime/execution/budget/ledger.py` | durable store | no | git status M |
| `intergrax/runtime/execution/budget/persistence.py` | durable store | no | git status M |
| `intergrax/runtime/execution/budget/sqlite_accounting_store.py` | durable store | no | git status A |
| `intergrax/runtime/execution/continuation/durable_serialized_seal_store.py` | durable store | no | git status A |
| `intergrax/runtime/execution/continuation/durable_state_file.py` | durable store | no | git status M |
| `intergrax/runtime/execution/continuation/persistence.py` | durable store | no | git status M |
| `intergrax/runtime/execution/decision_checkpoint_persistence.py` | durable store | no | git status M |
| `intergrax/runtime/execution/delegated_execution/correlation_persistence.py` | durable store | no | git status M |
| `intergrax/runtime/execution/delegated_execution/correlation_query_persistence.py` | durable store | no | git status M |
| `intergrax/runtime/execution/delegated_execution/durable_control_service.py` | durable store | no | git status M |
| `intergrax/runtime/execution/execution_terminal/persistence.py` | durable store | no | git status M |
| `intergrax/runtime/execution/in_memory_decision_checkpoint_persistence.py` | durable store | no | git status M |
| `intergrax/runtime/execution/lineage/document_store_persistence.py` | durable store | no | git status M |
| `intergrax/runtime/execution/postgresql_decision_checkpoint_persistence.py` | durable store | no | git status A |
| `intergrax/runtime/execution/sqlite_decision_checkpoint_persistence.py` | durable store | no | git status M |
| `intergrax/runtime/execution/suspended_operation/document_store_suspended_operation_store.py` | durable store | no | git status M |
| `intergrax/runtime/execution/trace_persistence_models_bridge.py` | durable store | no | git status M |
| `intergrax/runtime/execution/worker_configured_capability_execution_adapter.py` | worker | no | git status A |
| `intergrax/runtime/execution/worker_host_task_execution_composition.py` | worker | no | git status M |
| `intergrax/runtime/execution/worker_qualified_capability_execution_adapter.py` | worker | no | git status M |
| `intergrax/runtime/execution/worker_qualified_capability_execution_async_adapter.py` | worker | no | git status M |
| `intergrax/runtime/external_operations/execution_recovery_external_operation_worker_revocation.py` | worker | no | git status A |
| `intergrax/runtime/external_operations/execution_recovery_worker_execution_revocation_supervision.py` | worker | no | git status A |
| `intergrax/runtime/external_operations/external_operation_state_store.py` | durable store | no | git status M |
| `intergrax/runtime/external_operations/sqlite_tool_life_durable_stores.py` | durable store | no | git status A |
| `intergrax/runtime/external_operations/tool_life_durable_single_host_composition.py` | durable store | no | git status A |
| `intergrax/runtime/external_operations/worker_execution_certified_owner_loss.py` | worker | no | git status A |
| `intergrax/runtime/external_operations/worker_execution_commit_authority_loss.py` | worker | no | git status A |
| `intergrax/runtime/external_operations/worker_execution_ownership_revocation.py` | worker | no | git status A |
| `intergrax/runtime/external_operations/worker_execution_ownership_revocation_trust.py` | worker | no | git status A |
| `intergrax/runtime/governance/governance_evidence_persistence.py` | durable store | no | git status M |
| `intergrax/runtime/governance/sqlite_execution_metrics_store.py` | durable store | no | git status A |
| `intergrax/runtime/governance/sqlite_stage_approval_store.py` | durable store | no | git status A |
| `intergrax/runtime/human/persistence_contract.py` | durable store | no | git status M |
| `intergrax/runtime/human/persistence_errors.py` | durable store | no | git status M |
| `intergrax/runtime/human/persistence_validation.py` | durable store | no | git status A |
| `intergrax/runtime/human/store.py` | durable store | no | git status M |
| `intergrax/runtime/long_running/persistence_contract.py` | durable store | no | git status M |
| `intergrax/runtime/long_running/postgresql_task_checkpoint_store.py` | durable store | no | git status A |
| `intergrax/runtime/long_running/scheduled_resume.py` | scheduler | no | git status M |
| `intergrax/runtime/long_running/scheduled_resume_metadata.py` | scheduler | no | git status A |
| `intergrax/runtime/long_running/scheduler.py` | scheduler | no | git status M |
| `intergrax/runtime/long_running/scheduler_claim.py` | scheduler | no | git status M |
| `intergrax/runtime/long_running/store.py` | durable store | no | git status M |
| `intergrax/runtime/long_running/uncertain_store_support.py` | durable store | no | git status A |
| `intergrax/runtime/nexus/artifacts/in_memory_artifact_store.py` | durable store | no | git status M |
| `intergrax/runtime/nexus/artifacts/sqlite_artifact_store.py` | durable store | no | git status A |
| `intergrax/runtime/nexus/artifacts/store_base.py` | durable store | no | git status M |
| `intergrax/runtime/nexus/session/document_store_session_storage.py` | durable store | no | git status M |
| `intergrax/runtime/nexus/session/sqlite_session_storage.py` | durable store | no | git status M |
| `intergrax/runtime/nexus/tracing/in_memory_trace_store.py` | durable store | no | git status M |
| `intergrax/runtime/nexus/tracing/persistence_models.py` | durable store | no | git status M |
| `intergrax/runtime/nexus/tracing/runtime/persist_and_build_answer_summary.py` | durable store | no | git status M |
| `intergrax/runtime/nexus/tracing/sqlite_run_trace_store.py` | durable store | no | git status M |
| `intergrax/runtime/observability/journal_export.py` | durable store | no | git status M |
| `intergrax/runtime/persistence/postgresql_opens.py` | durable store | no | git status A |
| `intergrax/runtime/persistence/sqlite_composition.py` | durable store | no | git status M |
| `intergrax/runtime/persistence/sqlite_opens.py` | durable store | no | git status M |
| `intergrax/runtime/replay/sqlite_replay_store.py` | durable store | no | git status A |
| `intergrax/runtime/resilience/decision_durable_recovery_handoff.py` | durable store | no | git status M |
| `intergrax/runtime/security/defense_plugin.py` | plugin/extension | no | git status M |
| `intergrax/runtime/security/defense_plugin_loader.py` | plugin/extension | no | git status M |
| `intergrax/runtime/task/nexus_worker_execution.py` | worker | no | git status M |
| `intergrax/runtime/task/worker_bootstrap.py` | worker | no | git status M |
| `intergrax/runtime/task_memory/sqlite_row_legacy.py` | durable store | no | git status A |
| `intergrax/runtime/task_memory/store.py` | durable store | no | git status M |
| `intergrax/runtime/task_memory/stores/sqlite_task_memory_store.py` | durable store | no | git status M |
| `intergrax/runtime/tools/in_memory_idempotency_store.py` | durable store | no | git status M |
| `intergrax/runtime/tools/ledger_claim_heartbeat.py` | durable store | no | git status A |
| `intergrax/runtime/tools/sqlite_idempotency_store.py` | durable store | no | git status M |
| `intergrax/runtime/vendor_knowledge/sync_worker.py` | worker | no | git status M |
| `intergrax/skills/contracts/skill_profile.py` | skill/skill-factory | no | git status M |
| `intergrax/skills/dynamic_acquisition.py` | skill/skill-factory | no | git status M |
| `intergrax/skills/execution_binding.py` | skill/skill-factory | no | git status M |
| `intergrax/skills/execution_pinning_durability.py` | durable store/skill/skill-factory | no | git status A |
| `intergrax/skills/execution_pinning_persistence.py` | durable store/skill/skill-factory | no | git status A |
| `intergrax/skills/handoff_operation_store.py` | durable store/skill/skill-factory | no | git status A |
| `intergrax/skills/host_lifecycle.py` | skill/skill-factory | no | git status M |
| `intergrax/skills/instruction_policy_pins.py` | skill/skill-factory | no | git status A |
| `intergrax/skills/integration/contract_resolution.py` | skill/skill-factory | no | git status M |
| `intergrax/skills/registry/bootstrap.py` | skill/skill-factory | no | git status M |
| `intergrax/skills/registry/factory.py` | skill/skill-factory | no | git status M |
| `intergrax/skills/registry/profile.py` | skill/skill-factory | no | git status M |
| `intergrax/skills/registry/runtime.py` | skill/skill-factory | no | git status M |
| `intergrax/skills/registry/tool_requirements.py` | skill/skill-factory | no | git status M |
| `intergrax/skills/resolver.py` | skill/skill-factory | no | git status M |
| `intergrax/skills/skill_execution_pinning_wiring.py` | skill/skill-factory | no | git status A |
| `intergrax/skills/skill_execution_recovery.py` | skill/skill-factory | no | git status A |
| `intergrax/tools/marketplace_configured_capability_binding_provider.py` | plugin/extension | no | git status A |
| `intergrax/tools/marketplace_configured_tool_execution_intent_preparation.py` | plugin/extension | no | git status A |
| `intergrax/tools/marketplace_qualified_capability_binding_provider.py` | plugin/extension | no | git status M |
| `intergrax/tools/marketplace_qualified_capability_execution_composition.py` | plugin/extension | no | git status M |
| `intergrax/tools/marketplace_qualified_capability_execution_handler.py` | plugin/extension | no | git status M |
| `intergrax/tools/marketplace_qualified_capability_qualification_provider.py` | plugin/extension | no | git status M |
| `intergrax/tools/marketplace_qualified_tool_execution_intent_preparation.py` | plugin/extension | no | git status M |
| `intergrax/tools/marketplace_qualified_tool_stage_context_resolver.py` | plugin/extension | no | git status M |
| `intergrax/tools/marketplace_tool_execution_routing.py` | plugin/extension | no | git status A |
| `intergrax/tools/marketplace_tool_operation_selection_core.py` | plugin/extension | no | git status A |
| `intergrax/tools/mcp_result_bounds.py` | MCP ingress | no | git status A |
| `intergrax/tools/providers/vector_store/contracts.py` | durable store | no | git status M |
| `intergrax/tools/providers/vector_store/service.py` | durable store | no | git status M |
| `intergrax/tools/qualified_marketplace_tool_activation_resolver.py` | plugin/extension | no | git status M |
| `intergrax/tools/qualified_marketplace_tool_execution_intent_repository.py` | plugin/extension | no | git status M |
| `intergrax/tools/qualified_marketplace_tool_operation_selector.py` | plugin/extension | no | git status M |
| `intergrax/utils/sqlite_schema_migration.py` | durable store | no | git status A |
