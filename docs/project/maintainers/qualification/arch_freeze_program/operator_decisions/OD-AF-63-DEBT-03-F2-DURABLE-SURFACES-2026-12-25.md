# DECISION - OD-AF-63 (AFS-W7-05) FRZ-DEBT-03 F2 durable surfaces

**Decided by the delegate, ratified by the Operator on 2026-12-25 (OD-AF-67).** The delegate took this decision first, under OD-AF-61.

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-63-DEBT-03-F2-DURABLE-SURFACES-2026-12-25 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (FRZ-DEBT-03, finding F2) |
| **Basis** | OD-AF-61 (delegation of decisions). |
| **Date** | 2026-12-25 |
| **Transcribed by** | AFS-W7-05-P205 recorder, on the instruction of the delegate. |

## Status

RATIFIED: decided by the delegate, ratified by the Operator on 2026-12-25 (OD-AF-67) ([record](./OD-AF-67-OPERATOR-RATIFICATION-2026-12-25.md)). The delegate took this decision first, under OD-AF-61, on 2026-12-25. Publication of this record is not evidence.

## Option taken

The 65 class D files of the F2 table and the three surfaces restored under OD-AF-62 are durable surfaces. No code is changed for this decision.

## Reason

The same reasoning as OD-AF-60 (kept as durable surfaces rather than removed). Retention is asserted by an ADR, an architecture test, a gate or a deprecation inventory, or the surface is a documented public contract, or it carries behaviour without a proven replacement, or its callers cannot be proven; for the three restored surfaces, removal changed a path-listed or source-frozen file.

## Limits

- No technical criterion, required check, prepush, review, publication, guard or branch protection is bypassed or weakened.
- A security defect or a required test is never downgraded for speed.
- No PASS is stated before its positive run.
- The auditor's verdicts are not overridden.
- A merge that the merge guard reserves to the Operator's own action stays with the guard.
- It ratifies no PASS of FRZ-DEBT-03; the row auditor decides the verdict.

## Delegate's note (not part of the decision)

This record does not change the delivery specification. Its section 1.8a rule 3 still reads "Silence, or a general order to work autonomously, is not a ratification" and still lists the reserved decisions as not delegated.

## Appendix: class D files (65)

```text
applications/dispute_sim_application/manifest.py
applications/local_workspace_application/scripts/run-lkw-windows-interaction-proof.py
applications/local_workspace_application/serving/workspace_routes.py
applications/local_workspace_application/workspaces/connected_source_host_wiring.py
applications/local_workspace_application/workspaces/hybrid_ask_models.py
intergrax/agent_kit/tiers.py
intergrax/agents/agent_runtime_context_materializer.py
intergrax/agents/authoring/decisions.py
intergrax/application_runtime_graph.py
intergrax/applications/_shared/capability_dependency/skill_tool_provider.py
intergrax/applications/_shared/entity_graph_wiring.py
intergrax/applications/_shared/mcp_nexus_server.py
intergrax/applications/_shared/registry_snapshot.py
intergrax/applications/_shared/reliability_runtime_bridge.py
intergrax/applications/_shared/routing_evaluating_adapter.py
intergrax/applications/_shared/run_artifact_bundle_builder.py
intergrax/applications/_shared/wiring.py
intergrax/applications/contracts/application_artifacts.py
intergrax/applications/contracts/execution_mode.py
intergrax/applications/contracts/org_policy.py
intergrax/context/providers/legacy_bridge.py
intergrax/contracts/evaluation_contracts.py
intergrax/contracts/host_orchestration_wiring_capabilities.py
intergrax/contracts/predictive/audit.py
intergrax/contracts/predictive/outcome/evaluation.py
intergrax/core/plugins/selection_ref.py
intergrax/integrations/core/manifest.py
intergrax/integrations/core/plugin.py
intergrax/integrations/providers/document_store/dynamodb/integration.py
intergrax/integrations/providers/document_store/mongodb/integration.py
intergrax/integrations/registry/profile.py
intergrax/legacy/rag_answers/__init__.py
intergrax/llm_adapters/contracts/adapter_response.py
intergrax/llm_adapters/contracts/runtime_lifecycle_binding.py
intergrax/llm_adapters/routing/contracts.py
intergrax/memory/entity_graph_memory.py
intergrax/multimedia/audio_loader.py
intergrax/rag/document_loaders/config/document_loader_config.py
intergrax/rag/document_loaders/parsers/docling_server_parser.py
intergrax/rag/retrieval/retrieval_request.py
intergrax/rag/vectorstore/bootstrap/integration_vectorstore.py
intergrax/runtime/events/runtime_event.py
intergrax/runtime/execution/decision_recovery.py
intergrax/runtime/execution/trace_persistence_models_bridge.py
intergrax/runtime/governance/orchestration_decision_bound_effect_composition.py
intergrax/runtime/human/pause.py
intergrax/runtime/nexus/agents/acp_uaep_shim.py
intergrax/runtime/nexus/artifacts/models.py
intergrax/runtime/nexus/config.py
intergrax/runtime/nexus/context/model_capability.py
intergrax/runtime/nexus/context/uaep_assemble.py
intergrax/runtime/nexus/engine/runtime_context.py
intergrax/runtime/nexus/session/chat_session.py
intergrax/runtime/nexus/session/session_storage.py
intergrax/runtime/nexus/tracing/trace_models.py
intergrax/runtime/replay/models.py
intergrax/runtime/task/task_run_bridge.py
intergrax/skills/registry/profile.py
intergrax/skills/registry/read.py
intergrax/supervisor/supervisor.py
intergrax/supervisor/supervisor_prompts.py
intergrax/supervisor/supervisor_to_state_graph.py
intergrax/tools/registry/profile.py
intergrax/tools/registry/shipped_plugins.py
intergrax/tools/tools_base.py
```

## Appendix: surfaces restored under OD-AF-62 (3)

```text
intergrax/websearch/schemas/search_hit.py
intergrax/runtime/nexus/responses/response_schema.py
intergrax/runtime/nexus/context/metadata_keys.py::PRIOR_AGENT_OUTPUTS_KEY
```
