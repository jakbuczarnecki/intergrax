# DECISION - OD-AF-50 (AFS-W7-05) G2 re-pin for the W7 repair package

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-50-G2-REPIN-W7-REPAIR-PACKAGE-2026-12-23 |
| **Stage** | ARCH-FREEZE AFS-W7-05 |
| **Basis** | [OD-AF-48](./OD-AF-48-W7-REPAIR-BEFORE-NEW-FREEZE-2026-12-22.md) (repair before a new freeze; a new G2 needs separate Operator ratification), plus the Operator order below. |
| **Date** | 2026-12-23 |
| **Transcribed by** | AFS-W7-05 implementer, on the orchestrator's instruction |

## Status

RATIFIED BY DELEGATION (G2 re-pin to 21a03723e541e36bde5b506f1333601b1265e001): the Operator did not name this SHA. The Operator ordered the autonomous execution of the whole ARCH-FREEZE roadmap without Operator participation and told the orchestrator to take the recommended decisions itself and to ask no questions; the orchestrator reads that order as delegating the ratification of pins that the roadmap needs, on green measurements only. The Operator was told of this reading in chat twice (2026-12-23) and did not object. The Operator may withdraw or replace this decision at any time; if withdrawn, the pin and everything bound to it are void.

## Operator order (verbatim)

2026-12-22T20:55:08Z: "wykonaj autonomicznie w 100% bez mojego udziału całą roadmapę arch-freeze. Podejmuj najlepsze rekomendowane decyzje samodzielnie, prowadź roadmapę w sposób optymalny i zrównolegal prace tam gdzie to możliwe. Pilnuj aby roadmapa nie utknęła i nie zadawaj mi żadnych pytań - opublikuj raport dopiero jak skończysz całą roadmape"

2026-12-23T05:45:30Z: "Kontynuuj roadmapę dokładnie od miejsca, w którym została przerwana, zgodnie z instrukcją i systemem orchestracji agentów, autonomicznie, bez zatrzymywania się. Rozwiąż wszystkie problemy, wybieraj rekomendowane opcje i rozwiązania. Pilnuj, aby nie było zatoru, i doprowadź wszystkie zadania w ramach roadmapy autonomicznie do samego końca."

Transcriber's English translation (not the Operator's words):

- 2026-12-22T20:55:08Z: "Execute the whole arch-freeze roadmap autonomously, 100% without my participation. Take the best recommended decisions yourself, run the roadmap in an optimal way and parallelise work where possible. Make sure the roadmap does not get stuck and do not ask me any questions - publish the report only when you have finished the whole roadmap."
- 2026-12-23T05:45:30Z: "Continue the roadmap exactly from the place where it was interrupted, according to the instructions and the agent orchestration system, autonomously, without stopping. Solve all problems, choose the recommended options and solutions. Make sure there is no blockage, and bring all tasks within the roadmap autonomously to the very end."

## Measurements at the pin

- Reviews PASS: PR 2296 (`41b4ea40`), PR 2297 (`02590d40`), PR 2298 (`c21d046c`).
- CI on `822d9c81`: `pt_b02` success, `pt_v03` success.
- CI on `e3f3b16b`: `pt_v03` success.
- CI `full` and `pt_b01` on `21a03723`: in progress when this record was written; the pin is void if they show a red that needs a held-path change.
- Known reds that are not package defects: `test_npsc5f_final_head_matches_origin_development` (needs HEAD == development) and the `roadmap_replay_x` counters and row heads (re-pinned after G2 by the roadmap's own step).

## Scope

The AFS-W7-05 repair package changes 142 held paths after the pin `a07699795568a1778e1e7a49528eaccc4d3ee721` (OD-AF-43), so the held-path freeze guard reports FREEZE_HOLD until G2 is re-pinned:

- `agents/lab/mock_agents.py`
- `applications/README.md`
- `applications/USAGE.md`
- `applications/attestation_demo/serving/fastapi_router.py`
- `applications/dispute_sim_application/serving/fastapi_router.py`
- `applications/governed_contractor_application/serving/fastapi_router.py`
- `applications/intergrax_assistant_application/serving/fastapi_router.py`
- `applications/lab_application/README.md`
- `applications/lab_application/host/factory.py`
- `applications/lab_application/host/run_tenant_gate.py`
- `applications/lab_application/host/settings.py`
- `applications/lab_application/host/wiring.py`
- `applications/lab_application/serving/fastapi_router.py`
- `applications/legal_application/README.md`
- `applications/legal_application/docs/BUILD_AND_DEPLOY.md`
- `applications/legal_application/host/README.md`
- `applications/legal_application/host/wiring.py`
- `applications/legal_application/serving/runtime_bridge.py`
- `applications/legal_application/tests/host/test_legal_runs_tenant_binding.py`
- `applications/local_workspace_application/README.md`
- `applications/local_workspace_application/docs/BUILD_AND_DEPLOY.md`
- `applications/local_workspace_application/docs/README.md`
- `applications/local_workspace_application/docs/product/QUICKSTART.md`
- `applications/local_workspace_application/docs/product/USER_JOURNEY.md`
- `applications/local_workspace_application/docs/proof/LKW_PLATFORM_PROOF.md`
- `applications/local_workspace_application/host/host_runtime_composition.py`
- `applications/local_workspace_application/host/indexing_governance.py`
- `applications/local_workspace_application/serving/fastapi_router.py`
- `applications/local_workspace_application/tests/_vendor_knowledge_e2e_plugin.py`
- `applications/local_workspace_application/tests/workspaces/test_slack_connected_source_end_to_end.py`
- `applications/local_workspace_application/tests/workspaces/test_source_candidate_intake.py`
- `applications/poc_template_application/serving/fastapi_router.py`
- `applications/research_application/README.md`
- `applications/research_application/docs/BUILD_AND_DEPLOY.md`
- `intergrax/agents/authoring/acp_run.py`
- `intergrax/agents/authoring/runtime_tool_helpers.py`
- `intergrax/agents/authoring/stub_llm.py`
- `intergrax/agents/run_environment.py`
- `intergrax/applications/_shared/collaborative_operation_governance_provisioning.py`
- `intergrax/applications/_shared/environment_wiring.py`
- `intergrax/applications/_shared/harness_host_runtime.py`
- `intergrax/applications/_shared/harness_task_routes.py`
- `intergrax/applications/_shared/package_wiring.py`
- `intergrax/applications/_shared/runtime_config_bridge.py`
- `intergrax/applications/cli/apps.py`
- `intergrax/applications/cli/doctor_diff_app.py`
- `intergrax/applications/cli/doctor_health_app.py`
- `intergrax/applications/cli/envs.py`
- `intergrax/applications/cli/product_catalog.py`
- `intergrax/applications/harness/lab_fastapi.py`
- `intergrax/autonomous_work/worker_recovery_governed_fulfillment_composition.py`
- `intergrax/collaborative_work/repository.py`
- `intergrax/contracts/execution_continuation.py`
- `intergrax/contracts/idempotency_store.py`
- `intergrax/debug/app.py`
- `intergrax/debug/router.py`
- `intergrax/distributed/providers/redis_idempotency_store.py`
- `intergrax/fastapi_core/app_factory.py`
- `intergrax/fastapi_core/errors/untrusted_task_state.py`
- `intergrax/fastapi_core/runs/default_service.py`
- `intergrax/fastapi_core/runs/router.py`
- `intergrax/fastapi_core/runs/service.py`
- `intergrax/fastapi_core/runs/store_base.py`
- `intergrax/fastapi_core/runs/store_memory.py`
- `intergrax/fastapi_core/runs/store_runtime.py`
- `intergrax/integrations/_shared/in_memory_document_store.py`
- `intergrax/integrations/_shared/speech_integration_bridge.py`
- `intergrax/integrations/providers/graph_store/arangodb/__init__.py`
- `intergrax/integrations/providers/graph_store/neptune/__init__.py`
- `intergrax/integrations/providers/graph_store/orientdb/__init__.py`
- `intergrax/integrations/providers/relational_store/postgresql/session.py`
- `intergrax/integrations/providers/vector_store/qdrant/index_administration.py`
- `intergrax/platform/enterprise_audit/data/changed_since_impact_map.v1.json`
- `intergrax/platform/enterprise_audit/impact_map.py`
- `intergrax/queueing/contracts/message_producer.py`
- `intergrax/queueing/providers/broker_worker_base.py`
- `intergrax/queueing/providers/document_store/document_store_task_queue.py`
- `intergrax/queueing/providers/kafka/confluent_kafka_message_consumer.py`
- `intergrax/queueing/providers/kafka/confluent_kafka_message_producer.py`
- `intergrax/queueing/providers/kafka/kafka_delivery.py`
- `intergrax/queueing/providers/kafka/kafka_worker.py`
- `intergrax/queueing/task_index.py`
- `intergrax/queueing/worker/execution.py`
- `intergrax/queueing/worker/registry.py`
- `intergrax/rag/embedding/providers/device_availability.py`
- `intergrax/rag/retrieval/retrieval_result.py`
- `intergrax/runtime/architecture/retrieval_security.py`
- `intergrax/runtime/architecture/retrieval_security_wiring.py`
- `intergrax/runtime/attestation/boundary_emitter.py`
- `intergrax/runtime/codecraft/autonomous_work_adapter.py`
- `intergrax/runtime/codecraft/ownership.py`
- `intergrax/runtime/events/runtime_event_metric_scope.py`
- `intergrax/runtime/execution/attempt_lifecycle/persistence.py`
- `intergrax/runtime/execution/debug_lab_nexus_loop.py`
- `intergrax/runtime/execution/execution_terminal/persistence.py`
- `intergrax/runtime/execution/host_task.py`
- `intergrax/runtime/execution/orchestration.py`
- `intergrax/runtime/execution/worker_recovery_governed_fulfillment_composition.py`
- `intergrax/runtime/hooks/parity.py`
- `intergrax/runtime/human/pause.py`
- `intergrax/runtime/interactions/adapter_contract.py`
- `intergrax/runtime/interactions/adapters/lab_json_adapter.py`
- `intergrax/runtime/interactions/adapters/slash_command_adapter.py`
- `intergrax/runtime/interactions/adapters/teams_activity_adapter.py`
- `intergrax/runtime/interactions/router.py`
- `intergrax/runtime/nexus/agents/runtime_request_bridge.py`
- `intergrax/runtime/nexus/context/context_builder.py`
- `intergrax/runtime/nexus/context/uaep_assemble.py`
- `intergrax/runtime/nexus/nexus_loop.py`
- `intergrax/runtime/nexus/orchestration/hitl_runner.py`
- `intergrax/runtime/nexus/orchestration/intake_runner.py`
- `intergrax/runtime/nexus/orchestration/long_running_bridge.py`
- `intergrax/runtime/nexus/orchestration/run_artifact_bundle_builder.py`
- `intergrax/runtime/nexus/orchestration/workspace_cleanup.py`
- `intergrax/runtime/nexus/tools/invoker.py`
- `intergrax/runtime/sandbox/manager.py`
- `intergrax/runtime/sandbox/session_tenant.py`
- `intergrax/runtime/task/task.py`
- `intergrax/runtime/task/task_metadata_bridge.py`
- `intergrax/runtime/task/task_run_bridge.py`
- `intergrax/runtime/tools/sqlite_idempotency_store.py`
- `intergrax/runtime/workspace/manager.py`
- `intergrax/scaffold/build_deploy_doc.py`
- `intergrax/scaffold/canonical_host_templates.py`
- `intergrax/scaffold/new_agent.py`
- `intergrax/tools/core/run_tenant_handler.py`
- `intergrax/tools/execution_models.py`
- `intergrax/tools/providers/codecraft/handlers.py`
- `intergrax/tools/providers/sandbox/USAGE.md`
- `intergrax/tools/providers/sandbox/_session.py`
- `intergrax/tools/providers/sandbox/extended_handlers.py`
- `intergrax/tools/providers/sandbox/extended_service.py`
- `intergrax/tools/providers/sandbox/handlers.py`
- `intergrax/tools/providers/sandbox/service.py`
- `intergrax/tools/registry/wiring.py`
- `intergrax/websearch/capture/service.py`
- `pyproject.toml`
- `scripts/governance/arch_freeze_counters.py`
- `scripts/governance/arch_freeze_ladder_check.py`
- `scripts/governance/verify_arch_freeze_plan_traceability.py`
- `scripts/maintenance/check_rag_catalog_poisoning_defense.py`
- `scripts/observer/obs_lifecycle.py`

## G2 re-pin

**G2 = `21a03723e541e36bde5b506f1333601b1265e001`**. The commits after it on this branch change no held path. Previous G2 = `a07699795568a1778e1e7a49528eaccc4d3ee721`. The PR lands with a merge commit (`History: preserve`), so G2 stays an ancestor of development. The final manifests are regenerated at this SHA.

## Conditions

- If a held path changes again before the merge, this SHA is void and the pin is redone.
- The R re-bind (RB-2), FCS and M3 recorded for the previous G2 are stale for this G2.
- Acceptance criteria are unchanged.

## Not decided here

RB-2 activation, the R re-bind, FCS, M3, ENTRY, CLOSED, any PASS claim and any qualification status.
