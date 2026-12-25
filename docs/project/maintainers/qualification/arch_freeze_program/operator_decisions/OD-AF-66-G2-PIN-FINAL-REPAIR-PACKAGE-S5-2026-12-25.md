# DECISION - OD-AF-66 (AFS-W7-05) delegate's G2 pin record, final repair package 2

Made on the package branch afs-final-repair-package-2; not effective on development; superseded by the per-slice provisional pins (OD-AF-70)

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-66-G2-PIN-FINAL-REPAIR-PACKAGE-S5-2026-12-25 |
| **Stage** | ARCH-FREEZE AFS-W7-05 |
| **Basis** | Specification section 1.8a rule 3 and [OD-AF-51](./OD-AF-51-CLOSURE-CONTRACT-CORRECTION-2026-12-23.md) (delegated pin); section 1.8 and [OD-AF-53](./OD-AF-53-G2-CANDIDATE-CHECKPOINT-STAGES-2026-12-23.md) (checkpoint in two stages); section 1.8b, OD-AF-59 (phase 2 candidate). |
| **Date** | 2026-12-25 |
| **Written by** | the pin delegate, goal item AFS-W7-05-P206 |

## Status

G2 = `4b391807e539938e657ce26c9d7db6d03ec3a296` (tree `7052b819ddce9d1550e319d6ee482d984449738d`), called S5 below, **pinned by the delegate under OD-AF-51** (section 1.8a rule 3). Not ratified by the Operator; no Operator statement names this SHA. It takes effect only when the carrying pull request (PR 2317) is merged as a merge commit. It is void if a held path changes before that. This record declares no PASS of G2, of the checkpoint, of any FRZ row or of any qualification status.

The G2 on `development` before this pin is `f8085e40f474460bf00fa8cc0357d539f4cecd53` ([OD-AF-58 record](./OD-AF-58-G2-REPIN-FINAL-REPAIR-PACKAGE-S3-2026-12-25.md)); it is superseded by this pin, not void by defect.

The pin branch brings in the delegate decision records [OD-AF-61](./OD-AF-61-DELEGATION-OF-DECISIONS-2026-12-25.md) to [OD-AF-65](./OD-AF-65-G2-DELTA-COMMIT-GATE-RESIDUE-2026-12-25.md) by two merge commits, documents only. A further commit, `375b991ed8a46f3ab77abe2f69ad7bcc3e07a72b` (below called the re-key commit), changes one key in `arch_freeze_b1_mandatory_dispositions.json`. No held path differs between S5 and the head of the pin change.

## Identities

- Delegate: campaign orchestrator session `local_c1bf33ea-94f4-4b21-8fdb-e94cbb991fd1`, acting through the commissioned pin agent of goal item AFS-W7-05-P206. That agent implemented none of the package and is neither its auditor nor its certifier.
- Implementers of the held changes: goal items AFS-W7-05-P144, P145, P150, P151, P152, P156, P157, P158, P159, P167, P175, P187, P190, P192, P195 and P202 (documents-only units are not listed).
- Auditors: the independent W7 row auditors, preparation reads at G2 `f8085e40`, at `f8aae0177b` and at `14db7353` (evidence branches `afs-w7-rows-wp*-9d91c812`). No row auditor has read the delta from `d78848dbb8` to S5 (the fifth set: FRZ-DEBT-03 F2 and the repairs after it); it is unconfirmed by row auditors at this pin. Verdicts are stated once, at the pinned M3 (section 1.8b).

## Commands

| Command (run by the delegate, checkout of S5 unless the row says otherwise) | Exit | Result |
| --- | --- | --- |
| `uv run --frozen python -m scripts.governance.verify_rw_plan_phase_check3 --pre-g2` | 0 | `PRE_G2_OP_B_SETTLEMENT=PASS`, `PLAN_STRUCTURE=PASS`, `CODE_FIX_OWNERSHIP=39/39`, `NAMED_NEGATIVE_TESTS=39/39`, `RED_FIRST_EVIDENCE=COMPLETE`; the validator states that it performs no independent plan audit |
| `uv run python scripts/governance/arch_freeze_b1_closed_world_inventory.py --strict-certify --output-dir .tmp/proof/final-pkg2/g2-pin/b1-s5b`, at S5 | 1 | **failed, not a pass at S5**: `strict_pass=false`, `strict_fail_reasons=[undisposed_mandatory:1]`, closed-world gates passing; cause key `b1-disposition-line-key-stale` |
| the same command with `--output-dir .tmp/proof/final-pkg2/g2-pin/b1-rekey`, at the re-key commit | 0 | `ok=true`, `strict_pass=true`, `strict_fail_reasons=[]`, `unresolved_mandatory_pairs=0`, `execution_sha` = `375b991ed8a46f3ab77abe2f69ad7bcc3e07a72b`, not S5; summary file (session artifact, not committed) SHA-256 `38346bd0e0aa259d84b0055e13687e79deb17e1d60625364449c32337193573f` |
| `git merge-base --is-ancestor` of `f8085e40f4` and `d977fa844c` against S5 | 0, 0 | previous G2 and pull request base are ancestors |
| `git diff --stat f8085e40f4 S5` over the node ledger, `docs/**/AFS_W3*.md` and `docs/**/*known_red*` | 0 | empty: the landing records and the known-red register are unchanged; later reverts of landed work were not searched for |
| `git diff --name-only f8085e40f4 d977fa844c -- <held set>` | 0 | empty: every held change since the previous G2 comes from pull request 2317 |
| `uv run python scripts/gates/check_not_composed_reachability.py --closed-world` | 0 | on the regenerated manifests |

The stale key: the dynamic import in `intergrax/integrations/_shared/p4/factories.py` moved from line 28 to line 24 in `0e423ed1ea` (AFS-W7-05-P157); the tracked disposition still named line 28. The re-key commit changes that key only, the disposition value is unchanged. The re-key commit differs from S5 only by non-held document paths: the decision register, the records OD-AF-61 to OD-AF-65 and the dispositions file.

## CI runs at S5

Each read by the delegate with `gh run view` or `gh run list` (`headSha` = S5). The delegate started none.

| Run | Event, name | Conclusion |
| --- | --- | --- |
| [51765087959](https://github.com/jakbuczarnecki/intergrax/actions/runs/51765087959) | `workflow_dispatch`, `ci full @ S5` | success: 16 jobs success (all nine `gate-tests` shards, `gate-tests`, governance tier and wiring, `gate-closeout`), 14 skipped, none failed |
| [51764809870](https://github.com/jakbuczarnecki/intergrax/actions/runs/51764809870) | `pull_request`, Regression gate | success |
| 51764809938 | `pull_request`, boundary-gates | success |
| 51764809832 | `pull_request`, Enterprise audit (ENT-AUDIT-X) | success |
| 51764809852 | `pull_request`, enterprise-debt-register | success |
| 51764809797 | `pull_request`, RAG guard | success |
| 51764809787 | `pull_request`, LLM adapters guard | success |
| 51764809943 | `pull_request`, held-path-freeze | **failure** |
| 51764809937 | `pull_request`, arch-freeze-manifest-drift | **failure** |

The two failures are not passes. Both compare the tree with the G2 named at the head, which is the previous one until this pin change; both checks are run on the pin change (below) and by the pull request after the push.

`governance-fast` did not run at S5. The dispatch does not admit that job; on the pull request `governance-changes` succeeded and `governance-fast` was skipped, because the pull request changes no path under `scripts/governance/`, `scripts/hooks/` or `tests/unit/governance/`. `ci-smoke` passed.

## Checkpoint (section 1.8, OD-AF-53)

Candidate stage, by OD-AF-53 decision point 6: it rests on item (2) at S5 alone, run 51765087959 (`ci full`), with `pull_request` run 51764809870 as the CI head run. No result is claimed for item (1). The development stage is owed after the merge: the `push` run on `development` executes `governance-fast`. No checkpoint PASS is claimed.

## AFS-G2-01 conditions at S5

| Condition | State at S5 |
| --- | --- |
| Pre-G2 phase check | exit 0, re-run at S5 |
| SCOPE predecessors, W3 landed, W3G merged, S1.6 dispositions, absorbed scope | carried over: the landing records are unchanged since the previous G2 (command table) |
| Closed-world `strict-certify` | failed at S5 on the stale key; `strict_pass=true` at the re-key commit (command table) |
| PT-G01 gates | in the `governance-quality` shard of run 51765087959, success |
| CI head run green except the expected-red set | run 51764809870 success; known-red register unchanged |

## Selective requalification (specification 1.8a rule 2)

The delta changes runtime, memory, RAG, integration, tool, application host and generator code, so input identity does not hold for product-tree evidence. The delegate did not map each earlier pin and evidence item one by one; it treats them as affected (fail closed).

- Repeated: `strict-certify` (at the re-key commit, not a pass at S5); at S5 the pre-G2 phase check, the ancestry and landed-work checks, the final manifests, and the gate tests of `ci full`.
- **Not run at S5, and not carried over:** PT-B01, PT-B02, PT-V03, `tests/qualification/roadmap_replay_x`, `evol_x`, `dist_scale_x`, the EVOL-X B4 preflight file, the EVOL-X and EBH-7 L3 replays, `governance-fast`. No result of an earlier SHA is claimed for S5.
- Carried over as mismatched, not as a pass: EBH-7 B5 executable identity (DF-029) and the F10 normative matrix (DF-044).

## Known and not waived

- `applications/local_workspace_application/tests/host/test_local_workspace_host_smoke.py::test_local_workspace_backend_run` is outside the selection of the `full` profile; locally it was red on a missing local embedding model. No green run of it is claimed.
- A PT-B01 `roadmap_replay_x` node counts production files without a disposition row (72 already at `d78848dbb8`, by the integrator's note); the lane is dispatch-only and not part of the candidate stage.
- The drift review rows of the moved EE-final revalidation pin (OD-AF-62 point (c)) are implementer-authored, not an independent audit.

## Scope: the held delta and what each path repairs

`git diff --name-only f8085e40f474460bf00fa8cc0357d539f4cecd53 S5 -- intergrax agents applications scripts .github pyproject.toml uv.lock` names 320 paths. Each is listed below under exactly one line; a path touched by more than one repair is listed under the earliest. Findings are those of the W7 row auditors (FRZ-DEBT-03 F2 is `DEBT03-UNINVENTORIED-SHIMS`); the delegate takes the repairs as BLOCKER repairs (section 1.8a rule 4). The repairs are **not** re-rated by a row auditor at S5: the rows are not claimed to pass. Formatting and lint hunks forced by the commit gate sit inside mapped files.

Accepted by [OD-AF-65](./OD-AF-65-G2-DELTA-COMMIT-GATE-RESIDUE-2026-12-25.md) (decided by the delegate, ratified by the Operator on 2026-12-25 (OD-AF-67)):

- the 11 paths under the commit-gate residue line below, which repair no named finding;
- three hunks of `86fa92ccf7` inside otherwise mapped paths, which repair no named finding: the lazy export `BingSearchProvider` in `search_provider/bing/__init__.py` returns the imported `_BingSearchProvider` instead of an undefined name (behaviour fix); the same correction for `GoogleCSESearchProvider` in `search_provider/google_cse/__init__.py`; the dead import of `IntegrationContractFactory` in `integrations/registry/contract_spec.py` is dropped.

The surfaces withdrawn from removal by OD-AF-62 and the durable surfaces of OD-AF-63 remain in the tree.

### FRZ-CFG-01/02 K-CFG-WEBSEARCH-DEFAULT (2)

- `intergrax/websearch/integration/langgraph_nodes.py`
- `intergrax/websearch/pipeline/search_and_read.py`

### FRZ-CTR-01 A2 redrive table in contracts (6)

- `intergrax/contracts/external_operation_redrive_effect_binding.py`
- `intergrax/runtime/external_operations/redrive_external_operation_authority.py`
- `intergrax/runtime/external_operations/redrive_trusted_effect_bindings.py`
- `intergrax/runtime/external_operations/sanctioned_physical_redrive_dispatch_admission.py`
- `intergrax/runtime/external_operations/tool_external_operation_redrive_binding.py`
- `scripts/qualification/typ_ratchet_baseline.v1.json`

### FRZ-CTR-01/02, FRZ-RPL-04 log search contract (4)

- `intergrax/integrations/providers/observability_backend/_log_search_wire.py`
- `intergrax/integrations/providers/observability_backend/elasticsearch/USAGE.md`
- `intergrax/integrations/providers/observability_backend/opensearch/USAGE.md`
- `intergrax/tools/providers/observability/service.py`

### FRZ-CTR-02/06 A1 web search binds concrete providers (3)

- `intergrax/integrations/contracts/search_provider.py`
- `intergrax/integrations/registry/web_search_resolution.py`
- `intergrax/websearch/service/websearch_executor.py`

### FRZ-CTR-02/06 A3 loaders import Docling provider (12)

- `applications/lab_application/serving/fastapi_router.py`
- `intergrax/integrations/contracts/document_parser_settings.py`
- `intergrax/integrations/providers/document_parser/docling/adapter.py`
- `intergrax/integrations/providers/document_parser/docling/config.py`
- `intergrax/integrations/providers/document_parser/docling/opens.py`
- `intergrax/integrations/registry/document_parser_settings_resolution.py`
- `intergrax/rag/document_loaders/config/document_loader_config.py`
- `intergrax/rag/document_loaders/handlers/doc_smart_document_handler.py`
- `intergrax/rag/document_loaders/handlers/excel_smart_document_handler.py`
- `intergrax/rag/document_loaders/handlers/html_document_handler.py`
- `intergrax/rag/document_loaders/handlers/pdf_smart_document_handler.py`
- `intergrax/rag/document_loaders/parsers/docling_converter_factory.py`

### FRZ-CTR-02/06 A4 KV durability names a backend (2)

- `intergrax/distributed/contracts/kv_store.py`
- `intergrax/distributed/providers/redis_kv_store.py`

### FRZ-CTR-02/06 A5 capacity runtime names backends (7)

- `intergrax/applications/_shared/production_capacity_control_plane_policy_wiring.py`
- `intergrax/applications/_shared/production_capacity_wiring.py`
- `intergrax/applications/_shared/scaling_wiring.py`
- `intergrax/runtime/capacity/control_plane_governance.py`
- `intergrax/runtime/capacity/governed_capacity_mutation.py`
- `intergrax/runtime/capacity/production_adapters.py`
- `intergrax/runtime/capacity/queue_depth.py`

### FRZ-CTR-02/06 A5 scaling contract names backends (4)

- `intergrax/contracts/scaling_policy.py`
- `intergrax/runtime/capacity/collector.py`
- `intergrax/runtime/capacity/provisioner.py`
- `intergrax/runtime/capacity/scheduler.py`

### FRZ-CTR-02/06 A6 metrics port promql (43)

- `intergrax/integrations/_shared/p2/clients.py`
- `intergrax/integrations/_shared/p2/factories.py`
- `intergrax/integrations/_shared/p3/clients.py`
- `intergrax/integrations/_shared/p3/factories.py`
- `intergrax/integrations/_shared/p4/factories.py`
- `intergrax/integrations/_shared/p5/clients.py`
- `intergrax/integrations/_shared/p5/factories.py`
- `intergrax/integrations/_shared/p6/factories.py`
- `intergrax/integrations/_shared/runtime_cutover_templates.py`
- `intergrax/integrations/contracts/observability_backend.py`
- `intergrax/integrations/providers/observability_backend/_catalog_client.py`
- `intergrax/integrations/providers/observability_backend/arize/integration.py`
- `intergrax/integrations/providers/observability_backend/braintrust/client.py`
- `intergrax/integrations/providers/observability_backend/braintrust/integration.py`
- `intergrax/integrations/providers/observability_backend/clickhouse/integration.py`
- `intergrax/integrations/providers/observability_backend/datadog/integration.py`
- `intergrax/integrations/providers/observability_backend/elasticsearch/client.py`
- `intergrax/integrations/providers/observability_backend/elasticsearch/config.py`
- `intergrax/integrations/providers/observability_backend/elasticsearch/integration.py`
- `intergrax/integrations/providers/observability_backend/grafana/integration.py`
- `intergrax/integrations/providers/observability_backend/helicone/integration.py`
- `intergrax/integrations/providers/observability_backend/honeycomb/integration.py`
- `intergrax/integrations/providers/observability_backend/influxdb/integration.py`
- `intergrax/integrations/providers/observability_backend/langfuse/integration.py`
- `intergrax/integrations/providers/observability_backend/langsmith/client.py`
- `intergrax/integrations/providers/observability_backend/langsmith/integration.py`
- `intergrax/integrations/providers/observability_backend/loki/integration.py`
- `intergrax/integrations/providers/observability_backend/mlflow/integration.py`
- `intergrax/integrations/providers/observability_backend/newrelic/integration.py`
- `intergrax/integrations/providers/observability_backend/opensearch/client.py`
- `intergrax/integrations/providers/observability_backend/opensearch/integration.py`
- `intergrax/integrations/providers/observability_backend/opentelemetry_collector/integration.py`
- `intergrax/integrations/providers/observability_backend/otel/integration.py`
- `intergrax/integrations/providers/observability_backend/phoenix/integration.py`
- `intergrax/integrations/providers/observability_backend/posthog/integration.py`
- `intergrax/integrations/providers/observability_backend/prometheus/client.py`
- `intergrax/integrations/providers/observability_backend/prometheus/integration.py`
- `intergrax/integrations/providers/observability_backend/sentry/integration.py`
- `intergrax/integrations/providers/observability_backend/signoz/integration.py`
- `intergrax/integrations/providers/observability_backend/splunk/integration.py`
- `intergrax/integrations/providers/observability_backend/tempo/integration.py`
- `intergrax/integrations/providers/observability_backend/wandb/integration.py`
- `scripts/docs/generate_integration_usage_docs.py`

### FRZ-CTR-02/06 A6 metrics tools say PromQL (3)

- `intergrax/tools/providers/observability/USAGE.md`
- `intergrax/tools/providers/observability/bundle.py`
- `intergrax/tools/providers/observability/contracts.py`

### FRZ-DEBT-03 F2: commit-gate residue accepted by OD-AF-65 (11)

- `intergrax/integrations/_shared/p7/factories.py`
- `intergrax/integrations/_shared/p8/clients.py`
- `intergrax/integrations/_shared/rest_search.py`
- `intergrax/integrations/providers/search_provider/bing/web_client.py`
- `intergrax/integrations/providers/search_provider/google_cse/web_client.py`
- `intergrax/integrations/providers/search_provider/google_places/opens.py`
- `intergrax/integrations/providers/search_provider/google_places/web_client.py`
- `intergrax/integrations/providers/search_provider/reddit/opens.py`
- `intergrax/integrations/providers/search_provider/reddit/web_client.py`
- `intergrax/websearch/providers/base.py`
- `intergrax/websearch/schemas/web_document.py`

### FRZ-DEBT-03 F2: module applications._shared.conformance (1)

- `intergrax/applications/_shared/conformance.py`

### FRZ-DEBT-03 F2: module applications._shared.context_engine_resolver (1)

- `intergrax/applications/_shared/context_engine_resolver.py`

### FRZ-DEBT-03 F2: module applications._shared.graph_spec_to_plan (4)

- `applications/local_workspace_application/tests/host/test_local_workspace_environment_profile.py`
- `intergrax/applications/_shared/graph_spec_to_plan.py`
- `scripts/maintenance/check_delegation_budget_enforcement.py`
- `scripts/maintenance/check_evaluator_loop_graph_template.py`

### FRZ-DEBT-03 F2: module applications.contracts.intent_route (2)

- `intergrax/applications/contracts/environment_profile/sub_profiles.py`
- `intergrax/applications/contracts/intent_route.py`

### FRZ-DEBT-03 F2: module codecraft.profile (10)

- `intergrax/applications/_shared/codecraft_wiring.py`
- `intergrax/codecraft/__init__.py`
- `intergrax/codecraft/profile.py`
- `intergrax/codecraft/static_gate.py`
- `intergrax/codecraft/test_runner.py`
- `intergrax/runtime/codecraft/adaptive_trigger.py`
- `intergrax/runtime/codecraft/orchestrator.py`
- `intergrax/runtime/codecraft/ownership.py`
- `intergrax/runtime/codecraft/sandbox_resolver.py`
- `intergrax/runtime/codecraft/substrate.py`

### FRZ-DEBT-03 F2: module debug.interaction_service (4)

- `intergrax/debug/app.py`
- `intergrax/debug/interaction_service.py`
- `intergrax/debug/router.py`
- `intergrax/lab/organization_worker.py`

### FRZ-DEBT-03 F2: module integrations.core.binding (11)

- `applications/dispute_sim_application/host/environment_profile.py`
- `applications/governed_contractor_application/host/environment_profile.py`
- `applications/local_workspace_application/host/environment_profile.py`
- `applications/local_workspace_application/tests/host/test_message_bus_tool_wiring.py`
- `intergrax/applications/_shared/host_queue_execution_wiring.py`
- `intergrax/integrations/core/__init__.py`
- `intergrax/integrations/core/binding.py`
- `intergrax/integrations/core/slug.py`
- `intergrax/integrations/registry/factory.py`
- `intergrax/speech_adapters/registry/profile.py`
- `intergrax/speech_adapters/registry/resolver.py`

### FRZ-DEBT-03 F2: module integrations.core.defaults (3)

- `intergrax/integrations/core/defaults.py`
- `intergrax/integrations/registry/__init__.py`
- `intergrax/integrations/registry/slugs.py`

### FRZ-DEBT-03 F2: module integrations.registry.catalog_manifests (9)

- `applications/TIER3_READINESS.md`
- `applications/governed_contractor_application/host/collaborative_work_integration_profile.py`
- `applications/legal_application/tests/host/test_legal_retention_composition.py`
- `applications/local_workspace_application/host/message_bus_wiring.py`
- `applications/local_workspace_application/tests/host/test_message_bus_wiring.py`
- `intergrax/integrations/providers/relational_store/sqlite/plugin.py`
- `intergrax/integrations/providers/relational_store/sqlite/register.py`
- `intergrax/integrations/registry/catalog_manifests.py`
- `intergrax/integrations/registry/presets.py`

### FRZ-DEBT-03 F2: module integrations.registry.runtime_binding (2)

- `intergrax/integrations/registry/contract_spec.py`
- `intergrax/integrations/registry/runtime_binding.py`

### FRZ-DEBT-03 F2: module memory.user_profile_store (14)

- `intergrax/applications/_shared/memory_provider_admission.py`
- `intergrax/applications/_shared/memory_vector_wiring.py`
- `intergrax/applications/_shared/memory_wiring.py`
- `intergrax/memory/provider_qualification/bindings.py`
- `intergrax/memory/provider_qualification/checks/user_profile_store.py`
- `intergrax/memory/provider_qualification/durable_user_profile.py`
- `intergrax/memory/provider_qualification/runner.py`
- `intergrax/memory/resolver/resolver.py`
- `intergrax/memory/stores/document_store_user_profile_store.py`
- `intergrax/memory/stores/in_memory_user_profile_store.py`
- `intergrax/memory/stores/sqlite_user_profile_store.py`
- `intergrax/memory/user_profile_manager.py`
- `intergrax/memory/user_profile_store.py`
- `intergrax/runtime/persistence/sqlite_composition.py`

### FRZ-DEBT-03 F2: module rag.embedding.registry.execution_config (3)

- `intergrax/rag/embedding/bootstrap/default_embedding_engine.py`
- `intergrax/rag/embedding/registry/execution_config.py`
- `intergrax/rag/embedding/runtime/resolver.py`

### FRZ-DEBT-03 F2: module rag.retrievers.engine.retriever_execution (4)

- `intergrax/rag/retrievers/engine/retriever_engine.py`
- `intergrax/rag/retrievers/engine/retriever_execution.py`
- `intergrax/rag/retrievers/pipeline/retriever_pipeline.py`
- `intergrax/rag/retrievers/retriever_manager.py`

### FRZ-DEBT-03 F2: module rag.vectorstore.providers.chroma_vector_store (1)

- `intergrax/rag/vectorstore/providers/chroma_vector_store.py`

### FRZ-DEBT-03 F2: module rag.vectorstore.providers.inmemory_vectorstore (2)

- `intergrax/rag/vectorstore/providers/inmemory_vectorstore.py`
- `scripts/ci/check_langchain_free_core_install.py`

### FRZ-DEBT-03 F2: module rag.vectorstore.providers.pinecone_vector_store (2)

- `intergrax/integrations/providers/vector_store/pinecone/config.py`
- `intergrax/rag/vectorstore/providers/pinecone_vector_store.py`

### FRZ-DEBT-03 F2: module rag.vectorstore.providers.qdrant_vector_store (1)

- `intergrax/rag/vectorstore/providers/qdrant_vector_store.py`

### FRZ-DEBT-03 F2: module runtime.architecture.context_engineering (4)

- `intergrax/runtime/architecture/__init__.py`
- `intergrax/runtime/architecture/context_engineering.py`
- `intergrax/runtime/architecture/context_regression_benchmark.py`
- `scripts/docs/redistribute_architecture_canon.py`

### FRZ-DEBT-03 F2: module runtime.context_lifecycle.message_sequence_execution_port (4)

- `intergrax/context/assembly_runtime.py`
- `intergrax/runtime/context_lifecycle/message_sequence_execution_port.py`
- `intergrax/runtime/nexus/context/ucl_orchestration.py`
- `scripts/maintenance/check_ce_canonical_semantic_handles.py`

### FRZ-DEBT-03 F2: module runtime.diagnostics.functional_diagnostic_identity (8)

- `intergrax/core/qualification/functional_diagnostic_expectation.py`
- `intergrax/runtime/diagnostics/functional_diagnostic_analyzer.py`
- `intergrax/runtime/diagnostics/functional_diagnostic_identity.py`
- `intergrax/runtime/diagnostics/functional_diagnostic_specification.py`
- `intergrax/runtime/diagnostics/specifications/c1_rag_functional_diagnostic_specification.py`
- `intergrax/runtime/diagnostics/specifications/q2_tool_selection_functional_diagnostic_specification.py`
- `intergrax/runtime/diagnostics/specifications/q3_web_search_functional_diagnostic_specification.py`
- `intergrax/runtime/diagnostics/specifications/q4_model_routing_functional_diagnostic_specification.py`

### FRZ-DEBT-03 F2: module runtime.events.phase_coverage (4)

- `intergrax/runtime/events/event_catalog.py`
- `intergrax/runtime/events/phase_coverage.py`
- `intergrax/runtime/events/schema_guard.py`
- `intergrax/runtime/events/trace_bridge.py`

### FRZ-DEBT-03 F2: module runtime.modality.modality_profile (13)

- `applications/lab_application/host/tool_wiring.py`
- `applications/legal_application/host/tool_wiring.py`
- `applications/legal_application/host/wiring.py`
- `intergrax/agents/reference_harness.py`
- `intergrax/applications/_shared/modality_wiring.py`
- `intergrax/runtime/execution/host_runtime_config.py`
- `intergrax/runtime/execution/lab_reference_agent_runtime.py`
- `intergrax/runtime/modality/__init__.py`
- `intergrax/runtime/modality/modality_profile.py`
- `intergrax/runtime/nexus/config_sections.py`
- `intergrax/runtime/nexus/tools/tool_access_policy.py`
- `intergrax/tools/providers/vision/inference_support.py`
- `scripts/maintenance/check_modality_product_worker_pool.py`

### FRZ-DEBT-03 F2: module runtime.nexus.agents.runtime_tool_helpers (1)

- `intergrax/runtime/nexus/agents/runtime_tool_helpers.py`

### FRZ-DEBT-03 F2: module runtime.nexus.responses.response_schema (24)

- `applications/legal_application/serving/schemas.py`
- `applications/legal_application/tests/serving/test_legal_data_compliance_api.py`
- `applications/legal_application/tests/serving/test_legal_fastapi_chat.py`
- `applications/legal_application/tests/serving/test_legal_runtime_bridge.py`
- `applications/legal_application/tests/serving/test_legal_serving_identity.py`
- `applications/local_workspace_application/docs/ASK_WORKSPACE_DISCOVERY.md`
- `intergrax/runtime/execution/agent_runtime_context_materializer.py`
- `intergrax/runtime/execution/agentic.py`
- `intergrax/runtime/nexus/agents/acp_uaep_shim.py`
- `intergrax/runtime/nexus/agents/agent_engine.py`
- `intergrax/runtime/nexus/agents/catalog_declarative_invoker.py`
- `intergrax/runtime/nexus/agents/runtime_answer_mapping.py`
- `intergrax/runtime/nexus/agents/runtime_request_bridge.py`
- `intergrax/runtime/nexus/agents/uaep_step_bridge.py`
- `intergrax/runtime/nexus/context/context_builder.py`
- `intergrax/runtime/nexus/context/engine_history_layer.py`
- `intergrax/runtime/nexus/context/memory_context_invocation.py`
- `intergrax/runtime/nexus/context/uaep_assemble.py`
- `intergrax/runtime/nexus/delegation/explore_integration.py`
- `intergrax/runtime/nexus/engine/runtime_state.py`
- `intergrax/runtime/nexus/messages/runtime_message_service.py`
- `intergrax/runtime/nexus/run_factory/dry_run_factory.py`
- `intergrax/runtime/nexus/tools/nexus_execution_bound_catalog_tool_invoker.py`
- `intergrax/runtime/nexus/uaep/uaep_executor.py`

### FRZ-DEBT-03 F2: module runtime.nexus.tools.catalog_tool_invocation_port (1)

- `intergrax/runtime/nexus/tools/catalog_tool_invocation_port.py`

### FRZ-DEBT-03 F2: module runtime.nexus.tools.meaningful_side_effect_authorization_port (1)

- `intergrax/runtime/nexus/tools/meaningful_side_effect_authorization_port.py`

### FRZ-DEBT-03 F2: module runtime.observability.functional_validation_evidence (1)

- `intergrax/runtime/observability/functional_validation_evidence.py`

### FRZ-DEBT-03 F2: module runtime.policy.execution_mode_defaults (3)

- `intergrax/applications/_shared/policy_wiring.py`
- `intergrax/applications/_shared/runtime_config_bridge.py`
- `intergrax/runtime/policy/execution_mode_defaults.py`

### FRZ-DEBT-03 F2: module runtime.sandbox.network_egress (4)

- `intergrax/integrations/credentials/scope_validation.py`
- `intergrax/integrations/providers/sandbox_host/e2b/network_policy.py`
- `intergrax/runtime/sandbox/contracts.py`
- `intergrax/runtime/sandbox/network_egress.py`

### FRZ-DEBT-03 F2: module runtime.task.task_metadata_keys (15)

- `applications/local_workspace_application/serving/run_artifact_metadata.py`
- `applications/local_workspace_application/serving/run_metadata.py`
- `applications/local_workspace_application/tests/test_evidence_slice.py`
- `applications/local_workspace_application/tests/test_lkw_evidence_metadata.py`
- `applications/local_workspace_application/tests/test_run_artifact_metadata.py`
- `intergrax/applications/_shared/task_defaults.py`
- `intergrax/runtime/hooks/nexus_lifecycle_hooks.py`
- `intergrax/runtime/human/escalation.py`
- `intergrax/runtime/human/pause.py`
- `intergrax/runtime/long_running/coordinator.py`
- `intergrax/runtime/nexus/context/context_manager.py`
- `intergrax/runtime/nexus/context/shared_task_context.py`
- `intergrax/runtime/nexus/orchestration/task_finisher.py`
- `intergrax/runtime/task/task_metadata_bridge.py`
- `intergrax/runtime/task/task_metadata_keys.py`

### FRZ-DEBT-03 F2: module websearch.providers.bing_provider (3)

- `intergrax/integrations/providers/search_provider/bing/__init__.py`
- `intergrax/integrations/providers/search_provider/bing/adapter.py`
- `intergrax/websearch/providers/bing_provider.py`

### FRZ-DEBT-03 F2: module websearch.providers.google_cse_provider (3)

- `intergrax/integrations/providers/search_provider/google_cse/__init__.py`
- `intergrax/integrations/providers/search_provider/google_cse/adapter.py`
- `intergrax/websearch/providers/google_cse_provider.py`

### FRZ-DEBT-03 F2: module websearch.providers.google_places_provider (1)

- `intergrax/websearch/providers/google_places_provider.py`

### FRZ-DEBT-03 F2: module websearch.providers.reddit_search_provider (1)

- `intergrax/websearch/providers/reddit_search_provider.py`

### FRZ-DEBT-03 F2: name AgentRuntime.execute_next_step (1)

- `intergrax/agents/authoring/step_loop.py`

### FRZ-DEBT-03 F2: name BoundedToolLoopResult/ToolLoopStopReason (1)

- `intergrax/runtime/nexus/tools/tool_loop.py`

### FRZ-DEBT-03 F2: name DURABLE_CONTINUATION_EXPLICIT_STORE_REQUIRED_MSG (1)

- `intergrax/runtime/execution/continuation/durability_policy.py`

### FRZ-DEBT-03 F2: name FanOutExecutorContractError (2)

- `intergrax/agent_distribution/__init__.py`
- `intergrax/agent_distribution/bounded_multi_agent_fanout.py`

### FRZ-DEBT-03 F2: name LiveCapabilityHandlerProtocolV1 (2)

- `intergrax/runtime/vendor_knowledge/__init__.py`
- `intergrax/runtime/vendor_knowledge/live/registration.py`

### FRZ-DEBT-03 F2: name SpeechBackend aliases (1)

- `intergrax/tools/providers/speech/backends.py`

### FRZ-DEBT-03 F2: name ToolWiringOverlay aliases (1)

- `intergrax/tools/invocation_wiring.py`

### FRZ-DEBT-03 F2: name _prune_messages_for_openai (1)

- `intergrax/runtime/nexus/tools/tool_planning_service.py`

### FRZ-DEBT-03 F2: name assert_generate_messages_returns_text (1)

- `intergrax/llm_adapters/_shared/conformance.py`

### FRZ-DEBT-03 F2: name build_contract_registry (2)

- `intergrax/runtime/integrations/__init__.py`
- `intergrax/runtime/integrations/registry_v2.py`

### FRZ-DEBT-03 F2: name build_default_model_inference_registry alias (1)

- `intergrax/model_inference/bootstrap.py`

### FRZ-DEBT-03 F2: name build_research_registry_for_host (1)

- `applications/research_application/host/wiring.py`

### FRZ-DEBT-03 F2: name connected_source_ids draft aliases (3)

- `applications/local_workspace_application/workspaces/connected_source_ids.py`
- `applications/local_workspace_application/workspaces/repository.py`
- `applications/local_workspace_application/workspaces/sync_service.py`

### FRZ-DEBT-03 F2: name context_assembly CONTEXT_*_KEY constants (1)

- `intergrax/contracts/context_assembly.py`

### FRZ-DEBT-03 F2: name create_default_reranker_registry_only (2)

- `intergrax/rag/rerankers/bootstrap/reranker_bootstrap.py`
- `intergrax/rag/retrieval/resolve.py`

### FRZ-DEBT-03 F2: name hard_marketplace_tenant_isolation (2)

- `intergrax/marketplace/__init__.py`
- `intergrax/marketplace/visibility.py`

### FRZ-DEBT-03 F2: name llm_tool_call_from_openai_shape (1)

- `intergrax/llm_adapters/_shared/openai_tool_call_interop.py`

### FRZ-DEBT-03 F2: name metadata_keys *_KEY constants (1)

- `intergrax/runtime/nexus/context/metadata_keys.py`

### FRZ-DEBT-03 F2: name re-export CapabilityCatalogFederationCompleteness (7)

- `intergrax/capability_catalog/__init__.py`
- `intergrax/capability_catalog/federation.py`
- `intergrax/capability_catalog/snapshot.py`
- `intergrax/capability_catalog/snapshot_cache.py`
- `intergrax/marketplace/acquisition/service.py`
- `intergrax/marketplace/observed_pipeline.py`
- `intergrax/marketplace/service.py`

### FRZ-DEBT-03 F2: name re-export InteractionIntakeResponse (1)

- `intergrax/debug/models.py`

### FRZ-DEBT-03 F2: name re-export hosting.engine.ports (3)

- `intergrax/hosting/engine/engine.py`
- `intergrax/hosting/engine/health.py`
- `intergrax/hosting/engine/ports.py`

### FRZ-DEBT-03 F2: name re-export remote_serving vision adapters (1)

- `intergrax/model_inference/adapters/remote_serving.py`

### FRZ-DEBT-03 F2: name scaffold/new_application wrappers (1)

- `intergrax/scaffold/new_application.py`

### FRZ-DEBT-03 F2: name sqlite_bundle_for_profile (1)

- `intergrax/runtime/persistence/integration_profile_wiring.py`

### FRZ-DEBT-03 F2: name try_build_runtime_from_legacy_handles (1)

- `intergrax/runtime/nexus/context/legacy_assembly_runtime_bridge.py`

### FRZ-DEBT-03 F2: name workspace_routes._map_search_hits (2)

- `applications/local_workspace_application/serving/workspace_routes.py`
- `applications/local_workspace_application/tests/workspaces/test_managed_workspace_hardening.py`

### FRZ-DOC-01/03 symbol index generator (1)

- `scripts/docs/generate_symbol_index.py`

### FRZ-FRZ-08 composition-manifest-false-not-composed-mark (1)

- `scripts/maintenance/check_arch_freeze_manifest_drift.py`

### FRZ-FRZ-08 composition-question-hitl-store-answer-false (13)

- `applications/dispute_sim_application/host/factory.py`
- `applications/dispute_sim_application/tests/host/test_dispute_sim_host_smoke.py`
- `applications/governed_contractor_application/host/factory.py`
- `applications/lab_application/host/factory.py`
- `applications/lab_application/tests/host/test_lab_host_smoke.py`
- `applications/legal_application/host/factory.py`
- `applications/legal_application/tests/host/test_legal_host_app.py`
- `applications/local_workspace_application/host/host_runtime_composition.py`
- `applications/local_workspace_application/tests/host/test_lkw_publication_authority_wiring.py`
- `applications/local_workspace_application/tests/host/test_local_workspace_tool_wiring.py`
- `applications/research_application/host/factory.py`
- `applications/research_application/tests/host/test_research_host_smoke.py`
- `intergrax/scaffold/new_application_product.py`

### contract census red of ci full @ 0b69f4b8 (9c4870f6, F2 repair red) (1)

- `intergrax/runtime/notifications/deliveries/delivery_ledger.py`

## Checks at the head of the pin change

Run by the delegate on the committed pin change before this output was added to the record. The amendment changes this record only.

```text
$ uv run --frozen python -m scripts.governance.verify_held_path_freeze --repo-root . --head HEAD
FREEZE_HOLD: 0 held path(s) changed since 4b391807e539938e657ce26c9d7db6d03ec3a296, 0 without a valid exception
exit 0

$ uv run python scripts/maintenance/check_arch_freeze_manifest_drift.py check --root .
OK: the final manifests of G2 4b391807e539938e657ce26c9d7db6d03ec3a296 match the HEAD tree
exit 0
```

## Not covered

- The fifth set is unconfirmed by row auditors (Identities).
- The items of "Known and not waived".
- The R re-bind (RB-2 activation), FCS and M3 recorded for earlier G2 values are stale for this G2; test-side pins that name the previous G2 are not moved by this change.

## Not decided here

- OD-AF-12 (RB-2 activation), the R re-bind, FCS, M3, ENTRY, CLOSED, any PASS claim and any qualification status.
