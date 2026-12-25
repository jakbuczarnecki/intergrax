# PT-Q02 auditor input package for the final G2 (AFS-W4-01)

**DRAFT — no outcome claimed.** Range inventory only: no finding, no classification of a change, no verdict.

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (read at `origin/development` `1933c8794e`), section AFS-W4-01.

## 1. Identities

| name | value |
| --- | --- |
| audit range base (AFS-W4-01) | `a73d15ab341b30e9748aad03894f6faa75ad4e09` |
| previous audited candidate | `f8085e40f474460bf00fa8cc0357d539f4cecd53` |
| inventory measured at (integration branch `afs-final-repair-package-2`, not the final candidate) | `0acf45a0dd2b5463cde888f00a8f318235df892c` |
| final candidate G2 | open |
| auditor | open (independent of the implementers) |

The existing audit [`PT_Q02_W4_01_AUDIT_a73d15ab3_f8085e40f.md`](../audits/PT_Q02_W4_01_AUDIT_a73d15ab3_f8085e40f.md) is bound to `f8085e40f4` and is an input, not a result for a later SHA.

## 2. Regeneration at the final candidate

Code commits are expected after the measured SHA, so every count below must be re-measured.

```text
git merge-base --is-ancestor a73d15ab341b30e9748aad03894f6faa75ad4e09 <G2>
git rev-list --count a73d15ab341b30e9748aad03894f6faa75ad4e09..<G2>
git diff --no-renames --name-status a73d15ab341b30e9748aad03894f6faa75ad4e09 <G2>
git diff --no-renames --name-status f8085e40f474460bf00fa8cc0357d539f4cecd53 <G2>
git diff --no-renames --name-status 0acf45a0dd2b5463cde888f00a8f318235df892c <G2>    # what this package does not cover
```

## 3. Full range `a73d15ab34..0acf45a0dd`

5427 commits, 8674 paths (renames shown as A plus D).

| area | A | M | D | total |
| --- | --- | --- | --- | --- |
| other | 4543 | 2072 | 58 | 6673 |
| product | 251 | 1481 | 57 | 1789 |
| IIAC (not product) | 199 | 13 | 0 | 212 |

### 3.1 By product area

| area | A | M | D | total |
| --- | --- | --- | --- | --- |
| intergrax/runtime | 87 | 454 | 15 | 556 |
| applications/local_workspace_application | 33 | 165 | 0 | 198 |
| intergrax/integrations | 8 | 179 | 4 | 191 |
| intergrax/applications | 37 | 140 | 9 | 186 |
| intergrax/contracts | 15 | 59 | 1 | 75 |
| applications/governed_contractor_application | 12 | 44 | 0 | 56 |
| intergrax/tools | 3 | 45 | 0 | 48 |
| intergrax/rag | 2 | 31 | 7 | 40 |
| intergrax/llm_adapters | 6 | 33 | 0 | 39 |
| applications/legal_application | 8 | 25 | 0 | 33 |
| intergrax/agents | 0 | 24 | 0 | 24 |
| applications/research_application | 2 | 20 | 0 | 22 |
| intergrax/memory | 7 | 12 | 1 | 20 |
| applications/dispute_sim_application | 1 | 17 | 0 | 18 |
| intergrax/scaffold | 3 | 10 | 3 | 16 |
| intergrax/queueing | 4 | 11 | 0 | 15 |
| intergrax/platform | 0 | 14 | 0 | 14 |
| intergrax/skills | 2 | 12 | 0 | 14 |
| intergrax/context | 0 | 13 | 0 | 13 |
| applications/attestation_demo | 1 | 11 | 0 | 12 |
| applications/lab_application | 1 | 11 | 0 | 12 |
| intergrax/core | 3 | 8 | 0 | 11 |
| intergrax/websearch | 0 | 7 | 4 | 11 |
| intergrax/agent_distribution | 1 | 8 | 0 | 9 |
| intergrax/cli | 0 | 4 | 5 | 9 |
| intergrax/fastapi_core | 2 | 7 | 0 | 9 |
| intergrax/model_inference | 0 | 9 | 0 | 9 |
| agents/external_contractor_adapter | 1 | 6 | 0 | 7 |
| applications/intergrax_assistant_application | 0 | 7 | 0 | 7 |
| applications/poc_template_application | 1 | 6 | 0 | 7 |
| intergrax/distributed | 1 | 5 | 0 | 6 |
| intergrax/marketplace | 0 | 6 | 0 | 6 |
| intergrax/utils | 4 | 2 | 0 | 6 |
| intergrax/debug | 0 | 4 | 1 | 5 |
| intergrax/hosting | 0 | 5 | 0 | 5 |
| intergrax/multimedia | 0 | 4 | 1 | 5 |
| agents/local_search | 0 | 4 | 0 | 4 |
| intergrax/capability_catalog | 0 | 4 | 0 | 4 |
| intergrax/codecraft | 0 | 3 | 1 | 4 |
| intergrax/experiments | 0 | 4 | 0 | 4 |
| intergrax/harness | 0 | 1 | 3 | 4 |
| agents/web_search_qualifier | 0 | 2 | 1 | 3 |
| applications | 0 | 3 | 0 | 3 |
| intergrax/http_auth | 3 | 0 | 0 | 3 |
| intergrax/speech_adapters | 0 | 3 | 0 | 3 |
| agents/dispute_analyst | 0 | 2 | 0 | 2 |
| agents/dispute_intake | 0 | 2 | 0 | 2 |
| agents/dispute_scenario | 0 | 2 | 0 | 2 |
| agents/dispute_strategist | 0 | 2 | 0 | 2 |
| agents/intergrax_assistant | 0 | 2 | 0 | 2 |
| agents/legal | 0 | 2 | 0 | 2 |
| agents/local_indexer | 0 | 2 | 0 | 2 |
| agents/local_synthesizer | 0 | 2 | 0 | 2 |
| agents/model_routing_qualifier | 0 | 2 | 0 | 2 |
| agents/signoff_probe | 0 | 2 | 0 | 2 |
| agents/tool_selection_qualifier | 0 | 2 | 0 | 2 |
| intergrax/autonomous_work | 0 | 1 | 1 | 2 |
| intergrax/background_tasks | 1 | 1 | 0 | 2 |
| intergrax/prompts | 0 | 2 | 0 | 2 |
| intergrax/proof_data | 0 | 2 | 0 | 2 |
| agents | 0 | 1 | 0 | 1 |
| agents/boundary_demo | 0 | 1 | 0 | 1 |
| agents/lab | 0 | 1 | 0 | 1 |
| agents/organization_worker | 0 | 1 | 0 | 1 |
| agents/problem_radar | 0 | 1 | 0 | 1 |
| agents/vendor_discovery | 0 | 1 | 0 | 1 |
| applications/legal_agent | 1 | 0 | 0 | 1 |
| intergrax | 1 | 0 | 0 | 1 |
| intergrax/collaborative_work | 0 | 1 | 0 | 1 |
| intergrax/compat | 0 | 1 | 0 | 1 |
| intergrax/globals | 0 | 1 | 0 | 1 |
| intergrax/lab | 0 | 1 | 0 | 1 |
| intergrax/llm | 0 | 1 | 0 | 1 |

### 3.2 Outside the product areas

| area | A | M | D | total |
| --- | --- | --- | --- | --- |
| docs/project | 2519 | 350 | 1 | 2870 |
| tests/unit | 723 | 994 | 1 | 1718 |
| governance | 586 | 24 | 3 | 613 |
| tests/qualification | 154 | 304 | 0 | 458 |
| prompts | 306 | 0 | 0 | 306 |
| agent-env | 94 | 28 | 11 | 133 |
| tests/integration | 9 | 108 | 0 | 117 |
| testing_support | 16 | 54 | 0 | 70 |
| coordination | 59 | 0 | 0 | 59 |
| .cursor | 22 | 12 | 19 | 53 |
| scripts/governance | 31 | 15 | 5 | 51 |
| scripts/maintenance | 10 | 38 | 0 | 48 |
| platform_proofs | 6 | 37 | 4 | 47 |
| .codex | 45 | 0 | 0 | 45 |
| scripts/qualification | 29 | 7 | 0 | 36 |
| tests/fixtures | 25 | 7 | 0 | 32 |
| .claude | 7 | 10 | 14 | 31 |
| scripts/hooks | 20 | 0 | 0 | 20 |
| .agents | 18 | 0 | 0 | 18 |
| .github | 5 | 9 | 0 | 14 |
| tests/acceptance | 0 | 14 | 0 | 14 |
| tests/system | 1 | 10 | 0 | 11 |
| benchmarks | 10 | 0 | 0 | 10 |
| scripts/ci | 1 | 8 | 0 | 9 |
| scripts/gates | 5 | 4 | 0 | 9 |
| scripts/enterprise_audit | 0 | 8 | 0 | 8 |
| scripts/cursor | 7 | 0 | 0 | 7 |
| scripts/docs | 0 | 7 | 0 | 7 |
| scripts/observer | 7 | 0 | 0 | 7 |
| scripts/dev | 5 | 1 | 0 | 6 |
| tests/e2e | 0 | 6 | 0 | 6 |
| scripts/claude | 5 | 0 | 0 | 5 |
| scripts/demo | 5 | 0 | 0 | 5 |
| .githooks | 0 | 4 | 0 | 4 |
| scripts/release | 1 | 3 | 0 | 4 |
| proof_infrastructure | 1 | 2 | 0 | 3 |
| scripts/demob | 3 | 0 | 0 | 3 |
| scripts/proof | 0 | 3 | 0 | 3 |
| tests/conformance | 0 | 3 | 0 | 3 |
| .tmp | 2 | 0 | 0 | 2 |
| tests/support | 1 | 1 | 0 | 2 |
| .cursorignore | 0 | 1 | 0 | 1 |
| .cursorindexingignore | 0 | 1 | 0 | 1 |
| .env.example | 0 | 1 | 0 | 1 |
| .gitattributes | 0 | 1 | 0 | 1 |
| .gitignore | 0 | 1 | 0 | 1 |
| AGENTS.md | 0 | 1 | 0 | 1 |
| AGENTS.override.md | 1 | 0 | 0 | 1 |
| CLAUDE.md | 0 | 1 | 0 | 1 |
| GEMINI.md | 1 | 0 | 0 | 1 |
| README.md | 0 | 1 | 0 | 1 |
| configs | 1 | 0 | 0 | 1 |
| conftest.py | 0 | 1 | 0 | 1 |
| intergrax_product_catalog.json | 1 | 0 | 0 | 1 |
| pyproject.toml | 0 | 1 | 0 | 1 |
| scripts | 0 | 1 | 0 | 1 |
| scripts/build | 0 | 1 | 0 | 1 |
| tests | 0 | 1 | 0 | 1 |
| uv.lock | 0 | 1 | 0 | 1 |

### 3.3 IIAC paths (path contains `iiac`), documents excluded

```text
scripts/enterprise_audit/: M iiac_baseline_promotion.py
scripts/governance/: M iiac_activation_gate.py, M iiac_common.py, A iiac_known_draft_manifests.v1.json, A iiac_verifier_common.py, A lint_iiac_closure_regex.py, M verify_iiac_audit_manifest.py, A verify_iiac_delegation_refs.py, A verify_iiac_manifest_artifacts.py, A verify_iiac_manifest_corpus.py, M verify_iiac_policy_activation.py, M verify_iiac_role_separation.py
tests/fixtures/iiac_verifier_corpus/: A README.md, A base_manifest.json.tmpl, A cases.json
tests/fixtures/iiac_verifier_corpus/delegations/: A DELEG-GOOD.md, A DELEG-OTHER.md, A DELEG-SIDE.md, A DELEG-SUBSTR.md
tests/fixtures/iiac_verifier_corpus/evidence/: A findings.json, A matrix.txt, A report.md, A scope.json
tests/qualification/ent_audit_x/unit/: M test_baseline_promotion_iiac.py
tests/unit/governance/: M test_iiac_activation_gate.py, M test_iiac_negative_guards.py, A test_iiac_new_verifiers.py, A test_lint_iiac_closure_regex.py
```

IIAC paths under `docs/`: 184 (list with the command of section 2, filtered on `iiac`).

## 4. Delta since `f8085e40f4` (to `0acf45a0dd`)

89 commits, 827 paths.

| area | A | M | D | total |
| --- | --- | --- | --- | --- |
| tests/unit | 8 | 260 | 0 | 268 |
| docs/project | 25 | 118 | 0 | 143 |
| intergrax/runtime | 1 | 71 | 12 | 84 |
| intergrax/integrations | 4 | 74 | 4 | 82 |
| tests/integration | 0 | 33 | 0 | 33 |
| tests/qualification | 1 | 28 | 0 | 29 |
| applications/local_workspace_application | 0 | 19 | 0 | 19 |
| intergrax/rag | 0 | 12 | 7 | 19 |
| intergrax/applications | 0 | 13 | 4 | 17 |
| testing_support | 0 | 14 | 0 | 14 |
| applications/legal_application | 0 | 10 | 0 | 10 |
| intergrax/memory | 0 | 9 | 1 | 10 |
| intergrax/websearch | 0 | 5 | 4 | 9 |
| intergrax/tools | 0 | 7 | 0 | 7 |
| platform_proofs | 0 | 7 | 0 | 7 |
| intergrax/marketplace | 0 | 5 | 0 | 5 |
| scripts/maintenance | 0 | 5 | 0 | 5 |
| tests/system | 0 | 5 | 0 | 5 |
| applications/lab_application | 0 | 4 | 0 | 4 |
| intergrax/capability_catalog | 0 | 4 | 0 | 4 |
| intergrax/codecraft | 0 | 3 | 1 | 4 |
| intergrax/contracts | 0 | 3 | 1 | 4 |
| intergrax/debug | 0 | 3 | 1 | 4 |
| applications/dispute_sim_application | 0 | 3 | 0 | 3 |
| applications/governed_contractor_application | 0 | 3 | 0 | 3 |
| applications/research_application | 0 | 3 | 0 | 3 |
| intergrax/hosting | 0 | 3 | 0 | 3 |
| scripts/docs | 0 | 3 | 0 | 3 |
| tests/acceptance | 0 | 3 | 0 | 3 |
| intergrax/agent_distribution | 0 | 2 | 0 | 2 |
| intergrax/agents | 0 | 2 | 0 | 2 |
| intergrax/distributed | 0 | 2 | 0 | 2 |
| intergrax/llm_adapters | 0 | 2 | 0 | 2 |
| intergrax/model_inference | 0 | 2 | 0 | 2 |
| intergrax/scaffold | 0 | 2 | 0 | 2 |
| intergrax/speech_adapters | 0 | 2 | 0 | 2 |
| applications | 0 | 1 | 0 | 1 |
| governance | 0 | 1 | 0 | 1 |
| intergrax/context | 0 | 1 | 0 | 1 |
| intergrax/core | 0 | 1 | 0 | 1 |
| intergrax/lab | 0 | 1 | 0 | 1 |
| scripts/ci | 0 | 1 | 0 | 1 |
| scripts/qualification | 0 | 1 | 0 | 1 |
| tests/e2e | 0 | 1 | 0 | 1 |
| tests/fixtures | 0 | 1 | 0 | 1 |

### 4.1 Product paths

```text
applications/: M TIER3_READINESS.md
applications/dispute_sim_application/host/: M environment_profile.py, M factory.py
applications/dispute_sim_application/tests/host/: M test_dispute_sim_host_smoke.py
applications/governed_contractor_application/host/: M collaborative_work_integration_profile.py, M environment_profile.py, M factory.py
applications/lab_application/host/: M factory.py, M tool_wiring.py
applications/lab_application/serving/: M fastapi_router.py
applications/lab_application/tests/host/: M test_lab_host_smoke.py
applications/legal_application/host/: M factory.py, M tool_wiring.py, M wiring.py
applications/legal_application/serving/: M schemas.py
applications/legal_application/tests/host/: M test_legal_host_app.py, M test_legal_retention_composition.py
applications/legal_application/tests/serving/: M test_legal_data_compliance_api.py, M test_legal_fastapi_chat.py, M test_legal_runtime_bridge.py, M test_legal_serving_identity.py
applications/local_workspace_application/docs/: M ASK_WORKSPACE_DISCOVERY.md
applications/local_workspace_application/host/: M environment_profile.py, M host_runtime_composition.py, M message_bus_wiring.py
applications/local_workspace_application/serving/: M run_artifact_metadata.py, M run_metadata.py, M workspace_routes.py
applications/local_workspace_application/tests/: M test_evidence_slice.py, M test_lkw_evidence_metadata.py, M test_run_artifact_metadata.py
applications/local_workspace_application/tests/host/: M test_lkw_publication_authority_wiring.py, M test_local_workspace_environment_profile.py, M test_local_workspace_tool_wiring.py, M test_message_bus_tool_wiring.py, M test_message_bus_wiring.py
applications/local_workspace_application/tests/workspaces/: M test_managed_workspace_hardening.py
applications/local_workspace_application/workspaces/: M connected_source_ids.py, M repository.py, M sync_service.py
applications/research_application/host/: M factory.py, M wiring.py
applications/research_application/tests/host/: M test_research_host_smoke.py
intergrax/agent_distribution/: M __init__.py, M bounded_multi_agent_fanout.py
intergrax/agents/: M reference_harness.py
intergrax/agents/authoring/: M step_loop.py
intergrax/applications/_shared/: M codecraft_wiring.py, D conformance.py, D context_engine_resolver.py, D graph_spec_to_plan.py, M host_queue_execution_wiring.py, M memory_provider_admission.py, M memory_vector_wiring.py, M memory_wiring.py, M modality_wiring.py, M policy_wiring.py, M production_capacity_control_plane_policy_wiring.py, M production_capacity_wiring.py, M runtime_config_bridge.py, M scaling_wiring.py, M task_defaults.py
intergrax/applications/contracts/: D intent_route.py
intergrax/applications/contracts/environment_profile/: M sub_profiles.py
intergrax/capability_catalog/: M __init__.py, M federation.py, M snapshot.py, M snapshot_cache.py
intergrax/codecraft/: M __init__.py, D profile.py, M static_gate.py, M test_runner.py
intergrax/context/: M assembly_runtime.py
intergrax/contracts/: M context_assembly.py, M external_operation_redrive_effect_binding.py, D external_operation_redrive_trusted_effect_contracts.py, M scaling_policy.py
intergrax/core/qualification/: M functional_diagnostic_expectation.py
intergrax/debug/: M app.py, D interaction_service.py, M models.py, M router.py
intergrax/distributed/contracts/: M kv_store.py
intergrax/distributed/providers/: M redis_kv_store.py
intergrax/hosting/engine/: M engine.py, M health.py, M ports.py
intergrax/integrations/_shared/: M rest_search.py, M runtime_cutover_templates.py
intergrax/integrations/_shared/p2/: M clients.py, M factories.py
intergrax/integrations/_shared/p3/: M clients.py, M factories.py
intergrax/integrations/_shared/p4/: M factories.py
intergrax/integrations/_shared/p5/: M clients.py, M factories.py
intergrax/integrations/_shared/p6/: M factories.py
intergrax/integrations/_shared/p7/: M factories.py
intergrax/integrations/_shared/p8/: M clients.py
intergrax/integrations/contracts/: A document_parser_settings.py, M observability_backend.py, M search_hit.py, M search_provider.py
intergrax/integrations/core/: M __init__.py, D binding.py, D defaults.py, M slug.py
intergrax/integrations/credentials/: M scope_validation.py
intergrax/integrations/providers/document_parser/docling/: M adapter.py, M config.py, M opens.py
intergrax/integrations/providers/observability_backend/: M _catalog_client.py, A _log_search_wire.py
intergrax/integrations/providers/observability_backend/arize/: M integration.py
intergrax/integrations/providers/observability_backend/braintrust/: M client.py, M integration.py
intergrax/integrations/providers/observability_backend/clickhouse/: M integration.py
intergrax/integrations/providers/observability_backend/datadog/: M integration.py
intergrax/integrations/providers/observability_backend/elasticsearch/: M USAGE.md, M client.py, M config.py, M integration.py
intergrax/integrations/providers/observability_backend/grafana/: M integration.py
intergrax/integrations/providers/observability_backend/helicone/: M integration.py
intergrax/integrations/providers/observability_backend/honeycomb/: M integration.py
intergrax/integrations/providers/observability_backend/influxdb/: M integration.py
intergrax/integrations/providers/observability_backend/langfuse/: M integration.py
intergrax/integrations/providers/observability_backend/langsmith/: M client.py, M integration.py
intergrax/integrations/providers/observability_backend/loki/: M integration.py
intergrax/integrations/providers/observability_backend/mlflow/: M integration.py
intergrax/integrations/providers/observability_backend/newrelic/: M integration.py
intergrax/integrations/providers/observability_backend/opensearch/: M USAGE.md, M client.py, M integration.py
intergrax/integrations/providers/observability_backend/opentelemetry_collector/: M integration.py
intergrax/integrations/providers/observability_backend/otel/: M integration.py
intergrax/integrations/providers/observability_backend/phoenix/: M integration.py
intergrax/integrations/providers/observability_backend/posthog/: M integration.py
intergrax/integrations/providers/observability_backend/prometheus/: M client.py, M integration.py
intergrax/integrations/providers/observability_backend/sentry/: M integration.py
intergrax/integrations/providers/observability_backend/signoz/: M integration.py
intergrax/integrations/providers/observability_backend/splunk/: M integration.py
intergrax/integrations/providers/observability_backend/tempo/: M integration.py
intergrax/integrations/providers/observability_backend/wandb/: M integration.py
intergrax/integrations/providers/relational_store/sqlite/: M plugin.py, M register.py
intergrax/integrations/providers/sandbox_host/e2b/: M network_policy.py
intergrax/integrations/providers/search_provider/bing/: M __init__.py, M adapter.py, M web_client.py
intergrax/integrations/providers/search_provider/google_cse/: M __init__.py, M adapter.py, M web_client.py
intergrax/integrations/providers/search_provider/google_places/: M opens.py, M web_client.py
intergrax/integrations/providers/search_provider/reddit/: M opens.py, M web_client.py
intergrax/integrations/providers/vector_store/pinecone/: M config.py
intergrax/integrations/registry/: M __init__.py, D catalog_manifests.py, M contract_spec.py, A document_parser_settings_resolution.py, M factory.py, M presets.py, D runtime_binding.py, M slugs.py, A web_search_resolution.py
intergrax/lab/: M organization_worker.py
intergrax/llm_adapters/_shared/: M conformance.py, M openai_tool_call_interop.py
intergrax/marketplace/: M __init__.py, M observed_pipeline.py, M service.py, M visibility.py
intergrax/marketplace/acquisition/: M service.py
intergrax/memory/: M user_profile_manager.py, D user_profile_store.py
intergrax/memory/provider_qualification/: M bindings.py, M durable_user_profile.py, M runner.py
intergrax/memory/provider_qualification/checks/: M user_profile_store.py
intergrax/memory/resolver/: M resolver.py
intergrax/memory/stores/: M document_store_user_profile_store.py, M in_memory_user_profile_store.py, M sqlite_user_profile_store.py
intergrax/model_inference/: M bootstrap.py
intergrax/model_inference/adapters/: M remote_serving.py
intergrax/rag/document_loaders/config/: M document_loader_config.py
intergrax/rag/document_loaders/handlers/: M doc_smart_document_handler.py, M excel_smart_document_handler.py, M html_document_handler.py, M pdf_smart_document_handler.py
intergrax/rag/document_loaders/parsers/: D docling_converter_factory.py
intergrax/rag/embedding/bootstrap/: M default_embedding_engine.py
intergrax/rag/embedding/registry/: D execution_config.py
intergrax/rag/embedding/runtime/: M resolver.py
intergrax/rag/rerankers/bootstrap/: M reranker_bootstrap.py
intergrax/rag/retrieval/: M resolve.py
intergrax/rag/retrievers/: M retriever_manager.py
intergrax/rag/retrievers/engine/: M retriever_engine.py, D retriever_execution.py
intergrax/rag/retrievers/pipeline/: M retriever_pipeline.py
intergrax/rag/vectorstore/providers/: D chroma_vector_store.py, D inmemory_vectorstore.py, D pinecone_vector_store.py, D qdrant_vector_store.py
intergrax/runtime/architecture/: M __init__.py, D context_engineering.py, M context_regression_benchmark.py
intergrax/runtime/capacity/: M collector.py, M control_plane_governance.py, M governed_capacity_mutation.py, M production_adapters.py, M provisioner.py, M queue_depth.py, M scheduler.py
intergrax/runtime/codecraft/: M adaptive_trigger.py, M orchestrator.py, M ownership.py, M sandbox_resolver.py, M substrate.py
intergrax/runtime/context_lifecycle/: D message_sequence_execution_port.py
intergrax/runtime/diagnostics/: M functional_diagnostic_analyzer.py, D functional_diagnostic_identity.py, M functional_diagnostic_specification.py
intergrax/runtime/diagnostics/specifications/: M c1_rag_functional_diagnostic_specification.py, M q2_tool_selection_functional_diagnostic_specification.py, M q3_web_search_functional_diagnostic_specification.py, M q4_model_routing_functional_diagnostic_specification.py
intergrax/runtime/events/: M event_catalog.py, D phase_coverage.py, M schema_guard.py, M trace_bridge.py
intergrax/runtime/execution/: M agent_runtime_context_materializer.py, M agentic.py, M host_runtime_config.py, M lab_reference_agent_runtime.py
intergrax/runtime/execution/continuation/: M durability_policy.py
intergrax/runtime/external_operations/: M redrive_external_operation_authority.py, A redrive_trusted_effect_bindings.py, M sanctioned_physical_redrive_dispatch_admission.py, M tool_external_operation_redrive_binding.py
intergrax/runtime/hooks/: M nexus_lifecycle_hooks.py
intergrax/runtime/human/: M escalation.py, M pause.py
intergrax/runtime/integrations/: M __init__.py, M registry_v2.py
intergrax/runtime/long_running/: M coordinator.py
intergrax/runtime/modality/: M __init__.py, D modality_profile.py
intergrax/runtime/nexus/: M config_sections.py
intergrax/runtime/nexus/agents/: M acp_uaep_shim.py, M agent_engine.py, M catalog_declarative_invoker.py, M runtime_answer_mapping.py, M runtime_request_bridge.py, D runtime_tool_helpers.py, M uaep_step_bridge.py
intergrax/runtime/nexus/context/: M context_builder.py, M context_manager.py, M engine_history_layer.py, M legacy_assembly_runtime_bridge.py, M memory_context_invocation.py, M metadata_keys.py, M shared_task_context.py, M uaep_assemble.py, M ucl_orchestration.py
intergrax/runtime/nexus/delegation/: M explore_integration.py
intergrax/runtime/nexus/engine/: M runtime_state.py
intergrax/runtime/nexus/messages/: M runtime_message_service.py
intergrax/runtime/nexus/orchestration/: M task_finisher.py
intergrax/runtime/nexus/run_factory/: M dry_run_factory.py
intergrax/runtime/nexus/tools/: D catalog_tool_invocation_port.py, D meaningful_side_effect_authorization_port.py, M nexus_execution_bound_catalog_tool_invoker.py, M tool_access_policy.py, M tool_loop.py, M tool_planning_service.py
intergrax/runtime/nexus/uaep/: M uaep_executor.py
intergrax/runtime/notifications/deliveries/: M delivery_ledger.py
intergrax/runtime/observability/: D functional_validation_evidence.py
intergrax/runtime/persistence/: M integration_profile_wiring.py, M sqlite_composition.py
intergrax/runtime/policy/: D execution_mode_defaults.py
intergrax/runtime/sandbox/: M contracts.py, D network_egress.py
intergrax/runtime/task/: M task_metadata_bridge.py, D task_metadata_keys.py
intergrax/runtime/vendor_knowledge/: M __init__.py
intergrax/runtime/vendor_knowledge/live/: M registration.py
intergrax/scaffold/: M new_application.py, M new_application_product.py
intergrax/speech_adapters/registry/: M profile.py, M resolver.py
intergrax/tools/: M invocation_wiring.py
intergrax/tools/providers/observability/: M USAGE.md, M bundle.py, M contracts.py, M service.py
intergrax/tools/providers/speech/: M backends.py
intergrax/tools/providers/vision/: M inference_support.py
intergrax/websearch/integration/: M langgraph_nodes.py
intergrax/websearch/pipeline/: M search_and_read.py
intergrax/websearch/providers/: M base.py, D bing_provider.py, D google_cse_provider.py, D google_places_provider.py, D reddit_search_provider.py
intergrax/websearch/schemas/: M web_document.py
intergrax/websearch/service/: M websearch_executor.py
```

### 4.2 IIAC paths

```text
docs/project/maintainers/qualification/iiac_evidence/ARCH-FREEZE/RB-2/g7/: A IIAC_ARCH_FREEZE_RB2_G7_SESSION_B_DOSSIER.md, A IIAC_ARCH_FREEZE_RB2_G7_SESSION_B_FINDINGS.json, A IIAC_CERTIFIER_RECORD_ARCH_FREEZE_RB2_G7.md, A IIAC_SESSION_HANDOFF_RECORD_ARCH_FREEZE_RB2_G7.md, A audit_scope.json, A iiac_audit_session_manifest.ARCH-FREEZE-RB-2.G7.json, A test_matrix.txt
docs/project/maintainers/qualification/iiac_evidence/PDC-X/D6/adversarial_scripts/: M ia_d6_probes3.py
```

### 4.3 Scripts, workflows, root files and governance policy (outside product)

```text
governance/qualification/: M typ_ratchet_baseline.v1.json
scripts/ci/: M check_langchain_free_core_install.py
scripts/docs/: M generate_integration_usage_docs.py, M generate_symbol_index.py, M redistribute_architecture_canon.py
scripts/maintenance/: M check_arch_freeze_manifest_drift.py, M check_ce_canonical_semantic_handles.py, M check_delegation_budget_enforcement.py, M check_evaluator_loop_graph_template.py, M check_modality_product_worker_pool.py
scripts/qualification/: M typ_ratchet_baseline.v1.json
```

## 5. Not determined

- The final candidate SHA and its delta.
- Which paths are behaviour changes, test-only or wording: not classified here.
- Which findings of the `f8085e40f4` audit still apply: for the auditor.
