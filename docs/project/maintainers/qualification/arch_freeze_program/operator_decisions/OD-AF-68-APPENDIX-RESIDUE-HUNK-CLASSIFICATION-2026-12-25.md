# APPENDIX - OD-AF-68 residue: per-hunk classification (reviewer input)

Appendix beside [OD-AF-68-APPENDIX-RESIDUE-LIST-2026-12-25.md](./OD-AF-68-APPENDIX-RESIDUE-LIST-2026-12-25.md). Item AFS-W7-05-P236, recorded 2026-12-25. It changes no decision record and is **not** an independent review: it is input for the reader of phase B (review finding 7). State: implemented, verification pending.

## Method and limits

- Range: held delta `f8085e40f4..4b391807e5`, the range of the residue list. Changes after `4b391807e5` are not covered.
- A2 hunks: each row of table A2 of the residue list, matched to the `git diff -U0` hunks of that range that cover its lines. Old and new lines were compared as Python token streams by a script; hunks whose streams differ were read by eye. Static reading; no test, lint or type check was run.
- "Behaviour-neutral" is about the lines of the hunk at run time. Comparison of token streams says nothing about behaviour elsewhere in the same commit.
- The A1 hunks (855, gate autofix) are not classified here.
- Deleted modules: the importer check is a search by module name at tip `0acf45a0dd` (hits left are negative assertions in tests and the removed-surface test). Importers outside this repository and imports built at run time: not determined.

## Totals

- A2: 78 hunks; behaviour-neutral yes 73, no 5.
- Added, deleted: 5 added paths and 35 deleted paths (rename counted on both sides).
- Modified non-Python files: 6.

## A2 hunks

| # | path | lines | rule | commit | file class | behaviour-neutral | reason |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `intergrax/agent_distribution/bounded_multi_agent_fanout.py` | 104-104 | UP046 | 8d5b8a6c83 | product runtime | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 2 | `intergrax/agent_distribution/bounded_multi_agent_fanout.py` | 126-126 | UP046 | 8d5b8a6c83 | product runtime | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 3 | `intergrax/agent_distribution/bounded_multi_agent_fanout.py` | 135-135 | UP046 | 8d5b8a6c83 | product runtime | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 4 | `intergrax/agent_distribution/bounded_multi_agent_fanout.py` | 144-144 | UP046 | 8d5b8a6c83 | product runtime | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 5 | `intergrax/agent_distribution/bounded_multi_agent_fanout.py` | 169-169 | UP046 | 8d5b8a6c83 | product runtime | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 6 | `intergrax/agent_distribution/bounded_multi_agent_fanout.py` | 231-231 | UP047 | 8d5b8a6c83 | product runtime | yes | only a `# noqa` comment added; executable tokens unchanged |
| 7 | `intergrax/agent_distribution/bounded_multi_agent_fanout.py` | 261-261 | UP046 | 8d5b8a6c83 | product runtime | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 8 | `intergrax/contracts/scaling_policy.py` | 12-12 | UP042 | 23787478bc | contract | no | `(str, Enum)` became `StrEnum`: `str()` and `format()` of a member now give the value |
| 9 | `intergrax/contracts/scaling_policy.py` | 19-21 | UP042 | 23787478bc | contract | no | `StrEnum` as above, and the members and values were renamed to backend-neutral names (contract change of P152, not a lint repair) |
| 10 | `intergrax/integrations/_shared/p5/factories.py` | 448-448 | F841 | 0e423ed1ea | integration shared/core | yes | unused assignment dropped; the `HttpIntegrationConfig.from_env` call and its side effects stay |
| 11 | `intergrax/integrations/_shared/runtime_cutover_templates.py` | 11-13 | E501 | 0e423ed1ea | integration shared/core | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 12 | `intergrax/integrations/_shared/runtime_cutover_templates.py` | 55-58 | E501 | 0e423ed1ea | integration shared/core | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 13 | `intergrax/integrations/_shared/runtime_cutover_templates.py` | 193-195 | E501 | 0e423ed1ea | integration shared/core | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 14 | `intergrax/integrations/_shared/runtime_cutover_templates.py` | 211-213 | E501 | 0e423ed1ea | integration shared/core | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 15 | `intergrax/integrations/core/slug.py` | 14-14 | UP007 | 088c969ddf | integration shared/core | yes | only a `# noqa` comment added; executable tokens unchanged |
| 16 | `intergrax/integrations/providers/document_parser/docling/config.py` | 12-11 | UP042 | file:8906dd31c8 | provider adapter | no | the `DoclingMode` enum is removed from this module (public name removed, not a lint repair) |
| 17 | `intergrax/integrations/providers/observability_backend/arize/integration.py` | 53-54 | E501 | 0e423ed1ea | provider adapter | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 18 | `intergrax/integrations/providers/observability_backend/braintrust/integration.py` | 73-74 | E501 | 0e423ed1ea | provider adapter | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 19 | `intergrax/integrations/providers/observability_backend/clickhouse/integration.py` | 56-57 | E501 | 0e423ed1ea | provider adapter | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 20 | `intergrax/integrations/providers/observability_backend/datadog/integration.py` | 54-55 | E501 | 0e423ed1ea | provider adapter | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 21 | `intergrax/integrations/providers/observability_backend/elasticsearch/integration.py` | 64-65 | E501 | 0e423ed1ea | provider adapter | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 22 | `intergrax/integrations/providers/observability_backend/grafana/integration.py` | 54-55 | E501 | 0e423ed1ea | provider adapter | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 23 | `intergrax/integrations/providers/observability_backend/helicone/integration.py` | 53-54 | E501 | 0e423ed1ea | provider adapter | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 24 | `intergrax/integrations/providers/observability_backend/honeycomb/integration.py` | 56-57 | E501 | 0e423ed1ea | provider adapter | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 25 | `intergrax/integrations/providers/observability_backend/influxdb/integration.py` | 54-55 | E501 | 0e423ed1ea | provider adapter | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 26 | `intergrax/integrations/providers/observability_backend/langfuse/integration.py` | 53-54 | E501 | 0e423ed1ea | provider adapter | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 27 | `intergrax/integrations/providers/observability_backend/langsmith/integration.py` | 55-56 | E501 | 0e423ed1ea | provider adapter | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 28 | `intergrax/integrations/providers/observability_backend/loki/integration.py` | 54-55 | E501 | 0e423ed1ea | provider adapter | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 29 | `intergrax/integrations/providers/observability_backend/mlflow/integration.py` | 54-55 | E501 | 0e423ed1ea | provider adapter | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 30 | `intergrax/integrations/providers/observability_backend/newrelic/integration.py` | 54-55 | E501 | 0e423ed1ea | provider adapter | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 31 | `intergrax/integrations/providers/observability_backend/opensearch/integration.py` | 83-84 | E501 | 0e423ed1ea | provider adapter | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 32 | `intergrax/integrations/providers/observability_backend/opentelemetry_collector/integration.py` | 58-59 | E501 | 0e423ed1ea | provider adapter | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 33 | `intergrax/integrations/providers/observability_backend/otel/integration.py` | 54-55 | E501 | 0e423ed1ea | provider adapter | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 34 | `intergrax/integrations/providers/observability_backend/phoenix/integration.py` | 53-54 | E501 | 0e423ed1ea | provider adapter | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 35 | `intergrax/integrations/providers/observability_backend/posthog/integration.py` | 54-55 | E501 | 0e423ed1ea | provider adapter | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 36 | `intergrax/integrations/providers/observability_backend/prometheus/integration.py` | 66-67 | E501 | 0e423ed1ea | provider adapter | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 37 | `intergrax/integrations/providers/observability_backend/sentry/integration.py` | 57-58 | E501 | 0e423ed1ea | provider adapter | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 38 | `intergrax/integrations/providers/observability_backend/signoz/integration.py` | 54-55 | E501 | 0e423ed1ea | provider adapter | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 39 | `intergrax/integrations/providers/observability_backend/splunk/integration.py` | 54-55 | E501 | 0e423ed1ea | provider adapter | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 40 | `intergrax/integrations/providers/observability_backend/tempo/integration.py` | 54-55 | E501 | 0e423ed1ea | provider adapter | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 41 | `intergrax/integrations/providers/observability_backend/wandb/integration.py` | 53-54 | E501 | 0e423ed1ea | provider adapter | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 42 | `intergrax/integrations/providers/search_provider/bing/__init__.py` | 63-63 | F821 | 86fa92ccf7 | provider adapter | no | returns the imported name `_BingSearchProvider` instead of the unbound `BingSearchProvider`; repairs a lazy export (defect fix, behaviour changes) |
| 43 | `intergrax/integrations/providers/search_provider/google_cse/__init__.py` | 65-67 | F401 | 088c969ddf,86fa92ccf7 | provider adapter | yes | one import wrapped in parentheses |
| 44 | `intergrax/integrations/providers/search_provider/google_cse/__init__.py` | 69-69 | F821 | 86fa92ccf7 | provider adapter | no | returns the imported name `_GoogleCSESearchProvider` instead of the unbound `GoogleCSESearchProvider`; repairs a lazy export (defect fix, behaviour changes) |
| 45 | `intergrax/memory/provider_qualification/runner.py` | 175-175 | UP047 | 088c969ddf | product runtime | yes | only a `# noqa` comment added; executable tokens unchanged |
| 46 | `intergrax/memory/user_profile_manager.py` | 45-47 | E402 | 088c969ddf | product runtime | yes | only `# noqa: E402` comments added to the existing imports; order unchanged in this hunk |
| 47 | `intergrax/runtime/integrations/registry_v2.py` | 42-44 | UP040 | 8d5b8a6c83 | product runtime | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 48 | `scripts/docs/generate_integration_usage_docs.py` | 50-52 | E501 | 0e423ed1ea | documentation generator | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 49 | `scripts/docs/generate_integration_usage_docs.py` | 60-63 | E501 | 0e423ed1ea | documentation generator | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 50 | `scripts/docs/generate_integration_usage_docs.py` | 135-138 | E501 | 0e423ed1ea | documentation generator | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 51 | `scripts/docs/generate_integration_usage_docs.py` | 291-293 | E501 | 0e423ed1ea | documentation generator | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 52 | `scripts/docs/generate_integration_usage_docs.py` | 431-434 | E501 | 0e423ed1ea | documentation generator | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 53 | `scripts/docs/generate_integration_usage_docs.py` | 447-450 | E501 | 0e423ed1ea | documentation generator | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 54 | `scripts/docs/generate_integration_usage_docs.py` | 458-462 | E501 | 0e423ed1ea | documentation generator | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 55 | `scripts/docs/generate_integration_usage_docs.py` | 478-481 | E501 | 0e423ed1ea | documentation generator | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 56 | `scripts/docs/generate_integration_usage_docs.py` | 489-492 | E501 | 0e423ed1ea | documentation generator | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 57 | `scripts/docs/generate_integration_usage_docs.py` | 508-511 | E501 | 0e423ed1ea | documentation generator | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 58 | `scripts/docs/generate_integration_usage_docs.py` | 519-522 | E501 | 0e423ed1ea | documentation generator | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 59 | `scripts/docs/generate_integration_usage_docs.py` | 530-533 | E501 | 0e423ed1ea | documentation generator | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 60 | `scripts/docs/generate_integration_usage_docs.py` | 542-545 | E501 | 0e423ed1ea | documentation generator | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 61 | `scripts/docs/generate_integration_usage_docs.py` | 552-555 | E501 | 0e423ed1ea | documentation generator | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 62 | `scripts/docs/generate_integration_usage_docs.py` | 563-566 | E501 | 0e423ed1ea | documentation generator | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 63 | `scripts/docs/generate_integration_usage_docs.py` | 574-577 | E501 | 0e423ed1ea | documentation generator | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 64 | `scripts/docs/generate_integration_usage_docs.py` | 595-598 | E501 | 0e423ed1ea | documentation generator | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 65 | `scripts/docs/generate_integration_usage_docs.py` | 676-679 | E501 | 0e423ed1ea | documentation generator | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 66 | `scripts/docs/generate_integration_usage_docs.py` | 748-751 | E501 | 0e423ed1ea | documentation generator | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 67 | `scripts/docs/generate_integration_usage_docs.py` | 786-788 | E501 | 0e423ed1ea | documentation generator | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 68 | `scripts/docs/generate_integration_usage_docs.py` | 796-798 | E501 | 0e423ed1ea | documentation generator | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 69 | `scripts/docs/generate_integration_usage_docs.py` | 828-831 | E501 | 0e423ed1ea | documentation generator | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 70 | `scripts/docs/generate_integration_usage_docs.py` | 874-877 | E501 | 0e423ed1ea | documentation generator | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 71 | `scripts/docs/generate_integration_usage_docs.py` | 928-931 | E501 | 0e423ed1ea | documentation generator | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 72 | `scripts/docs/generate_integration_usage_docs.py` | 940-942 | E501 | 0e423ed1ea | documentation generator | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 73 | `scripts/docs/generate_integration_usage_docs.py` | 992-995 | E501 | 0e423ed1ea | documentation generator | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 74 | `scripts/docs/generate_integration_usage_docs.py` | 1034-1037 | E501 | 0e423ed1ea | documentation generator | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 75 | `scripts/docs/generate_integration_usage_docs.py` | 1047-1050 | E501 | 0e423ed1ea | documentation generator | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 76 | `scripts/docs/generate_integration_usage_docs.py` | 1108-1111 | E501 | 0e423ed1ea | documentation generator | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 77 | `scripts/docs/generate_integration_usage_docs.py` | 1141-1144 | E501 | 0e423ed1ea | documentation generator | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |
| 78 | `scripts/docs/generate_integration_usage_docs.py` | 1181-1183 | E501 | 0e423ed1ea | documentation generator | yes | token stream equal before and after (comments, layout, wrapping parentheses and trailing commas ignored; adjacent string literals joined) |

## Added and deleted files

| change | path | commit | file class | behaviour-neutral | reason |
| --- | --- | --- | --- | --- | --- |
| deleted | `intergrax/applications/_shared/conformance.py` | 088c969ddf | product code | no | importable module removed; name search at the tip found no importer |
| deleted | `intergrax/applications/_shared/context_engine_resolver.py` | 088c969ddf | product code | no | importable module removed; name search at the tip found no importer |
| deleted | `intergrax/applications/_shared/graph_spec_to_plan.py` | 088c969ddf | product code | no | importable module removed; name search at the tip found no importer |
| deleted | `intergrax/applications/contracts/intent_route.py` | 088c969ddf | product code | no | importable module removed; name search at the tip found no importer |
| deleted | `intergrax/codecraft/profile.py` | 088c969ddf | product code | no | importable module removed; name search at the tip found no importer |
| deleted | `intergrax/contracts/external_operation_redrive_trusted_effect_contracts.py` | e9e59974f2 | product code | no | moved to `intergrax/runtime/external_operations/redrive_trusted_effect_bindings.py`; old module path removed; name search at the tip found no importer |
| deleted | `intergrax/debug/interaction_service.py` | 8d5b8a6c83 | product code | no | importable module removed; name search at the tip found no importer |
| added | `intergrax/integrations/contracts/document_parser_settings.py` | 8906dd31c8 | product code | no | new module; new importable surface |
| deleted | `intergrax/integrations/core/binding.py` | 088c969ddf | product code | no | importable module removed; name search at the tip found no importer |
| deleted | `intergrax/integrations/core/defaults.py` | 088c969ddf | product code | no | importable module removed; name search at the tip found no importer |
| added | `intergrax/integrations/providers/observability_backend/_log_search_wire.py` | b38523c687 | product code | no | new module; new importable surface |
| deleted | `intergrax/integrations/registry/catalog_manifests.py` | 088c969ddf | product code | no | importable module removed; name search at the tip found no importer |
| added | `intergrax/integrations/registry/document_parser_settings_resolution.py` | 8906dd31c8 | product code | no | new module; new importable surface |
| deleted | `intergrax/integrations/registry/runtime_binding.py` | 088c969ddf | product code | no | importable module removed; name search at the tip found no importer |
| added | `intergrax/integrations/registry/web_search_resolution.py` | 257fecd19e | product code | no | new module; new importable surface |
| deleted | `intergrax/memory/user_profile_store.py` | 088c969ddf | product code | no | importable module removed; name search at the tip found no importer |
| deleted | `intergrax/rag/document_loaders/parsers/docling_converter_factory.py` | 088c969ddf | product code | no | importable module removed; name search at the tip found no importer |
| deleted | `intergrax/rag/embedding/registry/execution_config.py` | 088c969ddf | product code | no | importable module removed; name search at the tip found no importer |
| deleted | `intergrax/rag/retrievers/engine/retriever_execution.py` | 088c969ddf | product code | no | importable module removed; name search at the tip found no importer |
| deleted | `intergrax/rag/vectorstore/providers/chroma_vector_store.py` | 088c969ddf | product code | no | importable module removed; name search at the tip found no importer |
| deleted | `intergrax/rag/vectorstore/providers/inmemory_vectorstore.py` | 088c969ddf | product code | no | importable module removed; name search at the tip found no importer |
| deleted | `intergrax/rag/vectorstore/providers/pinecone_vector_store.py` | 088c969ddf | product code | no | importable module removed; name search at the tip found no importer |
| deleted | `intergrax/rag/vectorstore/providers/qdrant_vector_store.py` | 088c969ddf | product code | no | importable module removed; name search at the tip found no importer |
| deleted | `intergrax/runtime/architecture/context_engineering.py` | 088c969ddf | product code | no | importable module removed; name search at the tip found no importer |
| deleted | `intergrax/runtime/context_lifecycle/message_sequence_execution_port.py` | 088c969ddf | product code | no | importable module removed; name search at the tip found no importer |
| deleted | `intergrax/runtime/diagnostics/functional_diagnostic_identity.py` | 088c969ddf | product code | no | importable module removed; name search at the tip found no importer |
| deleted | `intergrax/runtime/events/phase_coverage.py` | 088c969ddf | product code | no | importable module removed; name search at the tip found no importer |
| added | `intergrax/runtime/external_operations/redrive_trusted_effect_bindings.py` | e9e59974f2 | product code | no | rename of `intergrax/contracts/external_operation_redrive_trusted_effect_contracts.py` (74% similar); new module path |
| deleted | `intergrax/runtime/modality/modality_profile.py` | 088c969ddf | product code | no | importable module removed; name search at the tip found no importer |
| deleted | `intergrax/runtime/nexus/agents/runtime_tool_helpers.py` | 088c969ddf | product code | no | importable module removed; name search at the tip found no importer |
| deleted | `intergrax/runtime/nexus/tools/catalog_tool_invocation_port.py` | 088c969ddf | product code | no | importable module removed; name search at the tip found no importer |
| deleted | `intergrax/runtime/nexus/tools/meaningful_side_effect_authorization_port.py` | 088c969ddf | product code | no | importable module removed; name search at the tip found no importer |
| deleted | `intergrax/runtime/observability/functional_validation_evidence.py` | 088c969ddf | product code | no | importable module removed; name search at the tip found no importer |
| deleted | `intergrax/runtime/policy/execution_mode_defaults.py` | 088c969ddf | product code | no | importable module removed; name search at the tip found no importer |
| deleted | `intergrax/runtime/sandbox/network_egress.py` | 088c969ddf | product code | no | importable module removed; name search at the tip found no importer |
| deleted | `intergrax/runtime/task/task_metadata_keys.py` | 088c969ddf | product code | no | importable module removed; name search at the tip found no importer |
| deleted | `intergrax/websearch/providers/bing_provider.py` | 088c969ddf | product code | no | importable module removed; name search at the tip found no importer |
| deleted | `intergrax/websearch/providers/google_cse_provider.py` | 088c969ddf | product code | no | importable module removed; name search at the tip found no importer |
| deleted | `intergrax/websearch/providers/google_places_provider.py` | 088c969ddf | product code | no | importable module removed; name search at the tip found no importer |
| deleted | `intergrax/websearch/providers/reddit_search_provider.py` | 088c969ddf | product code | no | importable module removed; name search at the tip found no importer |

## Modified non-Python files

| path | commits | file class | behaviour-neutral | reason |
| --- | --- | --- | --- | --- |
| `applications/TIER3_READINESS.md` | 088c969ddf | documentation | yes | import line of one code example updated to the surviving module; prose file, not executed |
| `applications/local_workspace_application/docs/ASK_WORKSPACE_DISCOVERY.md` | 7354562f46, 088c969ddf | documentation | yes | prose file, not executed by the product; whether a gate reads it: not determined |
| `intergrax/integrations/providers/observability_backend/elasticsearch/USAGE.md` | b38523c687 | documentation | yes | prose file, not executed by the product; whether a gate reads it: not determined |
| `intergrax/integrations/providers/observability_backend/opensearch/USAGE.md` | b38523c687 | documentation | yes | prose file, not executed by the product; whether a gate reads it: not determined |
| `intergrax/tools/providers/observability/USAGE.md` | b38523c687, 3d8ce94987 | documentation | yes | prose file, not executed by the product; whether a gate reads it: not determined |
| `scripts/qualification/typ_ratchet_baseline.v1.json` | e9e59974f2 | gate input data | no | one file entry and its token counts dropped from the TYP ratchet baseline (the file moved); changes what the gate reads, no product behaviour |
