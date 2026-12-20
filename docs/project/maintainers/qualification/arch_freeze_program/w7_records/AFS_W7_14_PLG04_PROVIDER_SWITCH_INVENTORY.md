# AFS-W7-14 PLG-04: provider switch-site inventory (D-class record)

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md
Required by: OD-AF-28 R20(ii) (`operator_decisions/OD-AF-28-W7-RULINGS-VARIANT-A-2026-12-19.md`). Pin: M3''' aabbddf4 (product code unchanged on development since). Finding: A4-020.

## Ruling text (R20)

"(i) `runtime/wiring/llm_resolver.py` is the owner; the Tier-3 module is a delegating facade, pinned by NT-WB-01/03 (existing tests). (ii) switches over integration providers are recorded as a scoped limitation owned by the Integrations owner (EBH-2F), with an inventory of the switch sites in the record, provider activation staying behind `LLMAdapterRegistry`/`require_capabilities`."

## Scoped limitation

Provider-keyed `if`/`elif` switches exist in product code (inventory below). They are recorded as a scoped limitation owned by EBH-2F (Integrations owner). They are not moved by this record.

## Activation stays behind the registry and capability check

- `intergrax/llm_adapters/llm_provider_registry.py:60` `class LLMAdapterRegistry` (factory table `_factories`, line 61).
- `intergrax/llm_adapters/llm_provider_registry.py:221` `LLMAdapterRegistry.require_capabilities(adapter, *features)`: denies a call before dispatch when a feature is not declared (`LLMCapabilityMismatchError`).
- `intergrax/runtime/wiring/llm_resolver.py:415-421` `_require_llm_features` calls `LLMAdapterRegistry.require_capabilities`; `llm_resolver.py:452` documents the check on `required_llm_features`; `llm_resolver.py:231` `_create_base_llm_adapter` builds adapters through `create_adapter` / `create_adapter_with_failover`, not through a provider switch.
- The enum is `intergrax/llm_adapters/contracts/llm_provider.py:22` `class LLMProvider(str, Enum)` (OPENAI, GEMINI, OLLAMA, MISTRAL, CLAUDE, AZURE_OPENAI, AWS_BEDROCK, GROQ, VLLM, ...).

## Pins for R20(i)

NT-WB-01 (`test_nt_wb_01_facade_creates_no_adapters`, line 46) and NT-WB-03 (`test_nt_wb_03_tier3_routing_record_is_consumed`, line 158) in `tests/unit/applications/test_wb_llm_resolver_delegation.py`: green in full unit run 50618067522 at aabbddf4.

## Method (pattern-based)

The inventory is pattern-based, not a proof of completeness. All searches ran with `rg` over `*.py` in `intergrax/`, `agents/`, `applications/`, excluding `**/tests/**` and `tests/**`.

1. Identifier sweep (full): `\b\w*(slug|vendor|provider|backend)\w*\s*(==|!=|not in|in)\s*["'{(]`. It returned 110 raw lines; every line was reviewed and either listed below or excluded with a reason.
2. Enum members: `LLMProvider.<member>` / `VisionProvider.<member>` in `is`/`==`/`in` comparisons.
3. `match provider`/`match slug` and `case "<vendor>"`: 0 hits.
4. Dict-literal dispatch keyed by string names: multi-line `*_FACTORIES|_BUILDERS|_DISPATCH|_REGISTRY|_HANDLERS|_PROVIDERS|_BACKENDS|_VENDORS = {"name": ...` tables, and `<table>.get(<slug|vendor|provider|backend>)` / `[<slug|vendor|provider|backend>](...)` calls.
5. Earlier narrower passes (`slug|vendor|vendor_id|provider_slug|provider_id|backend|backend_id|kind` string comparisons over `intergrax/integrations`) are covered by pattern 1 except the `kind` discriminator (`slack/mapping.py:314,316`, listed below).

Exclusions with reason (pattern 1 raw matches): (a) `provider_id` identity or scope matching, not vendor selection: `intergrax/context/**`, `intergrax/memory/contracts/provider_admission.py:257`, `applications/local_workspace_application/workspaces/tenant_connection_*`; (b) `*_vendor_knowledge_source_plugin` function names and call arguments under `intergrax/runtime/vendor_knowledge/**` (the `vendor` substring plus `(`, not a comparison); (c) `intergrax/contracts/external_work.py:470` enum value definition; (d) `intergrax/context/tracking/decision_evidence.py:31` dict key. Dict-literal tables `RUNTIME_SCHEMA_REGISTRY` (`runtime/schema/registry.py:24`), `DI_ONLY_CATEGORY_CONTRACT_REGISTRY` (`runtime/integrations/contract_metadata.py:29`) and `PROVIDER_CATEGORY_CONTRACT_REGISTRY` (`runtime/integrations/categories/__init__.py:107`) are keyed by schema or category names, not vendors, and are excluded. Dict dispatch keyed by vendor slug: `_GUARD_FACTORIES` only (listed). Registry `.get(provider_id|slug)` lookups (`model_runtime_proof/index_identity.py:33`, `capability_qualification/qualification_service.py:174`, `integrations/_shared/circuit_breaker_registry.py:23`, `runtime/integrations/registry_v2.py:227`) are lookups in runtime registries, not literal vendor dispatch, and are excluded.

## Inventory

### Integration provider switches (EBH-2F)

| file:line | kind | note |
|---|---|---|
| `intergrax/integrations/_shared/p4/factories.py:200` | string `if provider ==` | "pagerduty" |
| `intergrax/integrations/_shared/p6/factories.py:43,45,47,52` | string `if/elif provider ==` | "gitlab_ci", "circleci", "azure_pipelines", "codecov" |
| `intergrax/integrations/_shared/p6/factories.py:61,66,71,76` | string `if/elif provider ==` | same four providers, second factory |
| `intergrax/integrations/_shared/p7/factories.py:255,257,259` | string `if/elif provider ==` | "argocd", "buildkite", "jenkins" |
| `intergrax/integrations/_shared/p7/factories.py:268,270,275` | string `if/elif provider ==` | "argocd", "buildkite", "jenkins" |
| `intergrax/integrations/_shared/p7/factories.py:322,331,340,351,370` | string `if provider ==` | "prefect" |
| `intergrax/integrations/_shared/p7/factories.py:546,555,575` | string `if provider ==` | "salesforce" |
| `intergrax/integrations/providers/llm_guardrail/_vendor_opens.py:233,239,245,251,253,255` | string `if slug ==` chain | "llm_guard", "presidio", "guardrails_ai", "bedrock_guardrails", "nemo_guardrails", "llama_guard" |
| `intergrax/integrations/providers/llm_guardrail/_vendor_opens.py:257` | string `if slug in {...}` | "openguardrails", "lakera", "azure_content_safety" |
| `intergrax/integrations/providers/llm_guardrail/_factory.py:27,41,75` | dict dispatch (`_GUARD_FACTORIES`, lookup `.get(slug)`) | 9 guardrail slugs; `_PROVIDER_OPTIONS_SLUGS` frozenset at line 40 |
| `intergrax/runtime/persistence/integration_profile_wiring.py:41` | string `if slug != "sqlite"` | relational store selection |
| `intergrax/runtime/persistence/integration_profile_wiring.py:101` | string `if doc_slug == "cassandra"` | document store selection |
| `intergrax/runtime/persistence/integration_profile_wiring.py:123` | string `if obs_slug == "elasticsearch"` | observability backend selection |
| `intergrax/applications/_shared/async_task_index_resolver.py:37` | string `integration_slug in ("sqlite","sql","redis")` | index default resolution |
| `intergrax/runtime/transport/bootstrap.py:36,52` | string `config.backend ==` | "kafka", "rabbitmq" |
| `intergrax/runtime/observability/operator_wiring.py:119` | string `config.backend_id != "otlp"` | export wiring guard |
| `intergrax/runtime/observability/elasticsearch_export_wiring.py:34` | string `config.backend_id != "elasticsearch"` | export wiring guard |
| `intergrax/runtime/observability/sentry_export_wiring.py:31` | string `config.backend_id != "sentry"` | export wiring guard |
| `intergrax/runtime/capacity/production_adapters.py:190` | string `adapters.kubernetes_backend == "in_memory"` | capacity adapter selection |
| `intergrax/applications/_shared/production_capacity_wiring.py:107` | string `adapters.kubernetes_backend == "live"` | capacity wiring |
| `intergrax/applications/_shared/queue_worker_wiring.py:166` | enum `backend in (ProductionQueueBackend.RABBITMQ, .KAFKA)` | queue backend |

### LLM provider switches

| file:line | kind | note |
|---|---|---|
| `intergrax/llm_adapters/_shared/openai_completion_mapping.py:179` | string `if provider == "vllm"` | usage and extensions mapping |
| `intergrax/runtime/token_optimization/cache_signal_normalization.py:46` | string `if provider == "vllm"` | cache usage snapshot |
| `intergrax/model_inference/registry/vision_profile.py:74` | enum `is VisionProvider.STUB` | lab opt-in check (vision, not chat LLM) |
| `intergrax/model_inference/registry/vision_adapter_registry.py:92` | enum value `== VisionProvider.STUB.value` | lab opt-in check (vision) |
| `applications/local_workspace_application/model_runtime_proof/stages.py:223` | enum `is LLMProvider.OLLAMA` | tool_choice selection in a proof stage |
| `applications/local_workspace_application/model_runtime_proof/health.py:261` | string `if provider == "ollama"` | health probe selection (`Literal["ollama","vllm"]`) |
| `applications/local_workspace_application/model_runtime_proof/config.py:106` | string `if provider == "ollama"` | env var materialization |
| `applications/local_workspace_application/model_runtime_proof/runner.py:292` | string conditional | configured model per provider |
| `applications/local_workspace_application/model_runtime_proof/runner.py:159` | tuple `("ollama", "vllm")` iteration | proof provider list |
| `applications/local_workspace_application/model_runtime_proof/report.py:52,276` | tuple `("ollama", "vllm")` iteration | report provider list |
| `applications/local_workspace_application/model_runtime_proof/aggregation.py:23` | string `result.provider == "ollama"` | digest requirement |
| `applications/local_workspace_application/model_runtime_proof/index_identity.py:147` | string `provider == "unknown"` | embedding identity |
| `applications/local_workspace_application/scripts/lkw_ollama_embedding_bootstrap.py:130,185` | string `provider != "ollama"` | script guard |
| `applications/local_workspace_application/scripts/run-lkw-ask-workspace-live-proof.py:291` | string `llm_provider == "ollama"` | script branch |
| `intergrax/llm_adapters/registry/profile.py:126` | string `slug not in {"ollama","vllm","llama_cpp"}` | api_key warning only, no activation |
| `intergrax/speech_adapters/registry/profile.py:91` | string `slug == "elevenlabs"` | speech adapter, api_key check |
| `intergrax/runtime/persistence/integration_profile_wiring.py:41` | string `slug != "sqlite"` | persistence profile guard |
| `applications/local_workspace_application/scripts/run-lkw-ask-workspace-live-proof.py:293,606` | string `embedding_provider == "ollama"`, `vector_store_provider != "qdrant"` | proof script branches |
| `applications/local_workspace_application/scripts/run-lkw-background-task-proof.py:502` | string `provider != "kafka"` | proof script guard |
| `applications/local_workspace_application/workspaces/document_store_factory.py:26,41,45,57` | string `backend == "auto"`, `configured_backend in/== "mongodb"/"inmemory"` | document store backend selection |
| `applications/local_workspace_application/host/settings.py:238,240,712` | string `document_store_backend in {"auto","mongodb","inmemory"}` / `== "inmemory"` | settings validation |
| `applications/local_workspace_application/host/settings.py:292,308,334` | string `backend_id ==` chain | "otlp", "elasticsearch", "sentry" |
| `applications/local_workspace_application/serving/workspace_routes.py:542` | string `settings.document_store_backend == "auto"` | route-level backend check |
| `applications/local_workspace_application/serving/sentry_proof_routes.py:80` | string `config.backend_id != "sentry"` | proof route guard |

## Drift check

`uv run python scripts/maintenance/check_arch_freeze_manifest_drift.py check --root .`: "OK: the final manifests of G2 aabbddf4e70cf9c4dc0e5526359434069af06b2d match the HEAD tree".

No row verdict is given here.
