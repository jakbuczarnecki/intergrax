Specification: docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md

# II-HW-F - tool tenancy (phase A candidate)

State: candidate. Tests are written and imported, **not executed**. No PASS or
qualification is claimed.

Fixed handlers are `RunTenantScopedToolHandler` and call a `_for_run` entry point:
`tenant_id` may only agree with the run tenant and is filled from it when empty; a
missing run tenant is refused before the store is touched. A `user_id` that is
bound must be the canonical request identity (`require_run_principal`). The
in-process service functions are unchanged. Helpers:
`intergrax/tools/registry/tenant_binding.py`. Tests:
`tests/unit/tools/providers/test_run_tenant_binding.py`.

Paths below are under `intergrax/`; `tp/` is `tools/providers/`.

| Tool | Fact (file:line) | Result |
|---|---|---|
| `message_bus.enqueue` | the producer identity requires `task.tenant_id == tenant_id` of the governed task (`tp/message_bus/service.py:50-54,76`) | already bound |
| `message_bus.get_status`, `get_result`, `cancel`, `list_tasks`, `purge_completed` | the argument went into `TaskHandle.tenant_id` or the bus call; the broker queue selects rows by it (`queueing/providers/broker_task_queue_base.py:66-140`) | fixed (`tp/message_bus/service.py:149-180`) |
| `notify.send`, `send_batch`, `schedule`, `list_scheduled`, `cancel_scheduled`, `dispatch_due` | the argument went to the channel message and the scheduler store | fixed (`tp/notify/service.py:209-240`) |
| `cost.get_run_budget` | the argument selected the tenant budget envelopes (`tp/cost/service.py:37-68`) | fixed (`tp/cost/service.py:147`) |
| `cost.check_quota` | `scope_id` selects a wired quota; `ResourceQuota` states no scope kind (`runtime/architecture/cost_quota.py:27-31`) | decision needed |
| `cost.forecast_spend` | no tenant argument; returns every wired envelope (`tp/cost/service.py:95`) | decision needed |
| `platform.get_secret`, `put_secret`, `delete_secret` | path is scoped by the wired tenant (`tp/platform/service.py:49`) | already bound |
| `platform.evaluate_feature_flag` | tenant and user went to the tenant-scoped backend | fixed (`tp/platform/service.py:195`) |
| `memory.semantic_search` | the LTM branch checked the user; the episodic branch passed `user_id` to a store that filters by it (`memory/stores/in_memory_session_turn_index_store.py:70,75`) | fixed (`tp/memory/service.py:237`) |
| `rag.retrieve`, `preview_retrieval` | a foreign tenant got its own tenant-scoped store (`tp/rag/scope.py:65`) | tenant fixed (`tp/rag/service.py:355`, `preview_service.py:29`) |
| same, `user_id` | only a narrowing metadata filter inside the tenant (`tp/rag/service.py:291`); omitting it already returns more | no change |
| `rag.ingest_document` | tenant and owner were written from arguments and `metadata` | fixed (`tp/rag/ingest_service.py:116`) |
| `rag.schedule_ingest_job` | tenant, owner and `meta.*` went into workflow parameters; an explicit `idempotency_key` could match another tenant's active run | fixed, key namespaced by tenant (`tp/rag/ingest_job_service.py:128`) |
| `rag.schedule_graph_maintenance_job` | same for tenant and `idempotency_key` | fixed (`tp/rag/graph_maintenance_service.py:106`) |
| `rag.search_by_metadata` | tenant from the argument or from `filters`; empty meant unfiltered | fixed (`tp/rag/index_lifecycle_service.py:240`) |
| `rag.purge_collection` | argument passed to the store purge and graph purge; empty meant no tenant | fixed (`tp/rag/index_lifecycle_service.py:250`) |
| `rag.list_documents`, `get_document`, `check_index_status` | no tenant argument (`tp/rag/index_lifecycle_service.py:32,66,109`); store scoping to the run tenant is not checked | decision needed |
| `vector_store.*` | `tenant_id` is in the contracts but never selects data; the wired manager does (`tp/vector_store/service.py:25-81`). Store against run tenant is not checked | no change |
| `codecraft.*` | tenant from the sandbox binding; a foreign caller or run tenant is refused (`runtime/codecraft/ownership.py:63-90`; `runtime/codecraft/orchestrator.py:123,189,481,519`; `tp/codecraft/service.py:105,147,229`) | already bound |
| `collaboration.*` | `user_id` is the mailbox, calendar owner or directory user passed straight to the suite (`tp/collaboration/service.py:44-140`); no tenant argument | decision needed |
| `eval.record_observation`, `list_observations`, `summarize_release`, `compare_releases`, `export_observations`, `judge`, `trajectory` (recording) | the registry had no tenant scope in the tools; `OnlineEvaluationObservation.tenant_id` and `TenantScopedOnlineEvaluationRegistry` already exist | fixed, no schema change (`tp/eval/service.py:207-255`, `judge.py:68`, `trajectory.py:72`) |

## Behaviour changes

- Eval tools no longer see observations without a `tenant_id` (written by trusted
  in-process callers or before this change). A registry that cannot be scoped, or
  is bound to another tenant, is refused.
- A host that wires no `request_identity` (including a preset
  `config.tool_registry`) is refused when a call carries `user_id` for ingest,
  ingest scheduling or a feature flag, and on every `memory.semantic_search`.
  `agents/local_indexer` passes the run's `user_id` to ingest, so it needs a
  canonical identity.
- An explicit idempotency key is stored and returned as
  `<len>:<tenant>:<key>`.
- `rag.purge_collection` and `rag.search_by_metadata` without a tenant now mean
  the run tenant.

## Decisions needed

1. `collaboration.*`: may `user_id` name a mailbox or directory user other than
   the run user, and under which grant. Recommendation: writes (`send_mail`,
   `reply_message`, `create_event`) only as the run user; reads by explicit grant.
2. `cost.check_quota` / `forecast_spend`: add a scope kind to `ResourceQuota` and
   filter quotas and envelopes to the run tenant (`runtime/**`).
3. Store-level reads and deletes without a tenant argument (`rag` document tools,
   `vector_store.*`): require the wired store's `bound_scope` to equal the run
   tenant.

## Not verified

- Whether queue backends other than the broker base isolate `task_id` by tenant.
- `rag.ingest_document` and `schedule_ingest_job` read any local `source_path`;
  this is not a tenant argument and was not changed.
- `memory.read`, `write`, `list_keys`, `search`, `delete_key` were not surveyed.
