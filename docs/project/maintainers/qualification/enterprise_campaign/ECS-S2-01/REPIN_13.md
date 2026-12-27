# ECS-S2-01 re-pin RP13 - ledger rows for the run-tenant tool binding delta

Made by the implementer of ECS-S5-42-REC. This is not an independent verification and not an acceptance.
No gate assertion, tolerance, known-pending set, window base, comparison logic, classifier source or
`COMPAT_EXACT_DELTA.json` changed. One test helper changed: `_without_p27_rows_for` in
`test_roadmap_replay_x_row_head_freshness.py` now also drops RP13 rows that re-pin a batch path, as it already does for
RP11 and RP12 rows (no assertion changed).

## Rows

Module: `tests/qualification/roadmap_replay_x/_ecs_s2_01_rp13_prod_delta.py`.
Row head: `7ef26c3072889f451f265037e30be9e0e720f1a9`.
Paths: `git diff --name-only 10a57c75e7 7ef26c3072 -- intergrax agents applications` (49; the ledger counts
application test files). `120b41a11f` is the
development commit of PR 2357, merged in by `0c66c7aa1d`; no ledger here had rows for its paths.

| Path | Causing commits |
|---|---|
| `applications/local_workspace_application/background_ingest/handler.py` | `7ef26c3072` |
| `applications/local_workspace_application/model_runtime_proof/stages.py` | `7ef26c3072` |
| `applications/local_workspace_application/serving/tenant_authority.py` | `957008431c`, `7ef26c3072` |
| `applications/local_workspace_application/serving/workspace_routes.py` | `7ef26c3072` |
| `applications/local_workspace_application/tests/serving/test_lkw_technical_account_identity.py` | `957008431c`, `7ef26c3072` |
| `applications/local_workspace_application/workspaces/ask_service.py` | `7ef26c3072` |
| `applications/local_workspace_application/workspaces/document_indexing.py` | `7ef26c3072` |
| `applications/local_workspace_application/workspaces/hybrid_ask_execution.py` | `7ef26c3072` |
| `intergrax/agents/authoring/acp_run.py` | `957008431c` |
| `intergrax/agents/persistence/declarative_run_binding.py` | `957008431c` |
| `intergrax/contracts/agent_run.py` | `957008431c` |
| `intergrax/contracts/request_identity_spine.py` | `957008431c` |
| `intergrax/integrations/_shared/cloud_task_queue.py` | `120b41a11f` |
| `intergrax/runtime/nexus/agents/acp_uaep_shim.py` | `957008431c` |
| `intergrax/runtime/nexus/agents/catalog_declarative_invoker.py` | `957008431c` |
| `intergrax/runtime/nexus/agents/runtime_request_bridge.py` | `957008431c` |
| `intergrax/runtime/nexus/tools/invoker.py` | `3d1ab6d167` |
| `intergrax/tools/core/run_tenant_handler.py` | `120b41a11f`, `3d1ab6d167` |
| `intergrax/tools/execution_models.py` | `3d1ab6d167` |
| `intergrax/tools/providers/cost/handlers.py` | `76c5b8fffa`, `3d1ab6d167` |
| `intergrax/tools/providers/cost/service.py` | `3d1ab6d167`, `3946f35c86` |
| `intergrax/tools/providers/eval/handlers.py` | `120b41a11f` |
| `intergrax/tools/providers/hitl/contracts.py` | `76c5b8fffa` |
| `intergrax/tools/providers/hitl/handlers.py` | `76c5b8fffa` |
| `intergrax/tools/providers/hitl/service.py` | `76c5b8fffa`, `3d1ab6d167` |
| `intergrax/tools/providers/interaction/handlers.py` | `120b41a11f` |
| `intergrax/tools/providers/memory/handlers.py` | `3d1ab6d167` |
| `intergrax/tools/providers/memory/service.py` | `76c5b8fffa`, `3d1ab6d167` |
| `intergrax/tools/providers/message_bus/handlers.py` | `120b41a11f` |
| `intergrax/tools/providers/notify/handlers.py` | `120b41a11f` |
| `intergrax/tools/providers/platform/handlers.py` | `76c5b8fffa` |
| `intergrax/tools/providers/platform/service.py` | `3d1ab6d167`, `957008431c` |
| `intergrax/tools/providers/rag/USAGE.md` | `120b41a11f` |
| `intergrax/tools/providers/rag/graph_maintenance_handler.py` | `120b41a11f` |
| `intergrax/tools/providers/rag/graph_maintenance_service.py` | `120b41a11f` |
| `intergrax/tools/providers/rag/handler.py` | `120b41a11f` |
| `intergrax/tools/providers/rag/index_lifecycle_handler.py` | `120b41a11f` |
| `intergrax/tools/providers/rag/ingest_handler.py` | `120b41a11f` |
| `intergrax/tools/providers/rag/ingest_job_handler.py` | `120b41a11f` |
| `intergrax/tools/providers/rag/ingest_job_service.py` | `120b41a11f` |
| `intergrax/tools/providers/rag/ingest_service.py` | `120b41a11f` |
| `intergrax/tools/providers/rag/lifecycle_handler.py` | `120b41a11f` |
| `intergrax/tools/providers/rag/list_collections_handler.py` | `120b41a11f` |
| `intergrax/tools/providers/rag/preview_handler.py` | `120b41a11f` |
| `intergrax/tools/providers/rag/run_tenant.py` | `120b41a11f` |
| `intergrax/tools/providers/records/handlers.py` | `76c5b8fffa` |
| `intergrax/tools/providers/records/service.py` | `76c5b8fffa` |
| `intergrax/tools/registry/tenant_binding.py` | `76c5b8fffa`, `3d1ab6d167` |
| `intergrax/tools/registry/wiring.py` | `3d1ab6d167` |

## COMPAT-X line re-pins

The pinned text is unchanged; only its line moved.

| Commit | Pin |
|---|---|
| `3d1ab6d167` | `repin_pdc_x_p7_delta.json`: `invoker.py` `model_dump` 1446 to 1453 |
| `3d1ab6d167` | `repin_pdc_x_p7_delta.json`: `invoker.py` `model_dump_json` 2676 to 2683 |
| `120b41a11f` | `repin_pdc_x_p7_delta.json`: `run_tenant_handler.py` evidence line 12 to 13 |
| `957008431c` | `repin_pdc_x_p7_delta.json`: `acp_uaep_shim.py` `model_dump` 297 to 302 |
| `957008431c` | `repin_pdc_x_p7_delta.json`: `acp_uaep_shim.py` `model_validate` 319 to 324 |

## Runs

{runs}

## Known limits

- `rows_missing_for_changed_paths` still lists `intergrax/autonomous_work/worker_recovery_governed_fulfillment_composition.py`
  and `intergrax/contracts/external_operation_redrive_trusted_effect_contracts.py`. Both are old names of renamed
  modules, not changed by this package, and are in the pending set of the freshness test.

## Open, not changed by this package

- `applications/local_workspace_application/serving/fastapi_router.py:131-132`: on a host without authentication the
  run identity is built from the unverified `body.user_id`. An API-key service principal also becomes a user
  principal there.
- `intergrax/runtime/nexus/tools/nexus_execution_bound_catalog_tool_invoker.py:171`: no trusted identity source; the
  request contract carries no user or identity, so the run-tenant bound tools refuse there.
- An `AgentRunRequest` built directly, not by the runtime request bridge, has no canonical identity; the tools that
  need one refuse.
- `intergrax/runtime/task/task_run_bridge.py` `runtime_request_with_run_id` does not carry `canonical_identity`; it has
  no production caller.
- Checkpoints persisted with a user principal for a host-owned job and resumed with a service principal were not
  checked.

## Publication condition

The row head must stay reachable from `development` after publication: merge by merge commit, not squash. Otherwise
the freshness gate reports `row_head_unavailable` unless the object is present and the blob is equal.
