# ECS-S2-01 re-pin RP13 - ledger rows for the run-tenant tool binding delta

Made by the implementer of ECS-S5-42-REC. This is not an independent verification and not an acceptance.
No gate assertion, tolerance, known-pending set, window base, comparison logic or classifier source changed. The
COMPAT-X inventory pins were re-pinned by scope extension (section "COMPAT-X inventory re-pin"). One test helper changed: `_without_p27_rows_for` in
`test_roadmap_replay_x_row_head_freshness.py` now also drops RP13 rows that re-pin a batch path, as it already does for
RP11 and RP12 rows (no assertion changed).

## Rows

Module: `tests/qualification/roadmap_replay_x/_ecs_s2_01_rp13_prod_delta.py`.
Row head: `b6e8c0931ca81d6b3720e01240f9d4bcc2617b43`.
Paths: `git diff --name-only 10a57c75e7 b6e8c0931c -- intergrax agents applications` (54; the ledger counts
application test files). `120b41a11f` is the
development commit of PR 2357, merged in by `0c66c7aa1d`; no ledger here had rows for its paths.

| Path | Causing commits |
|---|---|
| `applications/local_workspace_application/background_ingest/handler.py` | `7ef26c3072` |
| `applications/local_workspace_application/model_runtime_proof/stages.py` | `7ef26c3072` |
| `applications/local_workspace_application/serving/tenant_authority.py` | `957008431c`, `7ef26c3072` |
| `applications/local_workspace_application/serving/workspace_routes.py` | `7ef26c3072` |
| `applications/local_workspace_application/tests/model_runtime/test_model_runtime_proof.py` | `b6e8c0931c` |
| `applications/local_workspace_application/tests/serving/test_lkw_technical_account_identity.py` | `957008431c`, `7ef26c3072` |
| `applications/local_workspace_application/tests/workspaces/test_ask_workspace_contract.py` | `b6e8c0931c` |
| `applications/local_workspace_application/tests/workspaces/test_connected_source_materializer.py` | `b6e8c0931c` |
| `applications/local_workspace_application/tests/workspaces/test_hybrid_ask_execution.py` | `b6e8c0931c` |
| `applications/local_workspace_application/tests/workspaces/test_managed_workspace_api.py` | `b6e8c0931c` |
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
| `3d1ab6d167` | `repin_pdc_x_p7_delta.json`: `execution_models.py` `model_dump_json` 79 to 82 |

## COMPAT-X inventory re-pin

PR 2357 (`120b41a11f`, merged in by `0c66c7aa1d`) adds two candidates. Measured in a fresh process with the unchanged
classifier at `c5ebb39363` and `94d271afc2`; both are attributed to group `G-120b41a11` in `repin_pdc_x_p7_delta.json`.

| Candidate | Kind |
|---|---|
| `shim.intergrax.tools.providers.rag.run_tenant.py` | `compat.shim` heuristic hit, `TRANSLATION_ONLY` |
| `wire:intergrax/tools/core/run_tenant_handler.py:module_level:model_dump:1` (line 65) | `wire.persistence` |

| Counter | Before | After |
|---|---|---|
| raw candidates | 7640 | 7642 |
| remainder | 7639 | 7641 |
| semantic surfaces | 2133 | 2134 |
| legacy-projected surfaces | 2036 | 2037 |
| exclusions | 5507 | 5508 |
| `compat.shim` | 528 | 529 |
| remainder fingerprint | `9f3d067b...b7a5b6` | `51b00914...fb4f` |

**The shim hit was accepted by the Operator by name on 2026-12-27 (OPD-139), after the independent confirmation in
`INDEPENDENT_SHIM_CHECK_RUN_TENANT.md`.** The signal is the word `adapter` on
line 11 of `run_tenant.py` (import of `effective_wiring_for_request` from `invocation_wiring_adapter`); the module is
new code and keeps no old name or path alive. Files changed: the delta fixture,
`accepted_shim_delta_replay_x_05549f9.json`, `COMPAT_EXACT_DELTA.json` (`later_membership`), `EVIDENCE.md`, the
reconciliation constants, and the id-exact test literals (group list, 32 to 33 hits, +30 to +31 shim candidates,
`_REVIEWED_LATER_ADDED` and its count 28 to 29). The `counts` block of `COMPAT_EXACT_DELTA.json` is left as the P126 re-pin left it.

## Runs

Reported by the implementer; the orchestrator read the result lines of the last run only.

| Run | Result | Time |
|---|---|---|
| Changed-area unit tests after the call-site types (`rp13-c-callsites`, with an `ollama` stand-in) | 2 failed (see "Failures not caused by this package"), 1789 passed | 240.50 s |
| COMPAT-X and TRACE-X group at `b02f9308db` | 21 failed, 281 passed | 1031.27 s |
| Same group on the code of `4facb14c9a` | 16 failed, 286 passed | 1521.40 s |
| The 21 failed nodes at `9e298d602e` | 21 passed | 197.89 s |
| Whole group at `9e298d602e` | 2 failed, 300 passed | 1197.42 s |
| The two affected files at `a41b099084` | 39 passed | 23.75 s |
| Replay group 1 and `rp4_pin_negatives` at `a41b099084` | 390 passed | 137.89 s |
| Row head freshness file at `a41b099084` | 16 passed | 2355.78 s |

The whole COMPAT-X group was not repeated after the test-data fix `a41b099084`. Tests that need `ollama`, `bs4` or
`psycopg` failed or errored on the missing package where no stand-in was used.

## Known limits

- `rows_missing_for_changed_paths` still lists `intergrax/autonomous_work/worker_recovery_governed_fulfillment_composition.py`
  and `intergrax/contracts/external_operation_redrive_trusted_effect_contracts.py`. Both are old names of renamed
  modules, not changed by this package, and are in the pending set of the freshness test.

## Failures not caused by this package

- `applications/local_workspace_application/tests/workspaces/test_vendor_knowledge_cross_provider_e2e.py`:
  `test_cross_provider_three_mode_e2e` and
  `test_graph_calendar_application_lkw_e2e_preserves_primary_and_snapshot_lifecycles`
  (`connected_source_sync_vendor_failed`). The same two fail on the code of `4facb14c9a`.

## Open, not changed by this package

- `model_runtime_proof/stages.py` passes `new_run_id()` as `task_id`, which `Task` refuses, so
  `run_tool_call_and_execution` fails at `Task` construction. It predates this package; the new call-site test replaces
  `new_run_id` in the module to reach the identity assertion.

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
