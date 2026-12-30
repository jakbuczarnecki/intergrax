# ECS-S5-42 independent check of FIXE and FIXF

Written by an AI session that did not author the change; not an external audit.

## Subject

- `git diff 99e507d2af b56cb484e4`, checked at `b56cb484e4ed0977f98d207aad719c91a951172a`, branch `ecs-s5-42-fixfv`.
- Batch A: legal LLM selection from the documented settings; package extras of the applications; `uv.lock`.
- Batch B: `DocumentStoreTaskWorker`, `claim_pending` and `recover_interrupted_running` limited to one tenant; bound in
  vendor knowledge sync and in the LKW host.

## Verdicts

- Batch A (legal selection, extras, lock): CONFIRMED. The explicit legal setting wins, an unset one changes nothing,
  no provider is chosen by default, the lock changed in dependency edges only, and each claim is held by a test that
  fails without it.
- Batch B (tenant-bound queue worker): CONFIRMED WITH FINDINGS. The bound claim and the bound recovery work and the
  LKW factory host is bound. The host as a whole is not limited to its tenant at startup (V1), the recovery list
  residual is real (V2), and parts of the change are held by no test (V4).

## Findings

### V1 (MEDIUM, older than this diff): LKW startup ingestion recovery fails and requeues other tenants' operations

- `local_workspace_application/workspaces/ingestion_recovery.py:41` (`recover_all`) reads
  `scan_active_ingestion_locators` (`workspaces/repository.py:2470`), one global partition with no tenant filter.
  `serving/workspace_routes.py:936` attaches the service on every host and
  `ManagedWorkspaceSyncRuntime.start` (`workspaces/sync_runtime.py:115`) runs it.
- Scenario: two tenant-bound, fail-closed hosts on one durable store. Tenant B has an ingestion in `PROCESSING`. Host A
  starts (or restarts). B's operation is written `failed` / `interrupted_by_host_restart`, B's source goes to `ERROR`,
  and the locator is deleted, although B's host is still working on it. For `ACCEPTED` / `QUEUED` operations of B,
  host A calls `reconcile_workspace` for B, resolves B's input with its own resolvers and enqueues B's job (by reading,
  not run). Malformed locators of any tenant are deleted too.
- Probe, factory-built fail-closed host (`lkw-test-tenant`), a `PROCESSING` operation of `another-tenant` seeded,
  `runtime.start()`: result `failed interrupted_by_host_restart`, locators left 0. The probe file was removed.
- Binding the queue worker does not cover this path. It is the same class and precondition as X1, but needs no claim
  race: every restart does it. No register row names it.

### V2 (MEDIUM, row FIXF-RECOVERY-LIST, confirmed): the recovery list leaves the worker unbound

- `workspaces/sync_runtime.py` `_worker_tenant_id`; `serving/workspace_routes.py:714-724`.
- Wider than the row title says: the unbound worker claims and recovers the rows of every tenant of the store, not only
  of the listed ones, so an unlisted third tenant's folder job can fail as well.
- `LOCAL_WORKSPACE_SLACK_TENANT_ID` is added to the list even when the bootstrap list is set, although the connected
  source host bundle then ignores the Slack mapping (`workspaces/connected_source_host_wiring.py:214`).

### V3 (LOW): a tenant id containing `:` defeats the prefix for the shorter tenant

- `intergrax/queueing/providers/document_store/document_store_task_queue.py:810` and `:1403`. The prefix of tenant `a`
  is `a:`, which also matches the rows of tenant `a:b`; those sort before `a:dstq_...`.
- Probe: with 1024 pending rows of `a:b`, the bound claim of `a` returns nothing (1023: one row). With 500 running rows
  of `a:b`, the bound recovery of `a` returns nothing (499: one row). The rows of `a:b` are not touched.
- The record says foreign rows "do not use up the bounded pending scan"; for such ids they do. No validator forbidding
  `:` in a tenant id was found (`normalize_tenant_scope_id` only strips).

### V4 (LOW): parts of the change are held by no test

Mutations m4, m5, m6 and m9 below survive: the prefix of the recovery query, both exact tenant comparisons, and the
binding of the vendor knowledge worker can each be removed with the chosen tests green. The record says the prefix
scan was tested with 1100 foreign rows; that is the pending scan only.

### V5 (LOW, older than this diff): the DynamoDB document store cannot serve the claim

`intergrax/integrations/_shared/p2/clients.py:38` (`DynamoDBDocumentStore.query`) takes `limit` and `row_key_prefix`
only. `claim_pending` passes `cursor` and the delayed promotion passes `row_key_upper_bound`, so by reading both raise
`TypeError` on this store. The bound recovery passes only supported arguments. Not run.

### V6 (INFO)

- `_promote_due_delayed` (`document_store_task_queue.py`, about line 1067) has no tenant: a bound worker deletes the
  delayed index row of another tenant and writes its pending index row (without the delayed row's stamp). Nothing is
  claimed or settled. The record states the promotion stays shared.
- A tenant id with surrounding whitespace is claimed by no bound worker (probe: 0 for `a` and for `" a "`). The LKW
  binding and the vendor runtime strip the id, so neither reaches this. A bound worker built directly with a padded id
  is accepted and claims nothing.

## Answers

1. Queue: a bound worker claims, recovers, fails, requeues and dead-letters only rows whose stored tenant equals its
   tenant; case differs means a different tenant in every implementation read. It does remove other tenants' delayed
   index rows (V6). Host startup: yes, another tenant's operations are changed (V1; V2 for the recovery list).
   `row_key_prefix` by implementation, all literal and case-sensitive: in-memory and PostgreSQL (shared Python helper,
   `startswith`), MongoDB (`re.escape`, anchored), Cassandra (range `prefix` to `prefix + U+FFFF`), DynamoDB
   (`begins_with`, but V5), vendor knowledge namespaced store (passes it through). None treats `%`, `_` or regex
   characters as wildcards. Read, not run against a server. Test doubles under `tests/` were not reviewed.
2. Unbound: no change. Without a tenant the prefix is `None` and both comparisons are skipped. `claim_pending` callers
   that already passed a tenant now query by prefix; the row key is built from the same tenant value.
3. Vendor knowledge: no caller legitimately served several tenants. The queue is namespaced per tenant and its
   `enqueue` refuses another tenant and another task type, so no foreign row can be there to stay unclaimed. No
   production caller of `build_vendor_knowledge_sync_runtime` was found in `intergrax/` or `applications/`.
4. `host_bound_tenant_id` is the right value: it is set only on a fail-closed posture, where the authority refuses
   other tenants. It reaches the worker of the factory-built host (test and mutation m7). Request paths into the queue
   carry the authorized request tenant. Not every durable path carries the host tenant: ingestion recovery (V1) and
   connected source recovery under V2 carry the stored record's tenant. The file watcher and the artifact retention
   sweep publish to a Kafka bus; they were not traced further.
5. Row FIXF-RECOVERY-LIST. Recommended: in `mount_managed_workspace_routes`, where `recovery_tenant_ids` is built, a
   host with a bound tenant refuses to start when the list names another tenant. That is right for a fail-closed host:
   it refuses that tenant's requests anyway, the LKW README says the Slack tenant is the `X-Tenant-Id` used on the
   host, and the bootstrap list has no documentation at all. The worker is then always bound and no tenant-set claim is
   needed. Cost: a probe with that refusal failed two nodes of `test_connected_source_host_wiring.py`
   (`..._wires_connected_source` and one `..._readiness_states` case), which compose host `lkw-test-tenant` with Slack
   tenant `tenant-a`; their fixtures must name one tenant (19 other nodes of the two files run passed). Every bootstrap
   list found in tests names one tenant. A multi-tenant bootstrap list on a host that does not fail closed stays
   possible. This repair does not close V1: recovery of ingestion needs its own tenant filter
   (`locator.tenant_id == bound tenant`, before anything is read or deleted).
6. Legal: an explicit `LEGAL_LLM_PROVIDER` wins over `INTERGRAX_LLM_*`; unset or blank falls to `INTERGRAX_LLM_*`;
   with neither, the host is refused (`LLMProviderNotConfiguredError`), so no unchosen provider is used. The case of
   the slug is still normalized. A deployment that relied on the former `ollama` default now refuses to start; this is
   documented. The legal `.env.example` sets `LEGAL_LLM_PROVIDER=ollama`, which then wins over a platform setting.
7. Extras: every added extra exists in the root `pyproject.toml`, and the dependency test derives each from the shipped
   profile. `uv.lock` changed only in dependency edges and `requires-dist` extras; no version, source or package.
   `uv lock --check --offline` passed ("Resolved 410 packages") and changed no file.
8. See the mutations.
9. The register test passed. Rows FIXD-H1, FIXE-LKW-QUEUE, FIXE-EXTRAS, FIXE-EXTRAS-OPEN and FIXF-NO-EXTRA agree with
   what was read. FIXF-RECOVERY-LIST is true but understated (V2). Its test holds the present unbound behaviour, so a
   repair changes it. The record section is true except the sentence on foreign rows (V3) and the reach of "tested
   with 1100 foreign rows" (V4). It describes queue passes only, so V1 is absent from the residuals.

## Mutations

Each was applied alone, the file restored from its original bytes, and `git diff` was empty afterwards.

| id | mutation | tests run | result |
|---|---|---|---|
| m1 | worker claims with no tenant | queue binding test | 2 failed |
| m2 | worker recovers with no tenant | queue binding test | 1 failed |
| m3 | no prefix in the pending query | queue binding test | 1 failed |
| m4 | no prefix in the recovery query | queue binding test | 6 passed: survives |
| m5 | no tenant comparison in the claim | queue binding test | 6 passed: survives |
| m6 | no tenant comparison in the recovery | queue binding test | 6 passed: survives |
| m7 | factory passes no host tenant | LKW host binding test | 1 failed |
| m8 | recovery list ignored by the binding | LKW worker binding test | 1 failed |
| m9 | vendor knowledge worker unbound | `test_sync_runtime`, `test_sync_convergence`, `test_sync_worker` | 25 passed: survives |
| m10 | platform setting beats the legal setting | legal selection test | 1 failed |
| m11 | `llm-ollama` removed from attestation_demo | dependency test, declared extras cases | 1 failed |

Baseline at the checked revision, one process: the queue binding, LKW host binding, LKW worker binding, legal
selection, application dependency and register test files: 61 passed.

## Not checked

- No container image was built; no MongoDB, PostgreSQL, Cassandra, DynamoDB, Kafka or model server was used.
- The authors' large runs were not repeated, and `test_managed_workspace_api.py` (rows FIXD-H2 and the two-tenant node)
  was not run.
- Rows FIXD-H5, FIXD-H6 and FIXE-CONTAINER-ENTRY were not re-examined.
- The legal application was not started with a real adapter.
- Applications that bind the `otel` observability backend without OTLP export were not checked for an import of
  `opentelemetry`.
- The background task proof route and the `model_runtime_proof` composition were not traced.
