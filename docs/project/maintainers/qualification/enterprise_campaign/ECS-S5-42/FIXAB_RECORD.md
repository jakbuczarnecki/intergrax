# ECS-S5-42-FIXAB: last small repairs before the candidate pin

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`. Sets no qualification status.

## FIXD-H5: dashboard reads without a tenant

Defect: `/ops/dashboard/unified` and `/governance` answered an authenticated caller with no tenant.
Fix: both require a verified tenant (`resolve_read_tenant_id`, renamed from `_resolve_tenant_id`, fail-closed). `/health` returns only status and host id and stays open; a test holds that.
Behaviour change: a tenantless service key gets 403, a call without identity 401, also on hosts that wire no harness identity. The one existing test that read the dashboard without a key now sends one; its assertions are unchanged.
Red: 10 failed. Green: new `test_product_observability_dashboard_routes.py`.
Not changed: a caller of a foreign tenant is not refused, and the diagnostics pane counts the host tenant's problems.

## FIXW-LIMIT-PUBLIC: decision checkpoints left in `public`

Fix: `open_postgresql_decision_checkpoint_store` runs the unread-public-rows check for `decision_checkpoints` (shared function `unread_public_tables`). `runtime/execution` is unchanged. The unreadable-table warning now names the risk and the remedy.
Behaviour change (upgrade note): with rows in `public.decision_checkpoints` and another schema the store now refuses to open; `acknowledge_unread_public_rows=True` accepts it.
Red: 4 failed. Green: `test_postgresql_checkpoint_schema.py`.
Not covered: code that constructs `PostgreSQLDecisionCheckpointPersistence` directly; no live PostgreSQL.

## MongoDB sorted paging with a null or missing sort value

Defect: the keyset filter compared with `$gt`/`$lt` against null, which a server matches to nothing, so rows were skipped. The null order of the shared helper was already the server's (FIXY_RECORD.md corrected).
Fix: after a null, ascending takes `$ne: null`; descending past a value also takes the null and missing rows. Cursor format and page order unchanged. The test fake now models the server's null order and comparisons. The `query` contract states the tie order.
Red: 15 MongoDB cases and 1 expected-filter assertion failed. Green: `test_sort_ties.py`, `test_mongodb.py`, contract test.
Not proven: no live MongoDB. Different non-null BSON types under one sort path are still not paged completely.

## AUDC-OBS-CONTEXT-HOOK: not changed

`intergrax/runtime/nexus/context/context_manager.py` was reserved for a parallel task.
From the code: the write can follow the after-hook. What is written before it is only the existing or an empty shared context (`ensure_shared_context`), with no node output.
Proposed change: read with `get_or_create_shared_task_context` inside the async engine path and call `ensure_shared_context` after the after-hook; test that a blocking after-hook leaves no shared context. The TRACE-X registry pins a line of that file and must follow.
Consequence today: a blocked build leaves the initialized shared context in task metadata; no bundle is returned.

## AUDC-OBS-PROOF-TYPEERROR

Defect: any `TypeError` from worker construction counted as the injected failure.
Fix: the proof raises `InjectedWorkerConstructionFailure(TypeError)` and the evidence reader requires that type name (diagnostics keep the type name, not the message). The constructor seam test now expects the exact new type.
Red: 1 failed (a plain `TypeError` was accepted). Green: both cases.
Not proven: the DG-001 live proof was not run.

## FIXX-FLAKY-WALLCLOCK

Fix (tests only): the queue-wait test uses a frozen monotonic clock with a 0.5 s budget and waits until the holder is inside the tool. The inter-attempt test uses a clock that advances only in the backoff (replaced by a stand-in) and also asserts the backoff is cut to the remaining 60 s. Earlier assertions are kept; one call-count assertion is added.
No red run: the failure needs load. Not proven under the load that produced it.

## Checks

- Dependent files: test files found by `git grep -l` on the changed symbols, plus 9 qualification files that pin paths of changed files; run with `igx_bounded.py` (results in the commit report).
- Importers of the in-memory store alone were not run: its code is unchanged and `contracts/document_store.py` changed in a docstring only.
- Integration tests with live services and whole tiers were not run.
- `ruff check`: clean; two findings already present in the batch A tool-life file were fixed because the commit hook refuses them (import order, `datetime.UTC`). `ruff format --check`: clean; the commit hook made `contracts/document_store.py` be reformatted (line joins outside the docstring, no code change). `pyright`: errors on changed lines are two re-indented `invoke` calls in the batch B test (test double type, as in its neighbours).
