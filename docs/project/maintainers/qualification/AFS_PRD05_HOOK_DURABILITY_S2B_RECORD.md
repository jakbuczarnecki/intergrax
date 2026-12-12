# AFS-PRD05 hook durability, S2b and IG-F01 re-entry record

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md
Item: AFS-W2-03. Base SHA: 609ff979b (development). Tests only; no product defect found, no product code changed.

## 1. hook_error / hook_timeout durable read-back (EDER-D-0318)

Background: PROD_Q_R1_R7_PREREQUISITE_CONSOLIDATED_ACCEPTANCE_01.md section A.10.

- Node: `tests/unit/runtime/middleware/test_hook_runtime_guard_error_timeout_durable.py::test_hook_error_and_timeout_durable_after_store_reopen[error|timeout]`.
- Path: real `invoke_guarded_hook` -> `RuntimeEventBus` with `ValidatingEvidencePersistencePort` over a `SQLiteRuntimeEventStore` file (the hook_blocked durable test uses the same bus and port over the in-memory store). A real exception and a real `asyncio.wait_for` timeout trigger the failure. The store is then reopened as a new instance on the same file.
- Checked: one event, kind `platform.hook.hook_error` / `hook_timeout`, run_id, task_id, execution_id, full schema guard, typed payload (`violation_kind`, hook_name, phase), persisted tenant scope `""` (read by SQL; the same scope the hook_blocked test reads), no rows for another tenant.
- RED (`_emit_hook_violation` kind map changed so error and timeout emit hook_blocked): both cases fail, `assert 'platform.hook.hook_blocked' == 'platform.hook.hook_error'` (and `..._timeout`). Restored; GREEN.

## 2. S2b same-process strict reopen after close (EDER-D-0327 as well)

Background: PROD_Q_R1_R7_Q_C_PACKAGE_D_INDEPENDENT_ACCEPTANCE_READINESS.md section 5.8.

Existing tests checked: `test_dim13_recovery_reopen_rejected_after_drain` (bind level, begin_drain then `admission_bind_mode="reopen"`), DIM14-03 (stop plus simulated process restart), DIM16-07 and F02-09 (HTTP after close, no strict reopen). None does close() then `open_strict_production_serving_session` in the same process without a restart, so one test was added.

- Node: `tests/qualification/prod_q/test_afs_prd05_s2b_same_process_strict_reopen_after_close.py::test_afs_prd05_s2b_immediate_strict_reopen_after_close_is_refused`.
- Checked: after `session.close()` the second `open_strict_production_serving_session` on the same adapter raises `StrictProductionServingLauncherError` ("serving unit attestation failed"); `deploy_and_activate` is never called; the production slot is released; unit admission stays closed; the serving pointer and active revisions are unchanged.
- RED limit: with the two attestation liveness checks in `attest_serving_unit` disabled, the open still fails, but with `VenvBundleColocatedDeploymentError: serving execution admission already authorized for unit` (a second guard), so the test fails on the error type. Disabling only the `is_live` check left the test green (the lifecycle-state check covers it). The refusal is therefore defended in depth; the test pins the attestation refusal path, not the second guard alone.

## 3. IG-F01 HTTP-level re-entry (EDER-D-0380)

- Node: `tests/qualification/prod_q/test_afs_prd05_ig_f01_http_reentry_dispatch_denied.py::test_ig_f01_http_request_reentry_same_invocation_second_dispatch_denied`.
- Path: real strict ASGI harness (`strict_http_qualification_asgi_lifespan`, authenticated POST, 200). The patched inner execution enters the sanctioned external-work adapter twice with the same canonical invocation. First entry used; second denied with `dispatch_not_admitted`; fake provider `create_calls == 1`; no outcome recorded.
- RED (the `EQUIVALENT_NOOP` denial in `GovernedProviderInvocationDispatchGate.dispatch_after_intent_persisted` disabled): second entry is used, `assert True is False`. Restored; GREEN.
- Limit: the re-entry is driven by the patched inner delegate, not by product code that re-enters on its own, because no product surface re-enters a run inside one request. No product code added. Duplicate-POST idempotency (EDER-D-0296) is not covered and not added (Operator decision).

## Result

Final run (once, after the package): the three new test files (4 cases) plus `tests/unit/runtime/middleware/test_hook_runtime_guard.py`: 15 passed. SHA: see the PR head commit.

## Limits

No freeze status, EDER register, roadmap or governance file changed. SQLite store only (no other durable adapter). Tenant scope for hook events is `""` because hook events carry no tenant in this path.

## Correction 2026-12-12 (tenant scope of hook events)

The statements above that the persisted tenant scope of hook events is `""` ("persisted tenant scope `""`" in section 1 and "Tenant scope for hook events is `""` because hook events carry no tenant in this path" under Limits) described a defect (A4-006), not a contract. `_emit_hook_violation` did not pass a tenant to `build_platform_signal_event`, so `platform.hook.*` events were stored without tenant scope and tenant-scoped reads could not find them. AFS-W2-09 (PR 1667, third revision) passes `ctx.subject.tenant_id`: hook events are persisted under the hook context's tenant. The error/timeout and hook_blocked durable tests now use a context with a real tenant and assert that the row is stored under it, that tenant `""` returns nothing and that another tenant returns nothing. A hook context with no subject tenant still yields a tenantless event (nothing is invented). The sections above are otherwise unchanged.
