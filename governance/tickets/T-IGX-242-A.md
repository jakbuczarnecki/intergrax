# T-IGX-242-A | Repair two test regressions left by #1059 and #1062

Mandate: governance/mandates/M-000.yaml
Implementer session: local_811a404c-48a5-415d-8508-2983b6ffc8d4

## Scope

Operator order (English rendering): "Yes, fix them" - the two regressions found on `development` after #1059 and
#1062.

- #1059: host composition now passes `tenant_id` to the optional LLM resolver; three test stubs did not accept it
  (10 failing tests).
- #1062: the Nexus task handler is refused without an idempotency ledger; the in-process eager lab worker passed
  none, so queued runs ended `failed`. The eager worker now passes the caller's ledger or an in-memory one. The
  strict out-of-process path is unchanged and still requires a durable ledger.

## Test contract

- `uv run pytest tests/unit/applications/test_ten_02_composed_host_tenant_isolation.py tests/unit/runtime/sandbox/test_rw_tenant_hosted_session_per_tenant.py tests/unit/tools/providers/test_rw_tenant_storage_workspace_keys.py`
- `uv run --with celery pytest tests/integration/applications/test_unified_execution_entry_j3.py tests/unit/applications/test_fc2_queue_worker_fail_closed.py tests/unit/queueing/test_arch_freeze_076_b_out_of_process_queue.py tests/unit/queueing/test_arch_freeze_076_f_worker_idempotency_topology.py tests/unit/runtime/long_running/test_pba_fix_a_checkpoint_port_consumption.py`

## Write set

- `governance/tickets/T-IGX-242-A.md`
- `intergrax/applications/_shared/queue_worker_wiring.py`
- `tests/integration/applications/test_unified_execution_entry_j3.py`
- `tests/unit/applications/test_ten_02_composed_host_tenant_isolation.py`
- `tests/unit/runtime/sandbox/test_rw_tenant_hosted_session_per_tenant.py`
- `tests/unit/tools/providers/test_rw_tenant_storage_workspace_keys.py`

## Out of scope

- `test_worker_checkpoint_resume_via_queue_payload` (long-running notification channel): fails before #1062 too.
- Handlers in `testing_support/` (outside M-000 paths); not verified.
- Merge.

## Lifecycle state

quality_gate

## Review
