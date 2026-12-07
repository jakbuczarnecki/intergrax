# T-IGX-203-A | ARCH-FREEZE EX-D7-03: durable producer identity

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

## Scope

The three remaining durable queue producers set `TaskRequest.identity` from their real caller context, or fail
closed with `producer_identity_required`. No identity is minted or defaulted.

- Queued host adapter: `ExecutionRequest.user_id`, trace from `metadata["request_id"]`.
- Vendor knowledge sync: originating principal carried on the job (`origin_principal_id`, `origin_trace_id`), so
  continuation and recovery keep it; jobs without it are refused.
- `message_bus.enqueue` tool: principal of the bound governed execution task of the same tenant.

## Test contract

- `uv run pytest tests/unit/queueing/test_rw_recovery_producer_identity.py tests/unit/queueing/test_rw_recovery_producer_identity_behaviour.py tests/unit/runtime/vendor_knowledge`

## Write set

- `intergrax/runtime/task/queued_host_task_execution_adapter.py`
- `intergrax/runtime/vendor_knowledge/sync_jobs.py`
- `intergrax/runtime/vendor_knowledge/sync_task.py`
- `intergrax/tools/providers/message_bus/service.py`
- `tests/unit/queueing/test_rw_recovery_producer_identity.py`
- `tests/unit/queueing/test_rw_recovery_producer_identity_behaviour.py`
- `tests/unit/runtime/vendor_knowledge/test_sync_convergence.py`
- `tests/unit/runtime/vendor_knowledge/test_sync_jobs.py`
- `tests/unit/runtime/vendor_knowledge/test_sync_runtime.py`
- `tests/unit/runtime/vendor_knowledge/test_sync_task.py`
- `tests/unit/runtime/vendor_knowledge/test_sync_worker.py`
- `governance/tickets/T-IGX-203-A.md`

## Out of scope

Binding a governed task for further tool call paths, register status changes, merge.

## Lifecycle state

quality_gate

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.
