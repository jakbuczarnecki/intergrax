Specification: docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md

# II-W8-02 Distributed budget enforcement

State: IMPLEMENTED in part, wired in the shared host builder, not qualified.

## What was wired before

| Piece | State |
|---|---|
| Run budget ledger | In memory by default (`create_execution_budget_ledger_factory`) |
| `DurableExecutionBudgetLedger` | Selected only where a worker root receives a `kv_store` (`worker_bootstrap.py`) or `run_budget_persistence`; a concurrent writer of the same attempt is refused (`StaleRunBudgetSnapshotWriteError`) |
| `SqliteAccountingEventLog` | A different owner (aggregate accounting), already selected by `INTERGRAX_AGGREGATE_ACCOUNTING_DB` |

## What changed

- `INTERGRAX_RUN_BUDGET_LEDGER_DB=<file>` with `compose_configured_run_budget_ledger_factory` (`budget/run_budget_ledger_selection.py`) selects the durable ledger. Unset returns `None`: defaults are unchanged.
- `SharedDurableExecutionBudgetLedger`: same ledger and same store; reads stored state before every admission and applies a mutation again after a lost compare-and-swap. Unreadable state refuses; a newer attempt fences the older one.
- `SqliteDistributedKVStore.compare_and_set` now takes the write lock before reading. Before, two processes could both succeed against the same value.

## Guarantees and limits

Hold only for several processes of one host sharing one local file, and across a restart: token, call and tool counters, child reservations and their single release, recorded cost, closure of an execution.

Not held:

- The worst case of a model call in flight (cost booking, token hold in `call_bound.py`) is process state. Processes writing the same attempt can each admit against the same remainder; the overrun is recorded and blocks later calls.
- A crash between a provider call and its settlement leaves that usage unrecorded.
- A deleted store file starts from zero in a process that opens it afterwards; processes that already hold the Run refuse.
- Several hosts: not covered. No broker or server database is added; DEC-07 is open.
- Provider quotas and load measurements of the W8-02 acceptance are not addressed.

## Host wiring

IMPLEMENTED: `build_harness_host_runtime` passes the factory as `execution_budget_ledger_factory` to the orchestration
spec; it is `None` while the setting is unset. A worker composed from the registry
(`build_worker_host_task_execution_from_registry`) selects the same file by the same setting; it wins over the
worker `kv_store` ledger. An explicitly injected factory still wins. The queue worker of `queue_worker_wiring`
runs the host's own execution and so already used the host ledger.

Open:

- `create_nexus_celery_worker_app` / `build_nexus_task_execution_registry` take no host `RunBudget` from their
  callers (the celery app has no such parameter). A ledger the host already created keeps its stored limits;
  a ledger first created in such a worker has none.
- The worker process must be given the same environment setting and reach the same file.

## Tests

`tests/unit/runtime/execution/budget/test_iis_w8_02_shared_ledger.py` (four spawned processes),
`tests/unit/runtime/execution/budget/test_iis_w8_02_worker_ledger.py` (worker root selection).
