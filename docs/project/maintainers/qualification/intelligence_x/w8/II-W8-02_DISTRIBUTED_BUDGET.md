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
- Several hosts: not covered. No broker or server database is added; DEC-07 is decided (2027-01-02, option B: one Windows host, native PostgreSQL, no broker).
- Provider quotas and load measurements of the W8-02 acceptance are not addressed.

## Host wiring

IMPLEMENTED: `build_harness_host_runtime` passes the factory as `execution_budget_ledger_factory` to the orchestration
spec; it is `None` while the setting is unset. A worker composed from the registry
(`build_worker_host_task_execution_from_registry`) selects the same file by the same setting; it wins over the
worker `kv_store` ledger. An explicitly injected factory still wins. The queue worker of `queue_worker_wiring`
runs the host's own execution and so already used the host ledger.

Worker run limits: `create_nexus_celery_worker_app(run_budget=...)` and
`build_nexus_task_execution_registry(run_budget=...)` carry the caller's `RunBudget` to an execution composed from
the registry (with an injected `host_execution` it is refused; that execution already has the host limits). The
source is the host's own, from its environment cost profile; there is no second setting. The stored ledger has no
mismatch detection (a join restores the stored limits), so with the ledger file configured a worker given no
`RunBudget` does not create a Run's ledger: `UndeclaredRunBudgetError`. `RunBudget()` declares a Run without
limits; a host whose profile has none (`build_run_budget_from_cost_profile` returns `None`) passes it explicitly.
An existing ledger keeps its limits whatever the worker passes.

Open:

- The worker process must be given the same environment setting and reach the same file.

## Tests

`tests/unit/runtime/execution/budget/test_iis_w8_02_shared_ledger.py` (four spawned processes),
`tests/unit/runtime/execution/budget/test_iis_w8_02_worker_ledger.py` (worker root selection).

## Children of a wired port inside a run

The catalog-tool and delegated-subtask ports use their own ledger (given or built from `run_budget`) only for a
call without an active parent budget. Inside a run the child is charged to the run. Test:
`tests/unit/applications/_shared/test_iis_w8_02_child_wiring_run_ledger.py`.

Open: a `ledger=` injected directly into `ChildExecutionRunner` or `child_execution_work_port` still overrides the
parent's ledger. Existing tests rely on it, so refusing it needs a decision to change them.

## Several processes on one host (IMPLEMENTED, not qualified)

DEC-07 option B: real worker processes over one throwaway native PostgreSQL 17 on 127.0.0.1
(`testing_support/native_postgresql_cluster.py`), tests in `tests/integration/distributed/`
(`integration`, `network`). Local runs are diagnostics, not qualification. No claim about several hosts.

`test_iis_w8_02_multiprocess_budget.py`: processes sharing one ledger file through `INTERGRAX_RUN_BUDGET_LEDGER_DB`
admit exactly to the token limit and the remainder is exact. Stated effect, asserted: a worker with another file
gets its own full limit and nothing detects it; a worker with the setting unset gets no durable ledger from the
factory, so the shared limit neither limits nor records it.
