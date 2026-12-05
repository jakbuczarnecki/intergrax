# PLAN T-IGX-120-A - Durable tenant-scoped execution metrics store

## 1. Problem

Strict production composition of `GovernanceService` needs an `ExecutionMetricsStore`
(`intergrax/runtime/governance/contracts/metrics_store.py`). The only implementation is
`InMemoryMetricsStore`, which is not admissible for production history.

## 2. Change

- Add `SQLiteExecutionMetricsStore` in `intergrax/runtime/governance/` (stdlib `sqlite3` only).
- Constructor takes an explicit database path and a non-empty tenant id. No default path, no
  in-memory path, no fallback.
- Rows are keyed by tenant id and agent id. `get_recent(agent_id, limit)` returns the newest
  `limit` records of the bound tenant, oldest first (same order as `InMemoryMetricsStore`).
- `limit` must be a positive integer. Use after `close()` and unreadable rows fail closed.
- The `ExecutionMetricsStore` protocol is not changed.

- Classify the new durable module for the STATE-X closed-world gate in
  `tests/qualification/state_x/_state_x_explicit_mechanism_classifications.py`:
  key `path:intergrax/runtime/governance/sqlite_execution_metrics_store.py`, `outside_state_x`
  (execution metrics history outside STATE-X canonical families), `canonical_truth=False`,
  rows scoped to the bound tenant, cannot become execution or recovery truth,
  owner stage `PLATFORM-EXTENSION`. No other entry is changed and no gate logic is changed.

## 3. Tests (RED to GREEN)

`tests/unit/runtime/governance/test_sqlite_execution_metrics_store.py`: restart survival,
tenant isolation, order and window, empty tenant id rejected, in-memory path rejected,
non-positive limit rejected, closed store fails closed.

STATE-X closed-world gate: `tests/qualification/state_x/test_state_x_final_r1_r1_soundness.py`
passes with the new module and its explicit classification.

## 4. Out of scope

Host wiring (T-IGX-120-B), retention policy, schema migration, new dependencies.
