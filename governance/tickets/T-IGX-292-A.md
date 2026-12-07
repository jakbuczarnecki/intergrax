# T-IGX-292-A | AHE: durable aggregate budget accounting and experience store

Mandate: governance/mandates/M-004.yaml
Implementer session: local_492ff1cc-e283-4e39-906e-7baa37742007

## Scope

- `SQLiteAdasAggregateAccounting`: durable implementation of the W5 `AdasAggregateAccountingPort`. Limits are bound once per tenant/workspace/accepted scope; reservations are atomic and one per execution id; unknown amounts and unopened scopes refuse; unknown settlement blocks the scope until reconciled.
- `SQLiteAdasExperienceStore`: durable implementation of Memory's `ProcedureMemoryStore` used by the W4 experience contracts. Revision and supersession rules stay Memory's (`InMemoryProceduralMemoryStore`); corrupted rows fail closed.
- Publication authority is unchanged: `AdasExperienceMemory` still denies by default.
- Both follow the SQLite store pattern of `sqlite_archive.py`. `search_controller.py` is not edited.

## Test contract

- `uv run pytest -q tests/unit/runtime/adaptive/agent_design_search/test_sqlite_aggregate_accounting.py tests/unit/runtime/adaptive/agent_design_search/test_sqlite_experience_store.py tests/unit/runtime/adaptive/agent_design_search/test_experience.py`
- Experience store passes Memory's `default_procedure_checks()`.

## Residual gaps

- Nothing calls `reserve`/`settle` yet: no controller or host composition wiring.
- No production `ExperienceAuthorityPort`; nothing is published by default.
- The durable store is not admitted as a Memory production provider; experience remains scoped by `user_id`.
- Accounting records what callers report; Execution remains the budget authority. Overshoot only refuses the next admission; a reservation cannot be released (one never dispatched and settled at 0 still counts as an execution).
- A deleted or replaced database file loses the accounting history.
- No W4/W5 acceptance or qualification is claimed.

## Write set

- `intergrax/runtime/adaptive/agent_design_search/sqlite_aggregate_accounting.py`
- `intergrax/runtime/adaptive/agent_design_search/sqlite_experience_store.py`
- `tests/unit/runtime/adaptive/agent_design_search/test_sqlite_aggregate_accounting.py`
- `tests/unit/runtime/adaptive/agent_design_search/test_sqlite_experience_store.py`
- `tests/unit/runtime/adaptive/agent_design_search/test_experience.py`
- `governance/tickets/T-IGX-292-A.md`

## Lifecycle state

quality_gate

## Checkpoint

- Focused tests: 31 passed; ruff clean.
- Adaptive unit/integration, budget architecture gates and procedural memory tests: 774 passed, 2 failed. Both failures (`test_child_execution_runner_does_not_inspect_run_budget_fields_directly`, `test_llm_adapter_usage_log_delegates_to_consumption`) are recorded on the base in T-IGX-232-A and are outside the write set.

## Review

Pending: independent review by local_7b63f63b-4cba-4b14-bf4b-1daa43dc128b.

Review: PASS @ 3da3c6895a08d5f6726406c89f3bfb1dffae5d34
Reviewer session: local_7b63f63b-4cba-4b14-bf4b-1daa43dc128b
