# T-IGX-120-A - Durable tenant-scoped execution metrics store

## Scope

See [`plans/PLAN_T-IGX-120-A.md`](plans/PLAN_T-IGX-120-A.md).

## Plan digest

Plan digest: 721ef044a4359c8c224ade3c7831a8293f7a6ad5eeb1bee30e22b9877af2353d

Plan: governance/tickets/plans/PLAN_T-IGX-120-A.md

## Write set

```text
intergrax/runtime/governance/sqlite_execution_metrics_store.py
tests/unit/runtime/governance/test_sqlite_execution_metrics_store.py
governance/tickets/T-IGX-120-A.md
governance/tickets/plans/PLAN_T-IGX-120-A.md
```

## Test contract

- Plan tests, `uv run ruff check` on changed paths, `git diff --check`
- `uv run python -m scripts.governance.igx_gov ticket`

## Out of scope

As in the plan. No G6, IIAC or FRZ verdict.

## Approved

Pending - reserved for the Operator.

## Lifecycle state

plan_pending
