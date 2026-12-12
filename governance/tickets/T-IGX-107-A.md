# T-IGX-107-A — Nexus test fixtures against current fail-closed contracts

## Scope

Batch W1-B01 under Operator launch gate LG-01. Test fixtures only. Canonical plan: [`plans/PLAN_T-IGX-107-A.md`](plans/PLAN_T-IGX-107-A.md).

Write set:

- `tests/integration/runtime/test_tool_loop_integration.py`
- `tests/unit/runtime/nexus/test_handle_task_execution_identity.py`
- `tests/unit/runtime/execution/test_p0c6_terminal_outcome_convergence.py`
- `governance/tickets/T-IGX-107-A.md`
- `governance/tickets/plans/PLAN_T-IGX-107-A.md`

## Plan digest

Plan digest: 1a1f85737f8d9515e69e35d42c1f4768147ddac43336fca475ff0bb3fb4ab914

Plan: governance/tickets/plans/PLAN_T-IGX-107-A.md

## Test contract

- The three test files above in full, plus `tests/unit/runtime/nexus/budget/`.
- Ruff check and format clean on the touched test files; no pyright finding added compared with the pin.
- `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

Any change under `intergrax/`, `agents/` or `applications/`; skip, xfail, deselection or deletion of tests; pre-existing type findings, and lint or format debt outside the write set.

## Approved

Pending - reserved for the Operator.

## Lifecycle state

plan_pending
