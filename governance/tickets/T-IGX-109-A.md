# T-IGX-109-A — Execution test fixtures against current fail-closed contracts

## Scope

Batch W1-B01 under Operator launch gate LG-01. Test fixtures only. Canonical plan: [`plans/PLAN_T-IGX-109-A.md`](plans/PLAN_T-IGX-109-A.md).

Write set:

- `tests/unit/runtime/execution/test_decision_orchestration_recovery.py`
- `tests/unit/runtime/execution/test_execution_runtime.py`
- `tests/unit/runtime/execution/lineage/test_host_task_resume_lineage_identity.py`
- `governance/tickets/T-IGX-109-A.md`
- `governance/tickets/plans/PLAN_T-IGX-109-A.md`

## Plan digest

Plan digest: 22e21304e8c9f50f65b2df421590decc1d1ea4b981bc3078b382c937679d9e7b

Plan: governance/tickets/plans/PLAN_T-IGX-109-A.md

## Test contract

- The three test files above in full, plus `tests/unit/runtime/execution/lineage/` and `tests/unit/contracts/test_execution_lineage_contracts.py`.
- Ruff and pyright on the touched test files: no finding added compared with the pin.
- `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

Any change under `intergrax/`, `agents/` or `applications/`; skip, xfail, deselection or deletion of tests; pre-existing lint, format and type findings.

## Approved

Pending - reserved for the Operator.

## Lifecycle state

plan_pending
