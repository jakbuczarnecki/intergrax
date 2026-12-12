# PLAN T-IGX-109-A — Execution test fixtures against current fail-closed contracts

## 0. Basis

- Batch W1-B01 of the AHE roadmap execution plan, Operator launch gate LG-01 (2026-12-04): each owning domain opens its own ticket and fixes its listed nodes of the failing 61-module inventory, without waiver or test weakening.
- Pin: `7f562afd304b8039213730eada63a9cb2611c857`.
- All causes are stale test fixtures. No product change.

## 1. Causes and fixes

| Nodes | Cause | Fix (test only) |
|-------|-------|-----------------|
| 2 nodes in `test_decision_orchestration_recovery.py` | The decision checkpoint persistence contract requires `load_materialized` with revisions; the recording double lacks it | Build the recording double on `InMemoryDecisionCheckpointPersistence` and keep its call counters |
| `test_resume_root_execution_id_matches_identity_through_lifecycle`; the lineage resume tests in `test_host_task_resume_lineage_identity.py` | Resume requires the task snapshot in the checkpoint | Store the paused task snapshot in the fixture checkpoint |

All existing assertions stay unchanged. The recording double now enforces revision compare-and-swap, which the previous double ignored.

## 2. Write set

- `tests/unit/runtime/execution/test_decision_orchestration_recovery.py`
- `tests/unit/runtime/execution/test_execution_runtime.py`
- `tests/unit/runtime/execution/lineage/test_host_task_resume_lineage_identity.py`
- `governance/tickets/T-IGX-109-A.md`
- `governance/tickets/plans/PLAN_T-IGX-109-A.md`

## 3. Test contract

- The three test files above in full, plus `tests/unit/runtime/execution/lineage/` and `tests/unit/contracts/test_execution_lineage_contracts.py`.
- Ruff and pyright on the touched test files: no finding added compared with the pin.
- `uv run python -m scripts.governance.igx_gov ticket`.

## 4. Out of scope

Any change under `intergrax/`, `agents/` or `applications/`; skip, xfail, deselection or deletion of tests; pre-existing lint, format and type findings.
