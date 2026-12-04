# T-IGX-111-A — Frozen regression closure guard against the current checkpoint stores

## Scope

Batch W1-B01 under Operator launch gate LG-01. Test fixtures only. Canonical plan: [`plans/PLAN_T-IGX-111-A.md`](plans/PLAN_T-IGX-111-A.md).

Write set:

- `tests/unit/runtime/architecture/test_npsc5e_r2_final_checkpoint_durable_resume_qualification.py`
- `tests/unit/runtime/architecture/test_npsc5e_r2_h2_q1_frozen_regression_closure.py`
- `governance/tickets/T-IGX-111-A.md`
- `governance/tickets/plans/PLAN_T-IGX-111-A.md`

## Plan digest

Plan digest: 595b3c61dd8655acd0d36e74b583ef44f37a5ed1e4dcac34e37f89fb98be6d82

Plan: governance/tickets/plans/PLAN_T-IGX-111-A.md

## Test contract

- `test_npsc5e_r2_h2_q1_frozen_regression_closure.py` without the nested `mandatory_frozen_suite` wrappers on this branch, and the R2 Final ruff node.
- Combined verification of all five tickets in one pytest call, including the R2 Final wrapper node.
- Ruff check and format clean on the touched test files; no pyright finding added compared with the pin.
- `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

Any change under `intergrax/`, `agents/` or `applications/`; skip, xfail, deselection or deletion of tests; pre-existing type findings, and lint or format debt outside the write set.

## Approved

Pending - reserved for the Operator.

## Lifecycle state

plan_pending
