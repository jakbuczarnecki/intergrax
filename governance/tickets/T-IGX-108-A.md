# T-IGX-108-A — Long-running test fixtures against current fail-closed contracts

## Scope

Batch W1-B01 under Operator launch gate LG-01. Test fixtures only. Canonical plan: [`plans/PLAN_T-IGX-108-A.md`](plans/PLAN_T-IGX-108-A.md).

Write set:

- `tests/qualification/state_x/_r3_r4_support.py`
- `tests/unit/runtime/long_running/test_pba_fix_a_checkpoint_port_consumption.py`
- `tests/unit/runtime/long_running/test_pcm_scheduler_integrity.py`
- `tests/unit/runtime/long_running/test_partial_results.py`
- `governance/tickets/T-IGX-108-A.md`
- `governance/tickets/plans/PLAN_T-IGX-108-A.md`

## Plan digest

Plan digest: f417469641ab82ef2696af43cb4493794fa5a5ff1ccc5e458ecdf0ec21fe9521

Plan: governance/tickets/plans/PLAN_T-IGX-108-A.md

## Test contract

- `tests/unit/runtime/long_running/` and `tests/qualification/state_x/test_state_x_r3_auxiliary_durable_state.py`. The only expected failure is the pre-existing partial results node named above.
- Ruff check and format clean on the touched test files; no pyright finding added compared with the pin.
- `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

Any change under `intergrax/`, `agents/` or `applications/`; skip, xfail, deselection or deletion of tests; pre-existing type findings, and lint or format debt outside the write set.

## Approved

Pending - reserved for the Operator.

## Lifecycle state

plan_pending
