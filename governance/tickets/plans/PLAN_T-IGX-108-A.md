# PLAN T-IGX-108-A — Long-running test fixtures against current fail-closed contracts

## 0. Basis

- Batch W1-B01 of the AHE roadmap execution plan, Operator launch gate LG-01 (2026-12-04): each owning domain opens its own ticket and fixes its listed nodes of the failing 61-module inventory, without waiver or test weakening.
- Pin: `7f562afd304b8039213730eada63a9cb2611c857`.
- All causes are stale test fixtures. No product change.

## 1. Causes and fixes

| Nodes | Cause | Fix (test only) |
|-------|-------|-----------------|
| 4 nodes in `test_state_x_r3_auxiliary_durable_state.py`; `test_pba_fix_a_checkpoint_port_consumption.py` (r1_2, r1_3) | The host scheduler requires an explicit notification adapter | Pass `LoggingNotificationAdapter()` |
| `test_pcm_scheduler_integrity.py` | Task identifiers must be canonical | Use a minted `TaskId` shared by the helpers |
| `test_pcm_scheduler_integrity.py` (second cause, visible once identifiers are canonical) | Scheduler restore validation rejects a checkpoint without canonical runtime identity | Give the paused fixture checkpoints a `minimal_runtime_checkpoint` with minted run, attempt and root execution ids |

All existing assertions stay unchanged.

`test_partial_results.py::test_build_task_progress_view_aggregates_checkpoints` is not one of the listed nodes and is not fixed here: the frozen R2 Final and final recovery plane qualification suites assert that it still fails. It stays a pre-existing failure; fixing it needs the freeze owner to re-baseline both suites. The file changes only for the lint debt below.

### Pre-existing lint and format debt

The pre-commit gate runs `ruff check` and `ruff format --check` on staged files. The findings below already exist at pin `7f562afd3`; they are fixed mechanically (`ruff check --fix`, `ruff format`) in files of this write set only, with no suppression, configuration or assertion change.

| File | `ruff check` findings at pin | Formatted at pin |
|------|------------------------------|------------------|
| `tests/qualification/state_x/_r3_r4_support.py` | 6 (I001 1, UP006 2, UP017 2, UP035 1) | no |
| `tests/unit/runtime/long_running/test_partial_results.py` | 1 (I001 1) | yes |
| `tests/unit/runtime/long_running/test_pcm_scheduler_integrity.py` | 31 (E501 2, I001 1, UP017 28) | no |

## 2. Write set

- `tests/qualification/state_x/_r3_r4_support.py`
- `tests/unit/runtime/long_running/test_pba_fix_a_checkpoint_port_consumption.py`
- `tests/unit/runtime/long_running/test_pcm_scheduler_integrity.py`
- `tests/unit/runtime/long_running/test_partial_results.py`
- `governance/tickets/T-IGX-108-A.md`
- `governance/tickets/plans/PLAN_T-IGX-108-A.md`

## 3. Test contract

- `tests/unit/runtime/long_running/` and `tests/qualification/state_x/test_state_x_r3_auxiliary_durable_state.py`. The only expected failure is the pre-existing partial results node named above.
- Ruff check and format clean on the touched test files; no pyright finding added compared with the pin.
- `uv run python -m scripts.governance.igx_gov ticket`.

## 4. Out of scope

Any change under `intergrax/`, `agents/` or `applications/`; skip, xfail, deselection or deletion of tests; pre-existing type findings, and lint or format debt outside the write set.
