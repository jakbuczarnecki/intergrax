# PLAN T-IGX-110-A — Background execution test fixture against the current agent step contract

## 0. Basis

- Batch W1-B01 of the AHE roadmap execution plan, Operator launch gate LG-01 (2026-12-04): each owning domain opens its own ticket and fixes its listed nodes of the failing 61-module inventory, without waiver or test weakening.
- Pin: `7f562afd304b8039213730eada63a9cb2611c857`.
- All causes are stale test fixtures. No product change.

## 1. Causes and fixes

| Nodes | Cause | Fix (test only) |
|-------|-------|-----------------|
| `test_ue_11e_redelivery_identity_and_budget_continuity` | `get_steps` now receives the runtime execution context | Accept the context argument in the test agent |

All existing assertions stay unchanged.

### Pre-existing lint and format debt

The pre-commit gate runs `ruff check` and `ruff format --check` on staged files. The findings below already exist at pin `7f562afd3`; they are fixed mechanically (`ruff check --fix`, `ruff format`) in files of this write set only, with no suppression, configuration or assertion change.

| File | `ruff check` findings at pin | Formatted at pin |
|------|------------------------------|------------------|
| `tests/unit/runtime/background_execution/test_ue_11e_redelivery_recovery.py` | 1 (I001 1) | no |

## 2. Write set

- `tests/unit/runtime/background_execution/test_ue_11e_redelivery_recovery.py`
- `governance/tickets/T-IGX-110-A.md`
- `governance/tickets/plans/PLAN_T-IGX-110-A.md`

## 3. Test contract

- `tests/unit/runtime/background_execution/`.
- Ruff check and format clean on the touched test files; no pyright finding added compared with the pin.
- `uv run python -m scripts.governance.igx_gov ticket`.

## 4. Out of scope

Any change under `intergrax/`, `agents/` or `applications/`; skip, xfail, deselection or deletion of tests; pre-existing type findings, and lint or format debt outside the write set.
