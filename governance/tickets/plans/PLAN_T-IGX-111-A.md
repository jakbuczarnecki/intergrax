# PLAN T-IGX-111-A — Frozen regression closure guard against the current checkpoint stores

## 0. Basis

- Batch W1-B01 of the AHE roadmap execution plan, Operator launch gate LG-01 (2026-12-04): each owning domain opens its own ticket and fixes its listed nodes of the failing 61-module inventory, without waiver or test weakening.
- Pin: `7f562afd304b8039213730eada63a9cb2611c857`.
- All causes are stale test fixtures. No product change.

## 1. Causes and fixes

| Nodes | Cause | Fix (test only) |
|-------|-------|-----------------|
| R2 Final nested suite: ruff node | Unsorted imports in the R2 Final qualification module | Sort the imports |
| R2 Final nested suite: SQLite-only guard | The guard allows one file named `store.py`; PostgreSQL is now a second canonical checkpoint store | Exact-path allow-list of the two canonical store files, plus a behavioural test that the PostgreSQL store refuses an unguarded or stale insert |

Every other pattern of the guard stays unchanged. The behavioural test injects an in-process fake connection provider, so it needs no live PostgreSQL. The wrapper node `test_mandatory_frozen_suite_passes[R2 Final]` turns green only together with T-IGX-107-A, T-IGX-108-A and T-IGX-109-A.

### Pre-existing lint and format debt

The pre-commit gate runs `ruff check` and `ruff format --check` on staged files. The findings below already exist at pin `7f562afd3`; they are fixed mechanically (`ruff check --fix`, `ruff format`) in files of this write set only, with no suppression, configuration or assertion change.

| File | `ruff check` findings at pin | Formatted at pin |
|------|------------------------------|------------------|
| `tests/unit/runtime/architecture/test_npsc5e_r2_final_checkpoint_durable_resume_qualification.py` | 1 (I001 1) | no |
| `tests/unit/runtime/architecture/test_npsc5e_r2_h2_q1_frozen_regression_closure.py` | 1 (I001 1) | no |

## 2. Write set

- `tests/unit/runtime/architecture/test_npsc5e_r2_final_checkpoint_durable_resume_qualification.py`
- `tests/unit/runtime/architecture/test_npsc5e_r2_h2_q1_frozen_regression_closure.py`
- `governance/tickets/T-IGX-111-A.md`
- `governance/tickets/plans/PLAN_T-IGX-111-A.md`

## 3. Test contract

- `test_npsc5e_r2_h2_q1_frozen_regression_closure.py` without the nested `mandatory_frozen_suite` wrappers on this branch, and the R2 Final ruff node.
- Combined verification of all five tickets in one pytest call, including the R2 Final wrapper node.
- Ruff check and format clean on the touched test files; no pyright finding added compared with the pin.
- `uv run python -m scripts.governance.igx_gov ticket`.

## 4. Out of scope

Any change under `intergrax/`, `agents/` or `applications/`; skip, xfail, deselection or deletion of tests; pre-existing type findings, and lint or format debt outside the write set.
