# T-IGX-115-K — ARCH-FREEZE PT-R02: enterprise debt register check

## Scope

PT-R02 (EDER batch C): a read-only check of the enterprise debt register, its unit test, a dedicated CI workflow and the workflow contract test (FRZ-DEBT-01, FRZ-DEBT-05, FRZ-DEBT-06 support). Before G2; serialized with other `.github/` writers. Exact write set in plan section 3.

## Plan digest

Plan digest: 95b78da03db66fc694026275490d52d2a6fd0886fd44e050e7b85071e6037aa1

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-115-K.md`](plans/PLAN_T-IGX-115-K.md). Computed with `scripts/governance/plan_digest.py`; recompute after any plan edit.

## Approved

_(awaiting operator)_

## Test contract

Plan section 5: one pytest command over the two new tests behind the pytest lock; the check script; ruff; `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

Register data, schema and README edits, register adoption, required-check or ruleset settings, the ENT manifest, other workflows, FRZ promotion, product paths.

## Lifecycle state

plan_pending — batch B3: plan finalised, digest awaiting the Operator; no work under this digest has started.
