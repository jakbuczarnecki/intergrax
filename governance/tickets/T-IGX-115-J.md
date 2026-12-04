# T-IGX-115-J — ARCH-FREEZE PT-E03: semantic wrappers and debt gate

## Scope

PT-E03 (findings EQOA-A6-001, A6-006): an ENT-AUDIT-X acceptance hook that turns skips into failures in certifying mode, and a content check replacing the presence-only architecture debt gate (FRZ-DEBT-01 and REG family support). Before G2. Exact write set in plan section 3.

## Plan digest

Plan digest: f323f3a14652612b04d10735ad5c40e29ea790b9deb4fcfc3bd23cf01cd13ef8

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-115-J.md`](plans/PLAN_T-IGX-115-J.md). Computed with `scripts/governance/plan_digest.py`; recompute after any plan edit.

## Approved

_(awaiting operator)_

## Test contract

Plan section 5: one pytest command over the two new and the two consumer tests behind the pytest lock; the debt gate script; ruff; `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

Wrapper files, the debt register and `debt_burn_down.py`, `.github/` automation, the ENT engine and manifest (PT-WD), a certifying run, FRZ promotion, product paths.

## Lifecycle state

plan_pending — batch B3: plan finalised, digest awaiting the Operator; no work under this digest has started.
