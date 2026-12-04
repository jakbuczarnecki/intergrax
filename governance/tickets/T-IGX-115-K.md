# T-IGX-115-K — ARCH-FREEZE PT-R02: enterprise debt register check

## Scope

PT-R02 (EDER batch C): a read-only check of the enterprise debt register, its unit test, a dedicated CI workflow and the workflow contract test (FRZ-DEBT-01, FRZ-DEBT-05, FRZ-DEBT-06 support). Before G2; serialized with other `.github/` writers. Exact write set in plan section 3.

## Plan digest

Plan digest: bab7e33d0905daf40d77c175a31bf338da1c9a42e3d799b5ba7fef4c764b3f28

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-115-K.md`](plans/PLAN_T-IGX-115-K.md). Computed with `scripts/governance/plan_digest.py`; recompute after any plan edit.

## Approved

Approved: operator-delegate @ 2026-12-04T18:28:23+01:00
Delegation: docs/project/maintainers/qualification/arch_freeze_program/AF_STANDING_SIGNING_DELEGATION_RECORD.md@73e60377ed59bc31e909e74556509cd10c7c6556
Delegate session: local_5d0f37b6-f199-4f67-872e-a70889cd8d91

## Test contract

Plan section 5: one pytest command over the two new tests behind the pytest lock; the check script; ruff; `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

Register data, schema and README edits, register adoption, required-check or ruleset settings, the ENT manifest, other workflows, FRZ promotion, product paths.

## Implementer session

Implementer session: local_9ee73af9-48a6-47f4-bf89-04dfc1ac82fa

## Lifecycle state

plan_approved

State note: batch B3: plan digest approved by delegate signature; no work under this digest has started.
