# T-IGX-115-H — ARCH-FREEZE T-AF2-CLOSED-WORLD: B1 re-run and diagnosis

## Scope

W2 node T-AF2-CLOSED-WORLD, narrowed to a diagnosis run: strict re-run of the B1 closed-world engine at a recorded SHA plus an ownership report, written to one evidence file (FRZ-BND-03, FRZ-CTR-02, FRZ-CMP-01, FRZ-CMP-06 support). No code change. Needed for roadmap step S1.6d. Exact write set in plan section 3.

## Plan digest

Plan digest: 3c1460da9786e0fd4278deb5ab60948858d6ac9304b2377fb52aa06923aff54c

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-115-H.md`](plans/PLAN_T-IGX-115-H.md). Computed with `scripts/governance/plan_digest.py`; recompute after any plan edit.

## Approved

Approved: operator-delegate @ 2026-12-04T18:28:23+01:00
Delegation: docs/project/maintainers/qualification/arch_freeze_program/AF_STANDING_SIGNING_DELEGATION_RECORD.md@73e60377ed59bc31e909e74556509cd10c7c6556
Delegate session: local_5d0f37b6-f199-4f67-872e-a70889cd8d91

## Test contract

Plan section 5: the strict engine run; `uv run pytest tests/qualification/evol_x/gates/test_evol_x_closed_world_gates.py tests/unit/governance/test_arch_freeze_b1_closed_world_inventory.py` behind the pytest lock; `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

Engine or other `scripts/` changes, the dispositions JSON, product paths, program ledgers, T-AF2-BND-CLOSURE, T-AF2-TYP-MEASURE, FRZ promotion.

## Implementer session

Implementer session: local_9ee73af9-48a6-47f4-bf89-04dfc1ac82fa

## Lifecycle state

plan_approved

State note: batch B3: plan digest approved by delegate signature; no work under this digest has started.
