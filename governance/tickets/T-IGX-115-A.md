# T-IGX-115-A — ARCH-FREEZE K3: App V6.3 held-path set and CI wiring

## Scope

CI wiring of the App V6.3 held-path set on top of the single guard owned by `T-IGX-052-I` (FRZ-FRZ-10 support). Before G2. Exact write set in plan section 3.

## Plan digest

Plan digest: 89b590c79e55de88e26ffae67ed63dfac7dc760381f8afefc321873da1e31a7f

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-115-A.md`](plans/PLAN_T-IGX-115-A.md). Computed with `scripts/governance/plan_digest.py`; recompute after any plan edit.

## Approved

_(awaiting operator)_

## Test contract

Plan section 5: `uv run pytest tests/unit/governance/test_k3_held_path_set.py` behind the pytest lock; `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

Guard logic and its schema or test (`T-IGX-052-I`), freeze pin values, ruleset settings, FRZ promotion, product paths.

## Lifecycle state

plan_pending — batch S1.4a: plan finalised, digest awaiting the Operator; no work under this digest has started.
