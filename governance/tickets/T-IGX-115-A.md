# T-IGX-115-A — ARCH-FREEZE K3-A: held-path set and held-path freeze guard

## Scope

Held-path definition and the single freeze guard with its record schema and inactive record (FRZ-FRZ-10 support). Before G2. Exact write set in plan section 3.

## Plan digest

Plan digest: 520286af7e659f42135805da817dd5bd53ca7776342982edaf6d4be1bdc58377

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-115-A.md`](plans/PLAN_T-IGX-115-A.md). Computed with `scripts/governance/plan_digest.py`; recompute after any plan edit.

## Approved

_(awaiting operator)_

## Test contract

Plan section 5: `uv run pytest tests/unit/governance/test_pfp_post_freeze_policy_gate.py -q` behind the pytest lock; ruff; guard run on the inactive record; `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

CI workflow (`T-IGX-115-B`), record activation, ruleset settings, FRZ promotion, product paths.

## Lifecycle state

plan_pending — batch B1 fix: plan finalised, digest awaiting the Operator; no work under this digest has started.
