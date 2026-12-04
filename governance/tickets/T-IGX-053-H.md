# T-IGX-053-H — ARCH-FREEZE W5 PT-S05 GitHub ruleset stage prep

## Scope

WP-12 **PT-S05** (AR-49): `ticket-governance` as a required stage. Part A (before G2): workflow header and contract test. Part B (after PT-S04, human settings): ruleset changes, docs-only PR trial, evidence record. Exact write set in plan section 3.

## Plan digest

Plan digest: 0c6d706403465f37007c746c20f57c581fb1513756b771e03ff0ff90098d23e8

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-053-H.md`](plans/PLAN_T-IGX-053-H.md). Computed with `scripts/governance/plan_digest.py`; recompute after any plan edit.

## Approved

_(awaiting operator)_

## Test contract

Plan section 5: `uv run pytest tests/unit/governance/test_pt_s05_ticket_governance_workflow.py` behind the pytest lock; `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

Disabling rollback rulesets without operator note; ent-audit stage promotion without AUD-ENF series; stages S01-S04 and S06.

## Lifecycle state

plan_pending — batch S1.4a: plan finalised, digest awaiting the Operator; no work under this digest has started.
