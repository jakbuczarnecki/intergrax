# T-IGX-053-H — ARCH-FREEZE W5 PT-S05 GitHub ruleset stage prep

## Scope

WP-12 **PT-S05** (AR-49): `ticket-governance` as a required stage. Part A (before G2): workflow header and contract test. Part B (after PT-S04, human settings): ruleset changes, docs-only PR trial, evidence record. Exact write set in plan section 3.

## Plan digest

Plan digest: 77a48d57d52db0fe9ade1ac5ab6503fbd2bca0ff4d8446a302dadc51f0d6472b

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-053-H.md`](plans/PLAN_T-IGX-053-H.md). Computed with `scripts/governance/plan_digest.py`; recompute after any plan edit.

## Approved

Approved: Operator @ 2026-12-04T12:44:04+01:00 - verbatim: "Tak, wg rekomendacji" ("Yes, per the recommendations."); plan digest `77a48d57d52db0fe9ade1ac5ab6503fbd2bca0ff4d8446a302dadc51f0d6472b`; Decision 4 (Operator packet 2, item A6), recorded in `.tmp/session/arch-freeze-orch/OPERATOR_DECISIONS_2026-12-04.md`. Entered by a writer session after the Operator confirmed the entry in that session on 2026-12-04 ("Zatwierdzam, wpisz"); the writer signs nothing.

## Test contract

Plan section 5: `uv run pytest tests/unit/governance/test_pt_s05_ticket_governance_workflow.py` behind the pytest lock; `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

Disabling rollback rulesets without operator note; ent-audit stage promotion without AUD-ENF series; stages S01-S04 and S06.

## Lifecycle state

plan_pending — batch S1.4a: plan finalised, digest awaiting the Operator; no work under this digest has started.
