# T-IGX-053-I — ARCH-FREEZE W5 PT-S06 enforcement stage + ENT prefreeze link

## Owner

AF-CLOSE (D-2, 2026-11-26)

## Scope

WP-12 **PT-S06** (AR-52): boundary gates in CI (Part A, before G2: new `boundary-gates` workflow and contract test) and as required checks (Part B, after PT-S04, human settings). Predecessor edge to `T-IGX-052-A`. Needs `T-IGX-046-H`. Exact write set in plan section 4.

## Plan digest

Plan digest: b79965d829e4960b941c63ddb5b23a898186087a4c3ddbbd90306d996c42cd6b

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-053-I.md`](plans/PLAN_T-IGX-053-I.md). Computed with `scripts/governance/plan_digest.py`; recompute after any plan edit.

## Approved

Approved: Operator @ 2026-12-04T12:44:04+01:00 - verbatim: "Tak, wg rekomendacji" ("Yes, per the recommendations."); plan digest `b79965d829e4960b941c63ddb5b23a898186087a4c3ddbbd90306d996c42cd6b`; Decision 4 (Operator packet 2, item A7), recorded in `.tmp/session/arch-freeze-orch/OPERATOR_DECISIONS_2026-12-04.md`. Entered by a writer session after the Operator confirmed the entry in that session on 2026-12-04 ("Zatwierdzam, wpisz"); the writer signs nothing.

## Test contract

Plan section 6: `uv run pytest tests/unit/governance/test_pt_s06_boundary_gates_workflow.py` behind the pytest lock; the four green boundary scripts; `igx_gov ticket`.

## Out of scope

Baseline promotion (**052-A**) before empty product diff assertion; product fixes; gate script changes; M3 pin.

## Lifecycle state

plan_pending — batch S1.4a: plan finalised, digest awaiting the Operator; no work under this digest has started.
