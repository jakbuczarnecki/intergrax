# T-IGX-115-A — ARCH-FREEZE K3-A: held-path set

## Scope

The one V6.3 held-path definition and its unit test (FRZ-FRZ-10 support). Before G2. Exact write set in plan section 3.

## Plan digest

Plan digest: 10ffed6c603f2aad5c31ec28e4a4f7347645f48ca6a9d8d5aeb7fbce9e6700d9

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-115-A.md`](plans/PLAN_T-IGX-115-A.md). Computed with `scripts/governance/plan_digest.py`; recompute after any plan edit.

## Approved

Approved: Operator @ 2026-12-04T12:44:04+01:00 - verbatim: "Tak, wg rekomendacji" ("Yes, per the recommendations."); plan digest `10ffed6c603f2aad5c31ec28e4a4f7347645f48ca6a9d8d5aeb7fbce9e6700d9`; Decision 4 (Operator packet 2, item A9), recorded in `.tmp/session/arch-freeze-orch/OPERATOR_DECISIONS_2026-12-04.md`. Entered by a writer session after the Operator confirmed the entry in that session on 2026-12-04 ("Zatwierdzam, wpisz"); the writer signs nothing.

## Test contract

Plan section 5: `uv run pytest tests/unit/governance/test_held_paths.py` behind the pytest lock; ruff; `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

Guard, record schema, record and NT-FRZ-10-1 (`T-IGX-052-I`), CI workflow (`T-IGX-115-B`), ruleset settings, FRZ promotion, product paths.

## Lifecycle state

plan_pending — batch B1 fix: plan finalised, digest awaiting the Operator; no work under this digest has started.
