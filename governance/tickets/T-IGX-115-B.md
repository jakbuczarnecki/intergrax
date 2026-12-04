# T-IGX-115-B — ARCH-FREEZE K3-F: held-path freeze CI workflow

## Scope

CI workflow for the held-path freeze guard (FRZ-FRZ-10 support). Before G2, after `T-IGX-115-A` and `T-IGX-052-I`. Exact write set in plan section 3.

## Plan digest

Plan digest: b185fd3bc44185ff21a79d6c3fdc8920840908d1bcf8801526d67aac8dd3bec2

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-115-B.md`](plans/PLAN_T-IGX-115-B.md). Computed with `scripts/governance/plan_digest.py`; recompute after any plan edit.

## Approved

Approved: Operator @ 2026-12-04T12:44:04+01:00 - verbatim: "Tak, wg rekomendacji" ("Yes, per the recommendations."); plan digest `b185fd3bc44185ff21a79d6c3fdc8920840908d1bcf8801526d67aac8dd3bec2`; Decision 4 (Operator packet 2, item A10), recorded in `.tmp/session/arch-freeze-orch/OPERATOR_DECISIONS_2026-12-04.md`. Entered by a writer session after the Operator confirmed the entry in that session on 2026-12-04 ("Zatwierdzam, wpisz"); the writer signs nothing.

## Test contract

Plan section 5: `uv run pytest tests/unit/governance/test_k3_held_path_freeze_workflow.py` behind the pytest lock; `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

Guard, schema and record (`T-IGX-052-I`), held-path set (`T-IGX-115-A`), ruleset settings, FRZ promotion, product paths.

## Lifecycle state

plan_pending — batch B1 fix: plan finalised, digest awaiting the Operator; no work under this digest has started.
