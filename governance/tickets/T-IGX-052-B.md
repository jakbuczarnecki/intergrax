# T-IGX-052-B — ARCH-FREEZE W5 freeze manifests final (T-AF2-MANIFESTS)

## Scope

FRZ-FRZ-05..08 (successor of **T-IGX-050-G** drafts). Part A (before G2): generator plus drift gate script, tests, CI wiring. Part B (from G2, after FCS): final manifests and index under `docs/project/maintainers/qualification/arch_freeze_program/manifests/`. Exact write set in plan section 3.

## Plan digest

Plan digest: 14dc01871cfbeca188a31226bce47cf024499462b51edc077f8b1e91ff8fb4dd

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-052-B.md`](plans/PLAN_T-IGX-052-B.md). Computed with `scripts/governance/plan_digest.py`; recompute after any plan edit.

## Approved

Approved: Operator @ 2026-12-04T12:44:04+01:00 - verbatim: "Tak, wg rekomendacji" ("Yes, per the recommendations."); plan digest `14dc01871cfbeca188a31226bce47cf024499462b51edc077f8b1e91ff8fb4dd`; Decision 4 (Operator packet 2, item A8), recorded in `.tmp/session/arch-freeze-orch/OPERATOR_DECISIONS_2026-12-04.md`. Entered by a writer session after the Operator confirmed the entry in that session on 2026-12-04 ("Zatwierdzam, wpisz"); the writer signs nothing.

## Test contract

Plan section 5: `uv run pytest tests/unit/maintenance/test_check_arch_freeze_manifest_drift.py` behind the pytest lock; drift script `check`; `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

FRZ promotion; accepting manifests (W7); product refactors for manifest rows; draft generator edits.

## Lifecycle state

plan_pending — batch S1.4a: plan finalised, digest awaiting the Operator; no work under this digest has started.
