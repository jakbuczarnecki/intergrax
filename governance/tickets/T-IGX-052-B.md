# T-IGX-052-B — ARCH-FREEZE W5 freeze manifests final (T-AF2-MANIFESTS)

## Scope

FRZ-FRZ-05..08 (successor of **T-IGX-050-G** drafts). Part A (before G2): generator plus drift gate script, tests, CI wiring. Part B (from G2, after FCS): final manifests and index under `docs/project/maintainers/qualification/arch_freeze_program/manifests/`. Exact write set in plan section 3.

## Plan digest

Plan digest: 5a2d6c799a47ea20c0fff1642af2c303c80fd1ab04d4ebeafa29d956b0ecf87c

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-052-B.md`](plans/PLAN_T-IGX-052-B.md). Computed with `scripts/governance/plan_digest.py`; recompute after any plan edit.

## Approved

_(awaiting operator)_

## Test contract

Plan section 5: `uv run pytest tests/unit/maintenance/test_check_arch_freeze_manifest_drift.py -p no:cacheprovider` behind the pytest lock; drift script `check`; `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

FRZ promotion; accepting manifests (W7); product refactors for manifest rows; draft generator edits.

## Lifecycle state

plan_pending — batch S1.4a: plan finalised, digest awaiting the Operator; no work under this digest has started.
