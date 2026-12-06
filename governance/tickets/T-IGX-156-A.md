# T-IGX-156-A | governance-fast speed-up (B1 single scan + pytest-xdist)

## Scope

Cut the required CI job `governance-fast` from about 11 min (median 662 s, max 835 s of a 900 s timeout) to about
3-4 min with equal protection: (B) the B1 closed-world inventory test file runs its full scan once instead of twice;
(A) the governance unit suite step runs with `pytest -n auto --dist loadfile`. Same 2558 tests, same required check
name, no test removed or deselected. Exact write set, step-0 facts and tests are in the plan.

## Plan digest

Plan digest: 245224ffaee077999203c6609a704e627fe0c795a77734201886ce78c12f8a6a
Plan: governance/tickets/plans/PLAN_T-IGX-156-A.md

## Approved

Approval pending: the Operator writes the personal approval line (`Approved: operator @ <ISO8601 with offset>`)
directly above this sentence and sets the lifecycle state to `plan_approved`. The write set includes `.github/`
(protected path), so the implementation PR needs an Operator merge (merge commit).

## Test contract

- `uv run pytest tests/unit/governance/test_arch_freeze_b1_closed_world_inventory.py -q`.
- `uv run pytest tests/unit/governance/ --collect-only -q -n 0` reports 2558 tests.
- `uv run python scripts/governance/verify_commit_ticket_refs.py --mode push`.
- PR CI `governance-fast` green twice with 2558 tests / 2 skipped in junit; duration recorded below.

## Out of scope

`intergrax/`, `agents/`, `applications/`, path-based test skipping, `-m "not slow"`, moving tests to non-required
jobs, `timeout-minutes`, other jobs and workflows, ruleset or GitHub settings.

## Lifecycle state

plan_pending
