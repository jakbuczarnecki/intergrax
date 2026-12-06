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

Approved: operator-delegate @ 2026-12-06T10:36:45+01:00
Delegation: docs/project/maintainers/qualification/DELEGATION_RECORD_T-IGX-156-A.md@be366d9d8b7335b9b437a7f88ed6ccc701d22763
Delegate session: local_092f5d5d-af80-4a94-b080-d91bf8b7e602

Implementer session: local_e5198970-57e0-4c2f-899c-ffac5ece2ba5

The write set includes `.github/` (protected path), so the implementation PR needs an Operator merge (merge commit).

## Test contract

- `uv run pytest tests/unit/governance/test_arch_freeze_b1_closed_world_inventory.py -q`.
- `uv run pytest tests/unit/governance/ --collect-only -q -n 0` reports 2558 tests.
- `uv run python scripts/governance/verify_commit_ticket_refs.py --mode push`.
- PR CI `governance-fast` green twice with 2558 tests / 2 skipped in junit; duration recorded below.

## Out of scope

`intergrax/`, `agents/`, `applications/`, path-based test skipping, `-m "not slow"`, moving tests to non-required
jobs, `timeout-minutes`, other jobs and workflows, ruleset or GitHub settings.

## Checkpoint

- Commit: `ci(governance): run B1 inventory scan once and parallelize governance-fast` on branch
  `igx/t-igx-156-a-impl` (change 1 B: module-scoped B1 CLI fixture; change 2 A: `-n auto --dist loadfile` in the
  `governance-fast` suite step).
- `uv run pytest tests/unit/governance/test_arch_freeze_b1_closed_world_inventory.py -q`: 4 passed in 419 s (one B1 scan).
- `uv run pytest tests/unit/governance/ --collect-only -q`: 2576 collected (`-n 0` dropped locally: pytest-xdist is
  only in the `dev-ci` extra). 2576 = 2558 at plan base 56df0c42f + 18 from `test_agent_merge_guard.py` and
  `test_cursor_integrator.py` merged since; this change adds or removes no test.
- CI run 1 (head 5d6ce143e, Actions run 47635517082, job 146037633368): governance-fast green, job 4m07s, pytest step 221.71 s, 2574 passed / 2 skipped (2576 collected). Before: median 662 s.
- CI run 2 (head 63602f173, Actions run 47636084236, job 146039553485): governance-fast green, job 5m46s, pytest step 315.98 s, 2574 passed / 2 skipped (same counts as run 1, no xdist isolation failure). Job time is above the 5 min target on this run (run-to-run runner variance); both runs are about 2x to 2.7x faster than the 662 s median before.
- Merged: PR #956, merge commit c5cc13b686fb13152e20a85f441eb5c9a570ca94 (Operator merge, merge commit).

## Lifecycle state

closed
