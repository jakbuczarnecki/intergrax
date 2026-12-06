# T-IGX-171-A | EXEC-ENV wave flow guide (agent-merge pilot)

## Scope

Pilot of EXEC-ENV wave 1 (step X4, DoD-1): one short guide
`docs/project/technical/guides/EXEC_ENV_WAVE_FLOW.md` describing the wave flow (wave record -> one PR per ticket ->
`igx_gov merge`) and the human-merge causes. The PR is merged by `igx_gov merge` with zero human merges. Exact write
set, step-0 facts and tests are in the plan.

## Plan digest

Plan digest: a5868f369c8e2df6c223b55b85279fe8af7ce4c443f9705cd47bb4c9e43aab63
Plan: governance/tickets/plans/PLAN_T-IGX-171-A.md

## Approved

Approved: operator-delegate @ 2026-12-06T11:45:34+01:00
Delegation: docs/project/maintainers/qualification/DELEGATION_RECORD_EXEC_ENV_WAVE_1.md@8befb120d8f18038aede86dfd044883339e11277
Delegate session: local_253bc932-6cab-4c6f-935f-1474765f4eb9

Implementer session: local_e5198970-57e0-4c2f-899c-ffac5ece2ba5

## Test contract

- `uv run python scripts/governance/verify_ticket_approvals.py --ticket governance/tickets/T-IGX-171-A.md`
- `uv run python scripts/governance/verify_commit_ticket_refs.py --mode push`
- `uv run python -m scripts.governance.igx_gov merge --dry-run` exit 0 before the real merge.

## Acceptance

Merged by `igx_gov merge` with exit 0 (DoD-1), by a session that is neither the implementer nor the reviewer.

## Out of scope

Product paths, `scripts/`, `.github/`, `governance/merge_policy/`, rulesets and GitHub settings, other guides.

## Review

Review: PASS @ 85ee93372717dc3520725e23b8415cd82c0bee6d
Reviewer session: local_facf9ef3-de69-4aa7-b6ef-7e195d8929c0

## Checkpoint

- 2026-12-06: guide implemented at 85ee93372717dc3520725e23b8415cd82c0bee6d; review PASS by local_facf9ef3-de69-4aa7-b6ef-7e195d8929c0; merge by a third session via `igx_gov merge` pending (DoD-1).

## Lifecycle state

closed
