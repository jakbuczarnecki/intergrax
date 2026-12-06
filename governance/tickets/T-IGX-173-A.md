# T-IGX-173-A | lean CI for PRs into development

## Scope

Cut the wait of PRs into `development`: `required_checks` in the merge policy mirrors a three-check `development`
ruleset (`ticket-governance`, `ci-smoke`, `boundary-gates`); `governance-fast`, `evol-x-b4-preflight` and
`ent-audit-fast` no longer run on PRs into `development` (still on PRs into `main` and after merge). The ruleset
edit (three checks, "up to date" off) is done by the Operator. Exact write set and tests are in the plan.

## Plan digest

Plan digest: e373f7cd3717653a3177efa54f7c697d7e95b94a9f15c25430d3bbd2ff46e81b
Plan: governance/tickets/plans/PLAN_T-IGX-173-A.md

## Test contract

- `uv run pytest tests/unit/governance/test_agent_merge_guard.py -q`.
- `uv run python scripts/governance/verify_trusted_policy_pin.py`.

## Out of scope

GitHub rulesets and settings, `main` protection, `scripts/governance/agent_merge.py`, `intergrax/`, `agents/`,
`applications/`, merge.

## Lifecycle state

plan_pending
