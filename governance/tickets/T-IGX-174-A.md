# T-IGX-174-A | agent merge accepts a head behind development

## Scope

`igx_gov merge` C6 accepts a PR head behind `origin/development` (merge state `BEHIND`), matching the
`development` ruleset without "up to date" (T-IGX-173-A). Conflicts, drafts and a wrong base still block. Exact
write set and tests are in the plan.

## Plan digest

Plan digest: c66fd3de6c349f0ea795304edea65fe84a064e14bcff0b051550caf1a06ef8c1
Plan: governance/tickets/plans/PLAN_T-IGX-174-A.md

## Test contract

- `uv run pytest tests/unit/governance/test_agent_merge_guard.py tests/unit/governance/test_claude_surface_unchanged.py -q`.
- `uv run python scripts/governance/verify_trusted_policy_pin.py`.

## Out of scope

`agent-env/skills/igx-autonomy/SKILL.md`, GitHub settings, `intergrax/`, `agents/`, `applications/`, merge.

## Lifecycle state

plan_pending
