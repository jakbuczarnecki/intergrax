# PLAN T-IGX-174-A - agent merge accepts a head behind `development`

Base: `development` @ 18395fe36. Branch: `igx/t-igx-174-a-c6-behind`.

## Why

T-IGX-173-A turned off "Require branches to be up to date" on ruleset 26771061 so parallel sessions stop rerunning CI
after every merge. `igx_gov merge` still refused a stale head in C6 (merge state must be CLEAN and
`git merge-base --is-ancestor origin/development <head>`), so agent merges kept the old serialization (seen on PR #968:
"C6: head is behind origin/development").

## Design

`scripts/governance/agent_merge.py` C6: accept merge state `BEHIND` next to `CLEAN`/`HAS_HOOKS`; drop the
`--is-ancestor` up-to-date check. Unchanged: base must be `development`, not a draft, `mergeable == MERGEABLE`
(conflicts block), every other condition (C1-C5, C7-C9). The merged result is checked by push CI on `development`.

## Write set (exact)

- `scripts/governance/agent_merge.py`
- `tests/unit/governance/test_agent_merge_guard.py` (`BEHIND` leaves the blocking parameter list, `BLOCKED` takes its
  place; the two behind-blocks tests now assert a merge; a conflict case still blocks)
- `governance/tickets/T-IGX-174-A.md`, this plan

## Tests

One `uv run pytest tests/unit/governance/test_agent_merge_guard.py tests/unit/governance/test_claude_surface_unchanged.py -q`;
`uv run python scripts/governance/verify_trusted_policy_pin.py`.

## Out of scope

`agent-env/skills/igx-autonomy/SKILL.md` (pinned; its "branch behind base" example becomes stale, re-pin is a separate
decision), GitHub settings, `intergrax/`, `agents/`, `applications/`, merge (protected path: Operator).
