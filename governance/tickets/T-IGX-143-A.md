# T-IGX-143-A | Team permissions for autonomous push and PR

## Scope

Add team permission rules so autonomous sessions can push their own branch and open a PR, as the repository
autonomy rule (PR 873) requires: `permissions.allow` for `git push origin *`, `git push -u origin *` and
`gh pr create *` (Bash and PowerShell). Guard rails in `permissions.deny`: force push, push to `development`
and `gh pr merge *`. Merge, force push and integration stay human. The settings change is the Operator's own edit;
the fixture and the surface pin are aligned. No product path, no `agent-env/` edits.

Write set: `.claude/settings.json`, `tests/unit/governance/fixtures/team_settings_base.json`,
`tests/unit/governance/test_claude_surface_unchanged.py`, this ticket and its plan.

## Plan digest

Plan digest: 2a63065e4d5b8467c3ffe6f1659f2bbfc179daaa72662a70061cb5e40811fb1d
Plan: governance/tickets/plans/PLAN_T-IGX-143-A.md

## Test contract

- `uv run pytest tests/unit/governance/test_team_token_settings.py tests/unit/governance/test_claude_surface_unchanged.py
  tests/unit/governance/test_agent_role_routing.py -q`.
- `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

`intergrax/`, `agents/`, `applications/`, `agent-env/`, other `.claude/settings.json` keys, hooks,
developers' `.claude/settings.local.json`, global Claude Code settings, GitHub settings, merge.

## Checkpoint

2026-12-05: surface pin `.claude/settings.json` re-pinned f11040ae -> eb84fef8.

## Lifecycle state

quality_gate
