# T-IGX-142-A | Restore the 200000 auto-compact window (autocompact thrashing)

## Scope

Revert OD-1 of `T-IGX-103-C`: set `CLAUDE_CODE_AUTO_COMPACT_WINDOW` in the team `.claude/settings.json` back from
`120000` to `200000`. With 120000 the fixed post-compaction context refills the window within a few turns, so long
autonomous sessions compact repeatedly and abort. The budget hook follows the environment value; tests, the surface
pin and the DevOS token economy guide are aligned. No product path, no `agent-env/` edits.

Origin: orchestrator session local_a715afd0-687b-4461-b18b-42e9d1d432a3 (2026-12-05) commissioned this fix under the
Operator's standing full-autonomy instruction (push and PR without asking, merge stays human).

Write set: `.claude/settings.json`, `scripts/hooks/igx_context_budget.py` (docstring),
`tests/unit/governance/test_team_token_settings.py`, `tests/unit/governance/test_igx_context_budget.py`,
`tests/unit/governance/test_claude_surface_unchanged.py`, `docs/project/technical/devos/TOKEN_ECONOMY.md`,
this ticket and its plan.

## Plan digest

Plan digest: d1b21d02d7b14333fbfdb23bb951758bbc27a2819652c7638bc376219cf95da4
Plan: governance/tickets/plans/PLAN_T-IGX-142-A.md

## Test contract

- `uv run pytest tests/unit/governance/test_team_token_settings.py tests/unit/governance/test_igx_context_budget.py
  tests/unit/governance/test_claude_surface_unchanged.py -q`.
- `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

`intergrax/`, `agents/`, `applications/`, `agent-env/`, other `.claude/settings.json` keys, hooks other than the
budget hook docstring, `scripts/claude/profiles/token-economy.settings.json` (carries no window key), global Claude
Code settings, GitHub settings, merge.

## Checkpoint

2026-12-05: the three test files in one pytest process: 33 passed. Surface pin `.claude/settings.json` re-pinned
83348068 -> f11040ae after the settings commit.

## Lifecycle state

quality_gate
