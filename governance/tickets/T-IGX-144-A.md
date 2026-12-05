# T-IGX-144-A | Autonomous decisions instead of acceptance questions

## Scope

Orchestrators decide choices that the plan, ADRs, rules or Operator standing directives answer (roadmap and
scope included) and record `DECISION: <choice> (<reason>)` instead of asking the Operator to accept a
recommendation. Escalation types are narrowed to forbidden action, missing access or credentials, human-only acts
(merge, integration, GitHub settings, named-owner signatures or dispositions), irreversible effects outside the
repository and unresolvable rule/plan/code contradictions. The plan Stop hook blocks a closing Operator question
without the `ESCALATION:` prefix once while a plan is active. No product path.

Write set: `agent-env/skills/igx-autonomy/SKILL.md`, `agent-env/rules/intergrax-core.md`, generated adapters
(`.cursor/rules/intergrax-core.mdc`, `AGENTS.override.md`), `scripts/hooks/igx_stop_guard.py`,
`tests/unit/governance/test_stop_guard.py`, `tests/unit/governance/test_claude_surface_unchanged.py`, this ticket
and its plan.

## Plan digest

Plan digest: 89728ce5c339070a45007abf5186d72d9f2686912f478eaa72cf08b7b3e6d5d2
Plan: governance/tickets/plans/PLAN_T-IGX-144-A.md

## Test contract

- `uv run pytest tests/unit/governance/test_stop_guard.py tests/unit/governance/test_cursor_stop_guard.py
  tests/unit/governance/test_claude_surface_unchanged.py tests/unit/governance/test_agent_env_sync.py -q`.
- `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

`intergrax/`, `agents/`, `applications/`, the Cursor-native stop path (`igx_cursor_stop.py`), `.claude/settings.json`,
GitHub settings, merge.

## Checkpoint

2026-12-05: surface pins re-pinned: `igx_stop_guard.py` 04f8ecec -> 6a99be23, `igx-autonomy` 3b119a41 -> 761001a9,
`intergrax-core.md` 2cb2d35a -> cc67c989.

## Lifecycle state

quality_gate
