# T-IGX-153-A | Subagent turn limits: higher `maxTurns` and the resume rule

## Scope

Implementer and reviewer subagents were stopped mid-work by `maxTurns` (implementer 60, reviewer 20) during the
2026-12-05 execution-contract work: two implementer stops mid-edit and one reviewer stop before its report. This
ticket raises the limits (implementer 150, architect 60, reviewer 40; researcher unchanged) and records the resume
rule: a stop is resumed on the same subagent via `SendMessage`, is never task completion, never skips a quality
gate, leaves no incomplete protected-mechanism change integrated, and its cost counts toward the active budget.
Environment layer only; no product path, no roadmap content. Exact write set and evidence are in the plan.

## Plan digest

Plan digest: 91c433e2f4a888e736ebf1bad50dcfb819365e07ddb2fc1b2f41dcc8b0ee6c2b
Plan: governance/tickets/plans/PLAN_T-IGX-153-A.md

## Approved

Approved: operator @ 2026-12-05T17:43:42+01:00

Operator approval given in chat ("Podpisuję", labelled English rendering: "I sign") for the plan digest above.
`agent-env/agents/` is a protected path: the PR needs an Operator merge.

## Test contract

- `uv run python scripts/governance/sync_agent_env.py --check`.
- `uv run pytest tests/unit/governance/test_agent_env_sync.py tests/unit/governance/test_claude_surface_unchanged.py tests/unit/governance/test_agent_role_routing.py tests/unit/governance/test_subagent_guard.py -q`.
- `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

`intergrax/`, `agents/`, `applications/`, roadmaps, Package A (T-IGX-152-A) files, new hooks or recovery
mechanisms, `igx-researcher`, GitHub settings, merge.

## Lifecycle state

plan_approved
