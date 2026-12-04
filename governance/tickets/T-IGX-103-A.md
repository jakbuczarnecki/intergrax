# T-IGX-103-A | DevOS token economy (Claude Code adapter)

## Scope

Local, advisory token-economy tooling for agents that develop Intergrax: transcript analyser, rolling monitor,
context-budget and checkpoint-pointer hooks, CLI launcher profiles, additive local-settings merge tool, and the
runtime-specific guide `docs/project/technical/devos/TOKEN_ECONOMY.md`. No product path. No change to canonical
DevOS/SDD definitions, team settings, existing hooks, security, authorization, publication, certification, IIAC,
EVOL-X or quality gates.

## Plan digest

Plan digest: 118356a50ebb33cef069e12fd03e01c66595c1b28b19d1cd30ef2b043872782f

Plan: governance/tickets/plans/PLAN_T-IGX-103-A.md

## Test contract

`uv run pytest tests/unit/governance/test_token_usage.py tests/unit/governance/test_token_budget.py
tests/unit/governance/test_igx_context_budget.py tests/unit/governance/test_igx_compact_pointer.py
tests/unit/governance/test_claude_local_profile.py -q`; `uv run ruff check` on the changed files.

## Out of scope

`intergrax/`, `agents/`, `applications/`, `agent-env/`, `.claude/agents/*`, `.claude/settings.json`, existing
`scripts/hooks/*`, global Claude Code settings, SDD Recovery work, GitHub settings, push, PR, merge.

## Approved

Pending Operator approval of the plan digest above.

## Lifecycle state

plan_pending
