# T-IGX-103-B | DevOS token economy, team rollout and context slimming

## Scope

Make the T-IGX-103-A advisory levers apply to every session working in this repository and measure all local
Claude config roots: multi-root analyser and monitor, additive team `.claude/settings.json` profile, lower Bash
output limit, advisory whole-file read hook, always-on context inventory with a slimming proposal, and the guide
update. No product path, no `agent-env/` edits, no change to security, authorization, publication,
certification, IIAC, EVOL-X or quality gates.

## Plan digest

Plan digest: 33eabe12b506d2cfe758e6f6b69340231e2870563db24e6f1267b4aa266e592b

Plan: governance/tickets/plans/PLAN_T-IGX-103-B.md

## Operator decisions pending

OD-1 team settings rollout, OD-2 Bash output limit value, OD-3 `agent-env/` slimming in a follow-up ticket.
Details and recommendations in the plan.

## Test contract

`uv run pytest tests/unit/governance/test_token_usage.py tests/unit/governance/test_token_budget.py
tests/unit/governance/test_igx_read_budget.py tests/unit/governance/test_team_token_settings.py -q`;
`uv run ruff check` on the changed files.

## Out of scope

`intergrax/`, `agents/`, `applications/`, `agent-env/`, `.claude/agents/*`, `.claude/skills/*`, existing hooks
and permissions, global Claude Code settings, Claude Desktop profiles and connectors, Motiva and InPost
configuration, SDD Recovery work, stopping sessions, GitHub settings, push, PR, merge.

## Operator signing delegation

Commission date: 2026-12-04 (Europe/Warsaw), operator chat.

Prior operator decision (English rendering of the Polish answer to "Do you approve the plan and decisions OD-1..3
as recommended?", for plan digest 33eabe12b506d2cfe758e6f6b69340231e2870563db24e6f1267b4aa266e592b; recommendations:
OD-1 yes, OD-2 5000, OD-3 follow-up ticket):

> I approve everything

Designated session: a fresh, independent signing session started by the implementer session. Scope: record the
already granted approval of the exact plan digest above and of OD-1..3 as recommended in the `Approved` section
and move the lifecycle state to `plan_approved`. Expires upon recording this decision. Assurance: `process_enforced`.

Implementer session: local_218974ce-0394-4230-94e8-6be960cb9611

## Lifecycle state

plan_pending
