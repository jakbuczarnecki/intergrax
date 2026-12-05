# T-IGX-103-C | DevOS token economy, earlier compaction and orchestration hygiene

## Scope

Lower the average context per call and make token reports comparable: earlier auto-compaction in the team
`.claude/settings.json`, an advisory test-log hook, standard weighted and hourly measurement in `token_usage`,
and an orchestration hygiene section in the DevOS token economy guide. No product path, no `agent-env/` edits,
no change to security, authorization, signing grammar, publication, certification, IIAC, EVOL-X or quality gates.

## Plan digest

Plan digest: 862732b2ed339cca31d88840baa8b4fb3295c97f59395133be0cb43448458c02

Plan: governance/tickets/plans/PLAN_T-IGX-103-C.md

## Operator decisions pending

OD-1 compaction window value, OD-2 guidance in the DevOS guide instead of `agent-env/`. Details and
recommendations in the plan.

## Test contract

`uv run pytest tests/unit/governance/test_token_usage.py tests/unit/governance/test_team_token_settings.py
tests/unit/governance/test_igx_test_log_hint.py tests/unit/governance/test_claude_local_profile.py -q`;
`uv run ruff check` on the changed files.

## Out of scope

`intergrax/`, `agents/`, `applications/`, `agent-env/`, `.claude/agents/*`, `.claude/skills/*`, existing hooks
and permissions, approval and signing grammar, global Claude Code settings, Claude Desktop profiles, connectors
and model selection, Motiva and InPost configuration, SDD Recovery work, stopping or archiving sessions, GitHub
settings, merge.

## Lifecycle state

draft

## Operator signing delegation

Commission date: 2026-12-05 (Europe/Warsaw), operator chat.

Prior operator decision (English rendering of the Polish instruction given in answer to the implementer
session's proposal for this plan; recommendations: OD-1 120000, OD-2 guidance in the DevOS guide):

> Execute this change.

Designated session: a fresh, independent signing session started by the implementer session. Scope: record the
already granted approval of the exact plan digest above and of OD-1..2 as recommended in the `Approved` section
and move the lifecycle state to `plan_approved`. Expires upon recording this decision. Assurance:
`process_enforced`.

Implementer session: local_218974ce-0394-4230-94e8-6be960cb9611
