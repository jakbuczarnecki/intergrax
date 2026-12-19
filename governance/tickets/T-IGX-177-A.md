# T-IGX-177-A | mandate-level authorization (Product First execution architecture)

## Scope

A routine product package inside an Operator-approved mandate (`governance/mandates/M-NNN.yaml` on
`origin/development`) merges through `igx_gov merge` without an approval block, a Delegate session, an exact-ID
delegation record or a plan published beforehand. Everything else stays fail-closed; the legacy approval path keeps
working for tickets already on `origin/development`, and a new ticket without a mandate is Operator-merged. The Stop
hook refuses an early `PLAN COMPLETE`, supports blocked `- [!]` steps and binds the plan to its owner session. Pass 2
removes Ticket First from active sources: DevOS skills are renamed (package delivery, trace record), the CI ticket
verifier fails a new non-mandate ticket with a legacy approval, and wording is swept. Tests are in the plan.

## Plan digest

Plan digest: d0ed8124d0f4b9f6b72307fbd7e8bdd521607f763a0ef4526dd1c90c36ea71eb
Plan: governance/tickets/plans/PLAN_T-IGX-177-A.md

## Test contract

- `uv run pytest tests/unit/governance -q`.
- `uv run python scripts/governance/sync_agent_env.py --check`; `uv run python scripts/governance/verify_trusted_policy_pin.py`.
- `uv run python -m scripts.governance.igx_gov ticket`.

## Write set

- Pass 1: the paths listed in `## Write set` of `governance/tickets/plans/PLAN_T-IGX-177-A.md`.
- Pass 2 (no Ticket First in active sources):
  - `agent-env/skills/igx-devos-package-delivery/` (renamed from `igx-devos-ticket-driven-work`),
    `agent-env/skills/igx-devos-trace-record/` (renamed from `igx-devos-ticket-scaffold`),
    `agent-env/skills/igx-devos-plan-ticket-scope/` (retired), `agent-env/skills/igx-devos-role-architect/SKILL.md`
  - `agent-env/rules/intergrax-agent-roles.md`, `agent-env/agents/igx-implementer.md`, `AGENTS.md`
  - `.agents/` (hand-maintained Antigravity adapters), `.claude/settings.json`, `.codex/AGENTS.md`, `.codex/README.md`
  - generated adapters: `.claude/skills/`, `.claude/agents/`, `.cursor/`, `.codex/plugin/skills/`, `.codex/agents/`,
    `AGENTS.override.md`, `governance/agent-control-plane/MATRIX.md`, `governance/agent-control-plane/adapters/`
  - `governance/agent-control-plane/skill_routing_registry.yaml`, `task_lifecycle.yaml`, `plan_approvers.yaml`
  - `governance/policy-registry.yaml`, `governance/tickets/README.md`, `governance/DCP-CLOSURE-BACKLOG.md`
  - `scripts/governance/verify_plan_approval.py`, `scripts/governance/igx_gov/inventory.py`
  - `docs/project/technical/devos/`, `docs/project/technical/guides/AGENT_INSTRUCTIONS.md`,
    `docs/project/technical/guides/EXEC_ENV_WAVE_FLOW.md`,
    `docs/project/maintainers/architecture/SDD_AUTONOMOUS_DELIVERY_ARCHITECTURE.md` (skill link)
  - `tests/unit/governance/test_ticket_approval_validator.py`, `test_agent_env_sync.py`,
    `tests/unit/governance/fixtures/team_settings_base.json`, `tests/unit/governance/fixtures/file_exchange/`

## Out of scope

Roadmaps, historical tickets and records, exceptions files, any real mandate file, CI workflow files,
GitHub settings, IIAC scripts, `intergrax/`, `agents/`, `applications/`, merge (Operator).

## Lifecycle state

plan_pending
