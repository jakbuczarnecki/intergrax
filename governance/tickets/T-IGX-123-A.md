# T-IGX-123-A — Autonomous sessions push their own branch and open the pull request

## Scope

Agent rules only. After the quality gate passes, the committing agent pushes its own branch (never force) and opens a pull request with `gh pr create` without asking. Merge, force push, branch integration into `development` and GitHub settings stay human. Canonical plan: [`plans/PLAN_T-IGX-123-A.md`](plans/PLAN_T-IGX-123-A.md).

Write set:

- `scripts/governance/sync_agent_env.py`
- `agent-env/rules/intergrax-core.md`
- `agent-env/rules/intergrax-iteration.md`
- `agent-env/agents/igx-implementer.md`
- `agent-env/skills/igx-autonomy/SKILL.md`
- `.agents/agents/igx-implementer.md`
- `.agents/skills/igx-autonomy/SKILL.md`
- `.agents/hooks/igx_agy_pre_tool_guard.py`
- `GEMINI.md`
- `governance/agent-control-plane/role_registry.yaml` (header comment only)
- `governance/TRUSTED_POLICY_PIN.yaml` (role_registry.yaml hash only)
- Generated adapters: `.claude/agents/igx-implementer.md`, `.cursor/agents/igx-implementer.md`, `.codex/agents/igx-implementer.toml`, `AGENTS.override.md`
- `tests/unit/governance/test_claude_surface_unchanged.py` (Claude surface pin update for this intentional change)
- `governance/tickets/T-IGX-123-A.md`
- `governance/tickets/plans/PLAN_T-IGX-123-A.md`

## Plan digest

Plan digest: aa77378a08992a8eafb525b718f611a7010b28c89108c4412e7092cfa6e12424

Plan: governance/tickets/plans/PLAN_T-IGX-123-A.md

## Test contract

- `uv run python scripts/governance/sync_agent_env.py` with no remaining drift.
- `uv run pytest tests/unit/governance/test_agent_env_sync.py tests/unit/governance/test_claude_surface_unchanged.py tests/unit/governance/test_cursor_native_orchestration.py`.
- `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

Product trees (`intergrax/`, `agents/`, `applications/`); merge, force push, branch protection and GitHub settings; Cursor publication constants.

## Approved

Approved: Operator in chat, 2026-12-04 (translated: "If I delegate with full autonomy, I expect sessions to also push and open PRs." and "Yes, introduce it").

## Lifecycle state

plan_approved
