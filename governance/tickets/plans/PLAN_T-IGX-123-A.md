# PLAN T-IGX-123-A — Autonomous sessions push their own branch and open the pull request

## 0. Basis

- Operator decision in chat, 2026-12-04: fully autonomous sessions are expected to push and open pull requests; the Operator then confirmed the change.
- Base: `origin/development` at `c20360ff14147dc21c18f27330036695b497295c`.

## 1. Change

- After `uv run python -m scripts.governance.igx_gov ticket` passes, the committing agent (implementer, or the orchestrator for a sub-agent branch) pushes its own branch without force and opens a pull request with `gh pr create`, without asking.
- Merge, force push, branch integration into `development` and GitHub settings stay human.
- Implementer may also run `gh pr view` and `gh pr checks`; `gh pr merge`, `gh api` writes, `curl`, `git config`, `git reset --hard`, `--no-verify` and `INTERGRAX_SKIP_*` stay forbidden.
- Antigravity guard hook: stop prompting on non-force `git push` and `gh pr create`; keep the hard deny on force push and the prompt on `gh pr merge`; prompt on `git push --delete/--mirror/--all`.
- Cursor-specific publication constants are unchanged.

## 2. Write set

- `scripts/governance/sync_agent_env.py`
- `agent-env/rules/intergrax-core.md`, `agent-env/rules/intergrax-iteration.md`
- `agent-env/agents/igx-implementer.md`, `.agents/agents/igx-implementer.md`
- `agent-env/skills/igx-autonomy/SKILL.md`, `.agents/skills/igx-autonomy/SKILL.md`
- `governance/agent-control-plane/role_registry.yaml` (header comment only)
- `governance/TRUSTED_POLICY_PIN.yaml` (role_registry.yaml hash, via `verify_trusted_policy_pin.py --write-pin`)
- `.agents/hooks/igx_agy_pre_tool_guard.py`
- `GEMINI.md` (Antigravity commit-ownership line)
- Generated adapters: `.claude/agents/igx-implementer.md`, `.cursor/agents/igx-implementer.md`, `.codex/agents/igx-implementer.toml`, `AGENTS.override.md`
- `tests/unit/governance/test_claude_surface_unchanged.py` (pin update per its header procedure)
- `governance/tickets/T-IGX-123-A.md`, `governance/tickets/plans/PLAN_T-IGX-123-A.md`

The L0 byte budget (8192) forces the terse `intergrax-core.md` wording; the bullet keeps the `git push` phrase required by the core extract test.

## 3. Test contract

- `uv run python scripts/governance/sync_agent_env.py` regenerates adapters with no drift.
- `uv run pytest tests/unit/governance/test_agent_env_sync.py tests/unit/governance/test_claude_surface_unchanged.py tests/unit/governance/test_cursor_native_orchestration.py`.
- `uv run python -m scripts.governance.igx_gov ticket`.

## 4. Out of scope

Product trees (`intergrax/`, `agents/`, `applications/`); branch protection and GitHub settings; Cursor publication constants; merge automation.
