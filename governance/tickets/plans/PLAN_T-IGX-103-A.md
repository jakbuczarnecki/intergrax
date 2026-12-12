# PLAN T-IGX-103-A - DevOS token economy (Claude Code adapter)

Base: `development` @ 72b53d124. Branch: `igx/token-economy` (worktree `_wt/intergrax/token-economy`).
Reference: Motiva OS DEVOS-TOKEN-X (token_usage, token_budget, context_budget, compact_pointer, launcher).

## Goal

Reduce tokens and limit consumption per comparable unit of Intergrax delivery work, starting with the measured root
cause (subagents dispatched without `model` run on Opus), without changing canonical DevOS/SDD definitions,
security, authorization, publication, certification, IIAC, EVOL-X or quality gates.

## Steps

1. Baseline from local transcripts (aggregates only), root cause, compaction simulation.
2. Analyser `scripts/governance/token_usage.py` and advisory monitor `scripts/governance/token_budget.py`
   (thresholds 40 M / 15 min and 120 M / 60 min, warning at 70%, from the 7-day Intergrax sample).
3. Advisory hooks `scripts/hooks/igx_context_budget.py` (70%/90%) and `scripts/hooks/igx_compact_pointer.py`
   (`.tmp/checkpoints/`, session id first). Kill switch `IGX_TOKEN_HOOKS=0`.
4. Launcher `scripts/claude/igx-claude.ps1` with four profiles, `scripts/claude/profiles/`, and the additive local
   merge tool `scripts/claude/apply_local_profile.py` (backup, check, rollback).
5. Empirical routing check (explicit dispatch `model`; `CLAUDE_CODE_SUBAGENT_MODEL` vs `inherit`).
6. Doc `docs/project/technical/devos/TOKEN_ECONOMY.md` with the orchestrator startup instruction and A/B protocol.
7. Tests in `tests/unit/governance/` for the four tools and the profile; ruff clean.
8. A/B on one orchestrator wave after Operator rollout (outside this branch).

## Out of scope

Product trees (`intergrax/`, `agents/`, `applications/`), `agent-env/`, generated `.claude/agents/*`, team
`.claude/settings.json`, existing hooks, global Claude Code settings, SDD Recovery sessions and files, GitHub
settings, push, PR, merge.

## Test contract

`uv run pytest tests/unit/governance/test_token_usage.py tests/unit/governance/test_token_budget.py
tests/unit/governance/test_igx_context_budget.py tests/unit/governance/test_igx_compact_pointer.py
tests/unit/governance/test_claude_local_profile.py -q` and `uv run ruff check` on the changed files.

## Risks

- Hooks add one short Python process per tool call (PostToolUse). Mitigation: kill switch, 10 s timeout, exit 0.
- Cheaper models may lower review depth. Mitigation: high-risk and contract-bound reviews keep Opus.
- Savings are estimates until the A/B step; no reduction percentage is claimed before it.
