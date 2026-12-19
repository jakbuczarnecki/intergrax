# PLAN T-IGX-103-B - DevOS token economy, team rollout and context slimming

Base: `development` @ a76ec80e7. Branch: `igx/token-economy-b` (worktree `_wt/intergrax/token-economy-b`).
Follows: `T-IGX-103-A` (local, advisory tooling; verdict OPTIMIZATION_NOT_READY).

## Evidence (2026-12-04, aggregates only)

- Operator-side report from a second Claude Code instance: 58 sessions, 3404 requests, 439 M processed tokens
  (Opus 177 M, Sonnet 262 M); about 95% are cache reads of the whole context on every request.
- Start context about 75k per session, of which tool schemas (MCP and system) are about 43k.
- Context grows to 160-167k mainly from Bash output (7.6 M characters) and whole-file Read (5.6 M characters).
- Four parallel Opus orchestrators started from the same pasted package consumed 177 M (40% of the day).
- The second instance is a separate Claude Desktop profile whose transcripts live under
  `%LOCALAPPDATA%/ClaudeDesktopProfiles/<profile>/code/projects`; the T-IGX-103-A analyser and monitor read only
  `~/.claude/projects` and therefore missed it.
- The T-IGX-103-A profile is applied only to the gitignored `.claude/settings.local.json` of the main checkout;
  worktrees and other machines do not get it.

## Goal

Cut tokens per comparable unit of Intergrax delivery work by making the measured levers apply to every session
that works in this repository, without changing security, authorization, publication, certification, IIAC,
EVOL-X or quality gates, and without hardcoding models in canonical DevOS/SDD definitions.

## Steps

1. Measurement covers every local Claude config root. `token_usage` and `token_budget` scan by default
   `~/.claude/projects`, `$CLAUDE_CONFIG_DIR/projects` and `%LOCALAPPDATA%/ClaudeDesktopProfiles/*/code/projects`;
   `--projects-dir` may be repeated; reports name the root of each session (label only, no paths of other users).
2. Team rollout of the advisory profile (needs OD-1). Add to the team `.claude/settings.json`, additively: the env
   keys `BASH_MAX_OUTPUT_LENGTH`, `MAX_MCP_OUTPUT_TOKENS`, `ENABLE_TOOL_SEARCH` and the two T-IGX-103-A hooks.
   Existing permissions, hooks and security settings stay byte-identical; kill switch `IGX_TOKEN_HOOKS=0`.
   The local merge tool stays for personal overrides.
3. Output limits (value per OD-2): lower `BASH_MAX_OUTPUT_LENGTH` from 10000 to the decided value in the team
   profile and in `scripts/claude/profiles/token-economy.settings.json`.
4. Advisory whole-file read hook `scripts/hooks/igx_read_budget.py` (PreToolUse `Read`): when a file above a line
   threshold (default 400, env `IGX_READ_MAX_LINES`) is read without `offset`/`limit`, return one short advisory
   context line suggesting grep or a range. Never blocks; exit 0; same kill switch.
5. Always-on context inventory: measure the tokens of `CLAUDE.md`, `AGENTS.md`, the always-on rules, the skill
   listing and the memory index; write `docs/project/technical/devos/TOKEN_ECONOMY_CONTEXT_INVENTORY.md` with a
   ranked slimming proposal. Edits to `agent-env/` are **not** made here (OD-3): they go to a follow-up ticket
   coordinated with SDD Recovery.
6. Doc update `TOKEN_ECONOMY.md`: one orchestrator per package (no duplicated orchestrators), connector hygiene
   for Intergrax sessions (Operator disables unused connectors in the app), Desktop profiles, new hook, new
   measurement roots.
7. Tests in `tests/unit/governance/` for steps 1, 2 (settings invariants: prior keys unchanged) and 4; ruff clean.
8. A/B after merge: one comparable wave against the 2026-12-04 snapshot (439 M / 58 sessions), using
   `token_usage --since/--until` across all roots. No reduction is claimed before it.

## Operator decisions

- OD-1: roll the advisory profile out through the team `.claude/settings.json` (recommended: yes; reversible by
  one revert, hooks are advisory).
- OD-2: `BASH_MAX_OUTPUT_LENGTH` value (recommended: 5000; 10000 today).
- OD-3: `agent-env/` slimming in a follow-up ticket after SDD Recovery coordination (recommended: yes, this
  ticket only measures and proposes).

## Out of scope

Product trees (`intergrax/`, `agents/`, `applications/`), `agent-env/` and generated `.claude/agents/*` and
`.claude/skills/*`, existing hooks and permissions, global Claude Code settings, Claude Desktop profiles and
connector settings (Operator acts in the app), Motiva and InPost configuration, SDD Recovery sessions and files,
stopping or closing any session, GitHub settings, push, PR, merge.

## Test contract

`uv run pytest tests/unit/governance/test_token_usage.py tests/unit/governance/test_token_budget.py
tests/unit/governance/test_igx_read_budget.py tests/unit/governance/test_team_token_settings.py -q` and
`uv run ruff check` on the changed files.

## Risks

- Team settings reach every contributor. Mitigation: advisory only, kill switch, additive keys, invariant test.
- A lower Bash limit can hide useful output. Mitigation: agents already tail output; value per OD-2; revertable.
- Scanning more roots reads more local transcripts. Mitigation: read-only, aggregates only, no content in reports.
