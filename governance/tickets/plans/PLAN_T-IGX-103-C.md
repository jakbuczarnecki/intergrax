# PLAN T-IGX-103-C - DevOS token economy, earlier compaction and orchestration hygiene

Base: `development` @ 460656c33. Branch: `igx/token-economy-c` (worktree `_wt/intergrax/token-economy-c`).
Follows: `T-IGX-103-B` (team rollout, multi-root measurement).

## Evidence (2026-12-04/05, aggregates only, four roadmap orchestrator reports)

- Every call carries about 122-133k tokens of context; peaks reach 166-167k right before auto-compaction.
- The team `.claude/settings.json` sets `CLAUDE_CODE_AUTO_COMPACT_WINDOW=200000`, so compaction starts near 167k.
- Fixed base of about 70k per call (system prompt, app and connector tool schemas); repository always-on files
  are about 3k of it (T-IGX-103-B inventory).
- Long-lived wave sessions carry their whole history into the next package.
- Messages to waiting or paused sessions cost a full-context call each; one report attributes 37% of a window
  to paused or waiting sessions.
- Shell output, mainly test logs, is the largest source of context growth.
- Each orchestrator weights tokens differently (cache write x1.25 vs x2), so reports are not comparable.
- Hourly rate measured on 2026-12-04: calls fell by half from 11:00 to 12:00 while average context stayed ~116k.

## Goal

Lower the average context per call without changing security, authorization, signing grammar, publication,
certification, IIAC, EVOL-X or quality gates, and make token reports comparable.

## Steps

1. Earlier compaction (OD-1): set `CLAUDE_CODE_AUTO_COMPACT_WINDOW` in the team `.claude/settings.json` from
   `200000` to `120000`, so auto-compaction starts near 100k. No other existing key changes; the invariant test
   fixture is updated for this one key only.
2. Advisory test-log hook `scripts/hooks/igx_test_log_hint.py` (PreToolUse `Bash`): when a command runs `pytest`
   and its output is neither redirected to a file nor piped to `tail`/`tee`, return one short advisory line
   suggesting writing the log under `.tmp/` and reading its tail. Never blocks; exit 0; kill switch
   `IGX_TOKEN_HOOKS=0`. Wired additively in the team settings and in
   `scripts/claude/profiles/token-economy.settings.json`.
3. Comparable measurement: `token_usage` reports standard weighted tokens (input x1, cache read x0.1, cache
   write x1.25, output x5, documented in the report) and a `--by-hour` table (local hour, tokens, calls, average
   context). Aggregates only.
4. Guide `docs/project/technical/devos/TOKEN_ECONOMY.md`, section "Orchestration hygiene": one fresh session per
   package with a short handoff file under `.tmp/session/handoff/`; messages to sessions carry decisions only;
   do not wake waiting or paused sessions; the Operator archives paused or finished sessions; `/compact` after
   each PR; plan self-check against the plan checklist before the first review; test logs to `.tmp/` and read
   the tail; report with the standard weights. Batched delegate signing (one signing session per wave of
   digests) is listed as an Operator proposal only; the signing grammar and process are not changed here.
5. Tests in `tests/unit/governance/` for steps 1 (settings invariants), 2 and 3; ruff clean.
6. A/B after merge and session restarts: one comparable window with `token_usage --by-hour` across all roots
   against the 2026-12-04 hourly snapshot. No reduction is claimed before it.

## Operator decisions

- OD-1: compaction window value (recommended: 120000; 200000 today).
- OD-2: guidance lives in the DevOS guide, not in `agent-env/` rules (recommended: yes; `agent-env/` stays
  untouched to avoid SDD Recovery conflicts and always-on context growth).

## Out of scope

Product trees (`intergrax/`, `agents/`, `applications/`), `agent-env/` and generated `.claude/agents/*` and
`.claude/skills/*`, existing hooks and permissions, approval and signing grammar, global Claude Code settings,
Claude Desktop profiles, connectors and model selection (Operator acts in the app), Motiva and InPost
configuration, SDD Recovery sessions and files, stopping or archiving any session, GitHub settings, merge.

## Test contract

`uv run pytest tests/unit/governance/test_token_usage.py tests/unit/governance/test_team_token_settings.py
tests/unit/governance/test_igx_test_log_hint.py tests/unit/governance/test_claude_local_profile.py -q` and
`uv run ruff check` on the changed files.

## Risks

- Earlier compaction loses detail sooner. Mitigation: compact pointer hook re-points to the checkpoint; value
  per OD-1; one-line revert.
- The hook may hint on commands that already limit output. Mitigation: advisory only, kill switch.
