# Agent token economy

How to keep the first turn of an agent session small and how to measure it. Applies to Claude Code; Cursor uses the same `agent-env/` sources. Campaign: AGENT-OPS-X, wave W1 (ticket `T-IGX-053-B`).

## What loads on turn one

| Layer | Source | Control |
|-------|--------|---------|
| System prompt + built-in tools | Claude Code | fixed, not controllable from the repository |
| L0 | `CLAUDE.md`, `AGENTS.md`, `agent-env/rules/intergrax-core.md` | gated at 8 KB by `sync_agent_env --check` |
| Skill listing | project and account skills | `skillOverrides` in `.claude/settings.json` |
| Agent listing | `.claude/agents/*.md` | four typed `igx-*` agents; `general-purpose` is denied |
| Connector tool names | claude.ai connectors, `.mcp.json` | deferred (names only); see checklist |
| Memory index | `~/.claude/projects/<project>/memory/MEMORY.md` | Operator profile; keep it short |

## Settings that matter (`.claude/settings.json`)

- `skillOverrides`: `user-invocable-only` hides a skill from the model (all `sfx-*`); `name-only` lists the name without its description (on-demand rules, roles not used by packets, account and bundled skills). The skills stay invocable by name or `/<name>`.
- `effortLevel: medium`; `CLAUDE_CODE_AUTO_COMPACT_WINDOW=200000` (plain integer, minimum 100000); `bashOutputMaxChars: 12000` (overrides `BASH_MAX_OUTPUT_LENGTH`).
- Hooks `scripts/hooks/igx_read_guard.py` and `igx_bash_guard.py` deny un-ranged reads and dumps of files over 80 KB or 1500 lines, repeated identical reads in one context epoch, and `sed -n` ranges over 600 lines. A denial states a heading outline; an identical retry right after a denial is allowed. `IGX_HOOKS=off` disables only these two hooks; `IGX_ROLE=auditor` exempts the repeat rule.
- `disabledMcpjsonServers` only covers servers of a project `.mcp.json` (the repository has none). It does not affect claude.ai connectors.

## Per-session connector checklist

1. Run `/context` first. Note Skills, Agents, MCP tools and Memory files.
2. Account connectors (Atlassian, Microsoft 365, Docs, browser and similar) cost about 3.9k tokens per session in tool names alone. Disable them for agent and campaign sessions: add `"disableClaudeAiConnectors": true` to `.claude/settings.local.json` (untracked, per machine) or use `/mcp`. It is not set in the tracked project settings because interactive Operator sessions may need Jira or Docs.
3. Keep MCP tools deferred; fetch a schema with ToolSearch only when a call needs it.
4. If a `.mcp.json` is ever added, list every server the packets do not use in `disabledMcpjsonServers`.
5. Compare with the numbers below; if Skills or MCP exceed a few hundred tokens each, an override was missed.

## Memory policy

- The memory index is part of every first turn. Keep each `MEMORY.md` index to 12 lines and 1.5 KB, pointers only (one line per fact, no status, no paths a command can answer, no secrets).
- Move detail into the linked memory file; never into the index.

## Measuring

Method: headless `claude -p "Reply with the single word: ok" --output-format json --model sonnet` from the project root, no tools. First-turn context = `input_tokens + cache_creation_input_tokens + cache_read_input_tokens` of that single API call. Repeat twice and compare only runs with the same connector state (a connector that has not finished connecting changes the number by about 3.9k). Interactive sessions add tool schemas and reminders that headless runs do not, so compare like with like.

## Measured results (W1, 2026-11-20, headless, model sonnet)

| State | First-turn tokens | Delta |
|-------|-------------------|-------|
| Baseline (`8cee3c5a9`) | 58,944 | - |
| L0 diet (core rule, CLAUDE.md 71 to 10 lines, L0 21.1 KB to 8.0 KB) | 53,040 | -5,904 |
| Project skills overrides | 51,861 | -1,179 |
| Typed agents, deny `general-purpose` | 51,885 | +24 |
| Runtime settings and hooks | 51,872 | -13 |
| Account skills `name-only` | 46,201 | -5,671 |
| Optional: `disableClaudeAiConnectors` (not tracked) | about 42.3k | about -3.9k |

Total tracked: 58.9k to 46.2k (-12.7k, -21.6 %). An empty directory with no project at all measures 45.1k, so the repository now adds about 1k above the Claude Code floor. A model swap is not counted anywhere in this table.

## Cursor

Generated from the same `agent-env/` sources by `sync_agent_env.py`: `.cursor/rules/intergrax-core.mdc` (always on), `.cursor/skills/*`, `.cursor/agents/igx-*.md` (keys `name`, `description`, `model: composer-2.5`, `readonly` derived from the tool list). Verified with `cursor-agent` 2026.11.05 on 2026-11-21:

| Item | Cursor result |
|------|---------------|
| `igx-*` agents visible to the Task tool, `readonly` as generated | yes |
| `.claude/settings.json` hooks (read and shell guards) | run, and deny (large `Read`, `cat` of a 307 KB file) |
| `.cursor/hooks.json` native hooks | earlier CLI check: did not fire. CURSOR-OPT-PARITY ships one entry, `subagentStart` for `^generalPurpose$` (`failClosed`); its execution is `NOT_VERIFIED` until a probe logs it (`stop` runs `igx_stop_guard.py` with `loop_limit: null`; native output is `followup_message` only) |
| `permissions.deny Agent(general-purpose)` | not enforced; a `generalPurpose` subagent still launched |
| `effortLevel`, compaction window, `bashOutputMaxChars`, `skillOverrides` | no effect (Cursor selects the model and context itself) |

Hooks run in Cursor without `CLAUDE_PROJECT_DIR`, so the commands in `.claude/settings.json` find `scripts/hooks` from that variable, the current directory or a parent and do nothing when it is missing (an unresolved variable once made every Read and shell call fail).

First turn in Cursor (`cursor-agent -p --mode ask --model composer-2.5`, input + cache read): baseline 17.7k, now 18.1k to 18.5k; run-to-run noise is about 0.4k, so there is **no measurable change**. The repository controls only about 2k of it (`AGENTS.md`/`CLAUDE.md` about 1.2k, rules about 0.6k, skills about 0.3k); the rest is Cursor's own prompt. The old `.mdc` held only an `@agent-env/rules/...` pointer, which Cursor does not expand, so the invariants were not in context. CURSOR-OPT-PARITY (`T-IGX-054-A`) inlines the `igx:active` extract of `intergrax-core.md` and the English-only rule into the always-on `.mdc` files (about 3.4 KB + 0.5 KB, limit 6 KB) and hides `igx-run-plan` and the eight `sfx-*` skills from the model (`disable-model-invocation`). Measured first turn (`cursor-agent` 2026.11.19, `--mode ask --model composer-2.5`, prompt "Reply with the single word: ok", input + cache read, two runs each, 2026-11-21): `development` 14,752 and 14,752, branch `cursor/opt-parity` 15,597 and 15,597, so the extract costs **+845 tokens (+5.7 %)** on turn one; both runs of each tree agree exactly, so the earlier 0.4k noise band does not apply to this prompt. This is the price of putting the invariants into context. No per-task cost was measured (the eight scenarios of the P3 plan were not run), so there is no saving to claim: `TOKEN_ECONOMY_NOT_PROVEN`. `FUNCTIONAL_PARITY` and `TOKEN_ECONOMY` are separate verdicts (record: `.tmp/proof/cursor-opt-parity/README.md`); a first-turn number alone never earns `TOKEN_ECONOMY_PASS`.

Per-agent models in Cursor are left at `inherit` (slugs differ per account; see `cursor-agent --list-models`). To make `igx-implementer` cheaper in Cursor, add a model slug for it in `_cursor_agent` in `sync_agent_env.py` (generated files are not edited by hand).

## Old rule to new section (nothing lost)

| Old always-on rule | Now |
|--------------------|-----|
| `git-branch-safety` | `intergrax-core.md` Branch safety |
| `no-ai-attribution` | `intergrax-core.md` Attribution |
| `session-artifacts` | `intergrax-core.md` Session artifacts |
| `test-process-budget` | `intergrax-core.md` Test budget |
| `token-budget` | `intergrax-core.md` Token use (preflight, I1/O1); Full O1 template stays in `AGENT_INSTRUCTIONS.md` |
| `env-vendor-qualification` | on-demand skill; core keeps the C10/C15 freeze note |
| `CLAUDE.md` worktree section | skill `/igx-worktree` |
| `CLAUDE.md` vocabulary table | one line in `CLAUDE.md` (agents, `isolation: worktree`) |
