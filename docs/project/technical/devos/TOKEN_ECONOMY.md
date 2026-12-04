# DevOS token economy (Claude Code adapter)

Ticket: [`T-IGX-103-A`](../../../../governance/tickets/T-IGX-103-A.md). Adapted from the Motiva OS DEVOS-TOKEN-X pilot.

This page is **runtime-specific** (Claude Code). DevOS and SDD stay model-, vendor- and runtime-neutral: nothing
here changes `agent-env/`, the generated `.claude/agents/*`, the team `.claude/settings.json`, security hooks,
authorization, publication, IIAC, EVOL-X or quality gates. Model routing lives only in the local launcher profile
and in the orchestrator's explicit dispatch arguments.

## Components

| Path | Role |
|------|------|
| `scripts/governance/token_usage.py` | Offline analyser of local transcripts: dedup per message id, cost estimate, compactions, planning cost before the first edit/dispatch, tool counts, dispatch `type:model` pairs, actual model per subagent type. Aggregates only. |
| `scripts/governance/token_budget.py` | Advisory rolling monitor, 15 and 60 minutes, `NORMAL`/`WARNING`/`EXCEEDED`/`UNKNOWN`. `--watch SECONDS` for a terminal. Never stops a process. |
| `scripts/hooks/igx_context_budget.py` | PostToolUse, advisory: one reminder at 70% and one at 90% of the context window per session; re-armed after compaction. |
| `scripts/hooks/igx_compact_pointer.py` | SessionStart (`compact`/`resume`): one line naming `.tmp/checkpoints/<session_id>.md` (or the branch file). Pointer only. |
| `scripts/claude/igx-claude.ps1` | CLI launcher with profiles `orchestration`, `implementation`, `research`, `review`. |
| `scripts/claude/profiles/` | `token-economy.settings.json` (env + the two hooks), `mcp-empty.json`, `routing.md`. |
| `scripts/claude/apply_local_profile.py` | Additive merge of the profile into a gitignored `.claude/settings.local.json` for Desktop sessions; backup, `--check`, `--rollback`. |

Kill switch for both hooks: `IGX_TOKEN_HOOKS=0`. Context window: `IGX_CONTEXT_WINDOW_TOKENS`, else
`CLAUDE_CODE_AUTO_COMPACT_WINDOW`, else 200000.

## Baseline (local transcripts, 2026-12-03 to 2026-12-04, aggregates only)

Estimated API cost at list prices; this is **not** subscription-limit usage.

- 5 main + 13 subagent sessions, 87.4 M processed tokens, about $44.6.
- Opus main $26.0, Opus subagents $16.3, Sonnet main $2.3.
- **Root cause:** all 13 subagent dispatches omitted `model` and ran on Opus (implementer 5 runs $8.6, reviewer 6
  runs $5.8, architect 2 runs $1.9). The igx-* definitions say `model: inherit`.
- Median processed tokens before the first edit or dispatch (planning): 3.7 M.
- Desktop main-session start context about 81k: MCP tools 23.4k, system tools 21.4k, system prompt 10.4k,
  memory 5.6k, skills 4.4k. CLI start: 47.3k plain, 43.4k with the launcher (empty MCP).
- 10 compactions; one session compacted 7 times in 412 requests (max context 167k).
- Forced-compaction simulation on the same data: 150k is -4% (more reads), 200k -20%, 250k -35%. The 200k window
  stays; a lower threshold is not justified (Motiva saw a compaction loop at 150k).

Seven-day rolling peaks (189 sessions): 15 min p50 9.6 M, p90 110.7 M; 60 min p50 25.4 M, p90 285.1 M. The top
hours (2026-11-20 05:00-07:00) came from one orchestrator whose Opus subagents processed 167 M tokens in an hour.

## Verified behaviour (Claude Code 2.1.332, Windows)

- Explicit `model` at dispatch is honoured: `igx-reviewer` with `model: sonnet` from a Haiku parent ran on Sonnet
  (`agent-*.meta.json` and transcript).
- `CLAUDE_CODE_SUBAGENT_MODEL` does **not** override `model: inherit`: with the variable set to `sonnet`, an
  `igx-researcher` dispatched without `model` from a Haiku parent ran on Haiku. Routing therefore needs the
  explicit `model` argument.
- `BASH_MAX_OUTPUT_LENGTH`, `MAX_MCP_OUTPUT_TOKENS`, `ENABLE_TOOL_SEARCH`, `CLAUDE_CODE_AUTO_COMPACT_WINDOW` are
  present in the installed client. `--settings` adds the two hooks to a session; the 70% reminder reached the
  transcript in an end-to-end run with a 50k test window.

## Routing table (local profile, not canonical)

| Work | Model | Effort |
|------|-------|--------|
| Orchestrator | opus | medium (high for high-risk) |
| Research (`igx-researcher`) | haiku | low |
| Task plan (`igx-architect`) | sonnet | medium |
| Implementation (`igx-implementer`) | sonnet | medium |
| Review (`igx-reviewer`) | sonnet; opus for high risk or when the review contract asks | medium/high |

Independent verification, certification and audits keep whatever model their contract requires.

## Launching

CLI:

```powershell
.\scripts\claude\igx-claude.ps1 -Profile orchestration
.\scripts\claude\igx-claude.ps1 -Profile review -Risk high
.\scripts\claude\igx-claude.ps1 -Profile research -ClaudeArgs @('-p', 'question')
```

Desktop sessions cannot take launcher flags. Use the startup instruction below, choose the model and effort in the
app, and optionally merge the hooks and env into the local file:

```powershell
python scripts/claude/apply_local_profile.py .claude/settings.local.json --check
python scripts/claude/apply_local_profile.py .claude/settings.local.json
python scripts/claude/apply_local_profile.py .claude/settings.local.json --rollback
```

Monitor: `python -m scripts.governance.token_budget --watch 60`. Report:
`python -m scripts.governance.token_usage --since <ISO> --out-dir .tmp/token-economy/report`.

## Orchestrator startup instruction

Paste at the start of an orchestrator session (Desktop or CLI):

```text
Token economy (T-IGX-103-A), session rules:
1. Every Agent dispatch passes model explicitly: igx-researcher haiku; igx-architect and igx-implementer sonnet;
   igx-reviewer sonnet (opus only for high-risk or when the review contract asks). Never omit model.
2. Rolling-wave planning: detail only the next wave; later waves one line each. Re-plan at wave boundaries.
3. Briefs: goal, files, acceptance, tests, what is ruled out. No pasted file content or conversation history.
4. Research goes to igx-researcher (haiku) instead of reading many files in this session.
5. At each wave boundary and before compaction write .tmp/checkpoints/<session_id>.md (state, SHA, open issues,
   next step). After compaction read it instead of re-deriving the state.
6. Read with offset/limit or grep first; do not re-read a file already in context; keep command output short.
```

## A/B qualification protocol

Run one comparable unit of work (one ticket wave) with and without the profile, then compare with
`token_usage --since/--until`: processed tokens, estimated cost, Opus share, planning cost, compactions,
dispatches with `unset` model. A reduction is claimed only from such measured pairs.

## Rollback

Delete or stop using the launcher; `apply_local_profile.py --rollback`; `IGX_TOKEN_HOOKS=0` disables both hooks.
No canonical file changes need reverting.
