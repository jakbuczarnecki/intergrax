# Cursor hook contract (installed build probe)

Read-only probe of the installed Cursor build (`resources/app/extensions/cursor-agent-exec/dist/main.js`, the hook
executor, 2026-12-14). It states what the goal-mode hooks in `.cursor/hooks.json` rely on.

## Events

| Event | Confirmed | Payload fields used | Response fields |
|-------|-----------|---------------------|-----------------|
| `stop` | yes | `status` (`completed` / `aborted` / `error`), `loop_count`, `conversation_id`, `generation_id`, `workspace_roots` | `followup_message` |
| `sessionStart` | yes (also lists `sessionEnd`) | `conversation_id`, `workspace_roots` | `additional_context` (the step is in the set that accepts it) |
| `subagentStop` | yes | `subagent_id`, `subagent_type`, `status`, `summary`, `parent_conversation_id`, `child_conversation_id`, `loop_count`, `task` | `followup_message`, `additional_context` |
| `beforeSubmitPrompt` | yes | `prompt`, `conversation_id`, `workspace_roots` | `continue`, additional context |
| `preCompact` | yes | `trigger`, `context_usage_percent`, `messages_to_compact` | `user_message` |

Cursor payloads carry no `session_id` and no `cwd`: the conversation is the session and the first workspace root is
the cwd (`igx_reconcile.cursor_event`).

## Hook entry settings

- `loop_limit` is a positive integer or `null` (validated by the host; `null` means no limit). The goal path uses
  `null`: the reconcile refusal bound ends a stalled loop, not Cursor's cap.
- `failClosed` is a boolean.

## Several hooks on one event

The registry allows an array per event, but the probe did not establish how several `stop` `followup_message` values
combine. Named fallback: exactly one `stop` hook, `igx_cursor_stop_dispatch.cmd`, which runs the SDD enrollment
continuation first and the goal reconcile second. Other events carry independent entries (no response is combined).

## Claude Code / Cursor parity

| Capability | Claude Code | Cursor |
|------------|-------------|--------|
| Goal continuation at stop | `Stop` -> `igx_stop_guard.py` -> `live_stop` | `stop` -> `igx_cursor_stop_dispatch.cmd` -> `live_stop` |
| Lease owner | hook `session_id` | `conversation_id` (`igx_reconcile.py cursor-conversation`) |
| Session start digest | `SessionStart` | `sessionStart` (`additional_context`) |
| Sub-agent settle | `SubagentStop` | `subagentStop` |
| Goal start | `igx_goal open`, `ExitPlanMode` autostart | `/igx-run-plan` alias (no plan-mode accept hook) |
| Publication | own-branch push, `gh pr create`, `igx_gov merge` | same (guard and `cli.json` aligned, see the Delivery PR) |
