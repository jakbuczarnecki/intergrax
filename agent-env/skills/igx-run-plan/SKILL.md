---
name: igx-run-plan
description: Run a plan to the end without questions; start it only when executing that plan is your assigned task; a Stop hook keeps the owning session working while plan steps are open
---

# igx-run-plan

Usage: `/igx-run-plan <plan.md>` to start, `/igx-run-plan stop` to end.

The plan is a markdown file with `- [ ]` / `- [x]` step lines. Tick a step (`- [x]`) as soon as it is done and verified (verify per package or stage, not per edit: `/igx-batch-verification`). Mark a step you cannot finish `- [!] <step> - <reason>` (blocked: skipped for continuation, not done) and continue with the next independent step.

## One orchestrator, one worktree

The active plan, its owner and the stopped list are files under `.tmp/session/autonomy/` of one checkout, so two orchestrators never share a checkout.

1. Launch each orchestrator session with its working directory in its own worktree (`/igx-worktree`, or the app's worktree option). A `cd` inside a command does not move the session, and the Stop hook reads the checkout of the session directory.
2. Activate the plan from that directory with `start` (below); `status` there shows the plan and its owner.
3. End with `PLAN COMPLETE`, or on an Operator order with `stop`.
4. Orphaned plan (its owner session is gone): never taken over automatically and never inferred from age or silence. Only after the Operator confirms that the owner session is ended: `start <plan.md> --takeover` to continue it, or `stop --takeover` to record it as stopped.

## Start

1. Run `python scripts/hooks/igx_stop_guard.py start <plan.md>`. It writes `.tmp/session/autonomy/active-plan`; on an error (no file, no open step) stop and report it. Exit 3 means another session's plan in this checkout still has open steps: do not pass `--takeover` unless the Operator says so; report `ESCALATION:` or work in your own worktree. In Claude Code, accepting a multi-step checkbox plan in plan mode (`ExitPlanMode`) starts the guard automatically, bound to your session, when no other plan is open (PostToolUse hook `igx_stop_guard.py autostart`; Cursor has no such hook). Writing a plan never starts it: the hook only prints `prepared, NOT started`. The CLI `start` binds `CLAUDE_CODE_SESSION_ID` (or `--session <id>`), validates the plan's `Mandate: governance/mandates/M-NNN.yaml` line (refused on error; never guess another mandate) and refuses a plan the Operator stopped unless `--resume` (exit 4).
2. Execute the steps in order, following `intergrax-core` (Autonomy): no go-ahead questions, decide from the plan, ADRs, rules and code. Delegate through the typed `igx-*` agents per `/igx-autonomy`.
3. Stop only with `ESCALATION: <type>` (unplanned architectural problem; decision that changes scope or cost or is hard to reverse; contradiction between plan and code or rules; forbidden action needed; missing access). Batch all open items in that one message.
4. When no step is open print `PLAN COMPLETE` and a short summary. The hook then clears the active plan; `PLAN COMPLETE` while an unblocked step is open is blocked with that step named.

## Stop

`/igx-run-plan stop` runs `python scripts/hooks/igx_stop_guard.py stop` (alias `cancel`) = Operator stop: it records the plan as STOPPED (not complete) and the hook forces no more turns; end the turn without further escalations (refused while another session owns a plan with open steps; `--session <owner>` or an Operator-directed `--takeover` overrides). `status` prints the next open step.

The Stop hook blocks any other stop while a step is open; after three blocks without a checkbox change it lets one stop through with a warning. `IGX_HOOKS=off` disables it. `WAITING:` passes only when no unblocked open step remains (otherwise blocked once, naming the step; mark a waiting step `- [!] <step> - waiting: <who>`); `ESCALATION:` passes when no unblocked open step remains, otherwise it is blocked once (mark the escalated step `- [!]` and continue) and the identical one then passes; `PLAN COMPLETE` passes only when every step is done (with a `- [!]` step it is refused: report `ESCALATION:` or finish the step). Owner binding: a stop event never binds the owner; only `start` (`--session <id>` or `CLAUDE_CODE_SESSION_ID`) or `ExitPlanMode` autostart does. An unbound plan and another session's plan never block a stop; restarting the same plan keeps the owner. An identical escalation or WAITING with unchanged checkboxes is not re-blocked, but plain stops keep being continued (signature = plan + mark vector; a checkbox change resets it). The active plan is looked up only up to the nearest `.git`, so each worktree has its own; on this Claude Code path `WAITING:` needs no background-spawn check (`igx_cursor_stop.py` below requires one). In Cursor this guard is not registered: `/igx-run-plan` continuation there is procedural only, and the registered Cursor stop hook continues only enrolled IGX-SDD contracts.

## Cursor

Cursor registers only `scripts/hooks/igx_sdd_cursor_stop.cmd` (`igx_sdd_cursor_stop.py`) on `stop` in `.cursor/hooks.json` with `loop_limit: 5`. It sends follow-ups only for enrolled IGX-SDD contracts and never calls `igx_cursor_stop.py`, so by default `/igx-run-plan` has no Cursor stop hook. The list below describes `scripts/hooks/igx_cursor_stop.py`, which handles native Cursor input (no `last_assistant_message`) of `igx_stop_guard.py` only if that guard is registered (not by default); Claude Code input from `.claude/settings.json` keeps the behaviour above (`decision: block` and `reason`).

- A Cursor Plan Mode file (`~/.cursor/plans/*.plan.md`) may be the plan: its frontmatter `todos:` are the steps, `completed` and `cancelled` count as ticked. A file with `- [ ]` lines is parsed as a checklist.
- The plan belongs to the Cursor conversation whose transcript ran `igx_stop_guard.py start`. Other conversations in the same checkout are never continued.
- Only the final assistant text of the current turn is read. A line that starts with `ESCALATION:`, `PLAN COMPLETE` or `WAITING:` (after `>`, `*`, `_`, `#`, `-` or spaces) is an end marker.
- `ESCALATION: <type>` ends the turn. `PLAN COMPLETE` ends it and clears the plan only when no step is open; with open steps it is answered with the open step.
- `WAITING: <task ids>` ends the turn while background workers run; the completion turn resumes the parent. The hook checks only that this conversation spawned a background Task (an assistant `tool_use` with `run_in_background: true`) at some point, not that it is still running, so use `WAITING:` only for workers that are really outstanding. Without any background spawn it counts as a stop without progress.
- Otherwise the hook sends one `followup_message` with the next open step. The second stop without a checkbox change gets a stall warning; the third is allowed and marks the plan stalled (no more follow-ups until a step is ticked). Follow-ups since `start` are capped at `max(10, 3 x steps)`.
- `status` `error` or `aborted`, a missing transcript, a repeated event or any hook error allows the stop. The hook only ever emits `followup_message`.
- Ownership is recorded on the first stop of any status after `start`. The transcript is scanned tail-first (16 MiB) with a full streaming scan as fallback while the plan has no owner, so cost grows linearly with transcript size only until ownership is recorded; deleting `.tmp/session/autonomy/cursor-stop-state.json` forces a rescan. While no owner is recorded, every stop in the checkout pays one tail read plus, for transcripts above 16 MiB, one full streaming read (lines longer than 16 MiB are skipped undecoded).

When the hook does not run, the Autonomy rule still applies: never ask for permission to take the next step.
