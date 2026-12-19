---
name: igx-run-plan
description: Operator command to start, stop and resume a goal; the Stop hook reconciles the goal record and keeps the owning session working until every acceptance criterion is verified
---

# igx-run-plan

Usage: `/igx-run-plan <plan.md|goal-id>` to start, `/igx-run-plan stop` to stop, `/igx-run-plan resume` to resume. These are the Operator's commands; agents never issue `stop` or `resume` on their own (the shell guard denies a model-issued `resume`).

The goal, its record and the execution contract: `/igx-autonomy` (Goal). This skill only maps the three Operator commands to the verbs of `python -m scripts.hooks.igx_goal`.

## Start

- With a plan file: `igx_goal import-plan <goal-id> --plan <plan.md> --session <own id>` creates the goal from its checkbox steps (an existing goal is never replaced). A campaign plan starts with its `Specification: <path>` line (core, Delivery specifications); dependencies are explicit `after: <ids>`, headings and order group steps and hold nothing.
- With an order only: the orchestrator runs `igx_goal open <goal-id> --order "<order>" --spec <paths>`. Accepting a plan in Claude Code plan mode opens the goal automatically; writing a plan never starts it.
- The plan needs no authorization line: the Operator's order authorizes the task. Run each orchestrator in its own worktree (`/igx-worktree`); several goals may share a checkout, path scope is checked across goals.

## Stop

`/igx-run-plan stop` runs `igx_goal stop <goal-id>`: the goal is marked stopped (not complete), reconcile allows every stop and no session may take the lease for work. End the turn without further escalations. The stop survives restart, compaction and worktree loss.

## Resume

`/igx-run-plan resume` runs `igx_goal resume <goal-id>`: clears the stop; the next reconcile names the ready items and the owning session (or the one that takes over a lease whose heartbeat and transcript have been silent for 10 minutes) continues. A returning old owner fails the epoch check and stands down. After a restart run `igx_goal status <goal-id>`; the SessionStart digest prints at most 15 lines (goal, open criteria, running items, live and dead waits, next ready items).

## Plan files

A readable plan under `agent-env/plans/` is optional and is never the state. `igx_goal export-plan <goal-id> --out <file>` writes a record back as a plan file.

## Cursor

Cursor registers `scripts/hooks/igx_cursor_stop_dispatch.cmd` as its only `stop` hook (`loop_limit: null`), plus `sessionStart`, `subagentStop` and `beforeSubmitPrompt` entries of `scripts/hooks/igx_reconcile.py` (`.cursor/hooks.json`). The goal lease owner is the Cursor `conversation_id` (`python scripts/hooks/igx_reconcile.py cursor-conversation` prints the latest one of the workspace); a refusal reaches the model as `followup_message`; a status other than `completed` and a foreign conversation are never continued. SDD enrollments keep their own continuation. No plan-mode accept hook exists: the Cursor `/igx-run-plan` alias is the start. Core Autonomy applies (no go-ahead questions).
