# Cursor autonomy parity with Claude Code (plan, not started)

Goal: an Operator order such as "deliver the ARCH-FREEZE roadmap" runs in Cursor the way it runs in Claude Code: one
durable goal, hook-enforced continuation until the goal closes, own-branch publication by PR and `igx_gov merge`.

Guard class: **elevated** (`scripts/hooks/`, `.cursor/hooks.json`, `.cursor/cli.json`, `.cursor/rules/igx-cursor-direct-execution.mdc`,
`scripts/governance/sync_agent_env.py` are protected paths). Each PR needs the independent review record, SHA binding
and the non-weakening check (`/igx-autonomy`).

## Findings (baseline `development` @ c0c9d7514)

| Area | Claude Code | Cursor |
|------|-------------|--------|
| Stop enforcement | `Stop` -> `igx_stop_guard.py`; with `IGX_GOAL_MODE=on` the decision comes from `igx_reconcile.live_stop` | `stop` -> `igx_sdd_cursor_stop.cmd` only (SDD enrollments); goal records are never consulted |
| Goal path for Cursor payloads | n/a | `igx_stop_guard.py:538` sends Cursor-native payloads to the old plan path (`igx_cursor_stop.py`), never to `live_stop`; the guard is not registered anyway |
| Session start / subagent stop | `SessionStart`, `SubagentStop` -> `igx_reconcile.py` | not registered |
| Plan acceptance | `PostToolUse(ExitPlanMode)` -> autostart | no equivalent; `/igx-run-plan` alias points at the voluntary factory and says "no Stop hook" |
| Publication | own branch push, `gh pr create`, `igx_gov merge` allowed | `igx_cursor_integration_guard.py` denies push to any ref but `development`, denies `gh pr create/merge`; `cli.json` denies `Shell(gh)` |
| Rule text | core Delivery: own branch, PR, `igx_gov merge` | `igx-cursor-direct-execution` repeats that route, so the rule contradicts the guard |
| Factory | n/a | `igx-native-run-plan` preflight requires `Approved:` tickets, retired by core Delivery |

## Operator decision (reserved, gates step 5 only)

- [x] P0 Operator decides Cursor publication rights. **Decided 2026-12-14: option (a)** (Operator, in chat,
  English rendering: "a: same as Claude Code"). Options: (a) same as Claude Code: own-branch push, `gh pr create`,
  `igx_gov merge` (recommended: one delivery contract for both hosts); (b) Cursor publishes the branch only, the
  Operator or a Claude Code session opens and merges the PR; (c) keep today's state (Cursor never publishes; roadmap
  runs in Cursor stop at a local commit). Steps 1-4 and 6-7 do not depend on it.

## Steps

- [ ] P1 Probe the installed Cursor hook contract (read-only): which events exist (`sessionStart`, `subagentStop`,
  `preCompact`), payload fields, how several `stop` hooks combine their `followup_message`, `loop_limit: null`
  semantics. Record the result in `docs/project/technical/devos/CURSOR_HOOK_CONTRACT.md`.
  Done when: every event used in P2-P3 is confirmed on the live install or replaced by a named fallback.
- [ ] P2 Goal-mode stop for Cursor. One dispatcher `scripts/hooks/igx_cursor_stop_dispatch.py` registered as the only
  Cursor `stop` hook: an SDD enrollment keeps its current behaviour; otherwise `igx_reconcile.live_stop` decides.
  Extend `live_stop` for Cursor payloads: owner = goal lease bound to `conversation_id`, continuation = `followup_message`,
  `status != completed` always allows. Remove the native-Cursor exclusion at `igx_stop_guard.py:538` or route around it.
  `loop_limit` raised so the reconcile refusal bound, not Cursor's cap, ends a stalled loop.
  Tests: `tests/unit/cursor/test_cursor_stop_guard.py`, `tests/unit/cursor/test_sdd_cursor_stop.py`,
  `tests/unit/governance/test_igx_reconcile_on.py` (new Cursor-payload cases: continue, wait, escalate, close, foreign
  conversation, aborted status).
- [ ] P3 Session start and subagent stop in Cursor: register `igx_reconcile.py session-start` and `subagent-stop` on the
  events confirmed in P1; where an event is missing, `beforeSubmitPrompt` injects the session-start context.
  Tests: reconcile entry with Cursor-shaped payloads.
- [ ] P4 Goal start in Cursor: regenerate the Cursor `igx-run-plan` alias in `sync_agent_env.py` so it opens the goal
  (`python -m scripts.hooks.igx_goal open`) and binds the conversation, instead of pointing at the factory. Plan
  acceptance in Cursor plan mode has no hook: the alias is the documented start. `sync_agent_env.py --check` passes.
- [ ] P5 Publication guard (P0 decided: option a): `igx_cursor_integration_guard.py` allows non-force
  `git push -u origin <own-branch>` (never `development`, `main` or another session's branch), `gh pr create`
  (option a) and `igx_gov merge` (option a); `gh pr merge`, force push, ref deletion stay denied; the File Exchange
  `HEAD:development` route is unchanged. `.cursor/cli.json`: replace `deny Shell(gh)` with the narrow allow list.
  Align `agent-env/rules/igx-cursor-direct-execution.md` with the result. The non-weakening check will flag the guard
  change: the P0 decision is the recorded justification.
  Tests: `tests/unit/cursor/test_cursor_integration_guard.py`, `tests/unit/governance/test_cursor_integration_guard.py`.
- [ ] P6 Factory cleanup: drop the ticket `Approved:` preflight from `igx-native-run-plan` and `scripts/cursor/igx_factory.py`
  or mark the factory deprecated in favour of the goal path. Tests: `tests/unit/cursor/test_cursor_native_orchestration.py`.
- [ ] P7 Live verification in Cursor: a three-item dummy goal (docs-only items under `.tmp/`-backed test repo or a
  throwaway branch) runs from `/igx-run-plan` to goal close without Operator input; one item ends `BLOCKED` and is
  parked, the rest continue; with P5 applied one item publishes a PR. Evidence under `.tmp/proof/cursor-parity/<run>/`
  and in the PR body. Update `docs/project/technical/devos/` with a Claude Code / Cursor parity table.

## Delivery split

- PR A: P1, P2, P3, P4 (goal continuation; no publication change).
- PR B: P5 (only after P0).
- PR C: P6, P7 docs and evidence.

## Criteria

- A Cursor conversation that owns an open goal is continued by the stop hook until the goal closes, waits or escalates;
  a foreign conversation and an aborted run are never continued.
- SDD enrollment continuation behaves as before (existing tests unchanged).
- `sync_agent_env.py --check` and `igx_gov prepush` pass; no Claude Code hook behaviour changes.
- Publication in Cursor matches the P0 decision and the rule text no longer contradicts the guard.
